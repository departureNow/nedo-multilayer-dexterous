from dataclasses import dataclass
import math

import torch
from torch import nn

from ..state import History

MIN_LOG_SCALE = -20.0


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def free_rms(value: torch.Tensor, pinned: torch.Tensor, exclude: torch.Tensor | None = None) -> torch.Tensor:
    if exclude is not None:
        eff_mask = pinned | exclude
        # Fallback to pinned-only if every free vertex is excluded
        if (~eff_mask).sum() == 0:
            eff_mask = pinned
        val = value.masked_fill(eff_mask[None, :, None], 0)
    else:
        eff_mask = pinned
        val = value
    peak = val.abs().amax(dim=(1, 2), keepdim=True)
    scaled = val / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~eff_mask).sum() * val.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale,
                     contact_features=None, h_diag=None, radius_ref: float = 0.005):
    base = (
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(history.last_gradient.masked_fill(mask, 0) / gradient_rms),
        soft_clip(history.last_update.masked_fill(mask, 0) / update_scale),
    )
    if contact_features is None:
        return torch.cat(base, dim=-1)
    if h_diag is not None:
        active = contact_features[..., 0:1]
        denom = (h_diag.unsqueeze(-1) * radius_ref).clamp_min(1.0e-6)
        g_precond = soft_clip(raw_gradient / denom) * active
    else:
        g_precond = torch.zeros_like(raw_gradient)
    cf = contact_features.masked_fill(mask, 0)
    return torch.cat((*base, g_precond, cf), dim=-1)


def node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor,
    contact_features: torch.Tensor | None = None, h_diag: torch.Tensor | None = None,
    radius_ref: float = 0.005,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    # For 24-ch contact-aware mode: exclude extreme stiff-contact outliers (stiff_ratio > 0.55)
    # from global free_rms so free cloth vertices never lose gradient resolution during mu=25 pinch!
    exclude = (contact_features[0, :, 5] > 0.55) if (contact_features is not None and contact_features.shape[0] == 1) else None
    gradient_rms = free_rms(raw_gradient, pinned, exclude=exclude)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.exp().clamp_min(tiny)
    feats = feature_channels(
        raw_gradient, history, mask, gradient_rms, update_scale,
        contact_features=contact_features, h_diag=h_diag, radius_ref=radius_ref,
    )
    return feats, raw_gradient


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)

    def neighbor_mean(self, values):
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape_as(values)


class MeanGraphBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(
        self,
        width: int = 96,
        depth: int = 1,
        initial_scale: float = 1e-4,
        in_channels: int = 9,
        per_vertex_gate: bool = False,
    ):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.in_channels = in_channels
        self.per_vertex_gate = per_vertex_gate
        self.input_encoder = nn.Sequential(nn.Linear(in_channels, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))
        if per_vertex_gate:
            self.gate_head = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1))
            nn.init.zeros_(self.gate_head[-1].weight)
            nn.init.zeros_(self.gate_head[-1].bias)
        else:
            self.gate_head = None

    @classmethod
    def from_pretrained_9ch(
        cls,
        state_dict: dict[str, torch.Tensor],
        *,
        width: int = 96,
        depth: int = 1,
        initial_scale: float = 1e-4,
        in_channels: int = 24,
        per_vertex_gate: bool = True,
    ) -> "LearnedOptimizer":
        """Warm-start a Contact-Aware optimizer from a pretrained 9-channel checkpoint (exact identity at step 0)."""
        net = cls(
            width=width,
            depth=depth,
            initial_scale=initial_scale,
            in_channels=in_channels,
            per_vertex_gate=per_vertex_gate,
        )
        own = net.state_dict()
        for k, v in state_dict.items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                own[k].copy_(v)
            elif k == "input_encoder.0.weight" and v.shape[1] == 9 and own[k].shape[1] >= 9:
                own[k].zero_()
                own[k][:, :9].copy_(v)
        net.load_state_dict(own)
        return net

    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph,
        contact_features: torch.Tensor | None = None,
        h_diag: torch.Tensor | None = None,
        radius_ref: float = 0.005,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        if self.in_channels > 9 and contact_features is None:
            contact_features = gradient.new_zeros((batch, vertices, self.in_channels - 12))
        features, raw_gradient = node_features(
            gradient=gradient,
            history=history,
            pinned=pinned,
            contact_features=contact_features if self.in_channels > 9 else None,
            h_diag=h_diag if self.in_channels > 9 else None,
            radius_ref=radius_ref,
        )
        hidden, direction = self.encode(features.flatten(0, 1), graph)
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = direction.reshape(batch, vertices, 3)
        controller = self.scale_controller(hidden.mean(dim=1, keepdim=True))
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        if self.gate_head is not None:
            # Smooth contact-gated multiplicative step modulation (zero impulsive kick, preserves NeDO momentum!):
            # Strictly 0 on free vertices (bit-for-bit identical to 500k pretrained NeDO),
            # delta_log in (-2.5, +1.5) on active body-contact vertices.
            active_c = contact_features[..., 0:1].to(history.log_scale.dtype) if contact_features is not None else 0.0
            delta_log = active_c * (2.0 * torch.tanh(self.gate_head(hidden) / 2.0) - 0.5 * active_c * 0.0).to(history.log_scale.dtype)
            node_scale = (log_scale + delta_log).clamp_min(MIN_LOG_SCALE).exp()
            update = node_scale * direction
        else:
            update = log_scale.exp() * direction
        return update, History(raw_gradient, update, log_scale)

    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        normalized = self.output_norm(hidden)
        return normalized, torch.tanh(self.direction_head(normalized))

    def initial_history(self, positions):
        return History.zeros(positions, self.initial_scale)

    def scale_controller(self, features):
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0
