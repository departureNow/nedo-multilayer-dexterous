"""100% Pure Contact-Aware NeDO Cloth Solver (Zero External XPBD, Zero Vertex Pinning).

Supports clean 4-way A/B ablation inside a single CUDA-Graph-captured iteration loop:
  - contact_aware: 24-ch Contact-Aware GNN + Per-Vertex Step Gate (vs 9-ch pretrained baseline)
  - refresh_every: intra-iteration body contact re-query interval (0 = frozen at step start)
  - body_ccd:      intra-iteration body-cloth TOI + BVH ray-cast CCD truncation
  - lagged_load:   IPC-style frozen normal load across inner iterations for convex tangential friction
  - body_mu:       per-component friction array (e.g. smooth table vs high-grip XHand silicone)
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import warp as wp

import sys
from paths import NEDO_ROOT
if str(NEDO_ROOT) not in sys.path:
    sys.path.insert(0, str(NEDO_ROOT))

from nedo.collision import BodyContactQuery, DAT, Detector
from nedo.collision.body import BodyShape
from nedo.config import SolverConfig, load_checkpoint
from nedo.energy.kernels import (
    build_primitive_spheres,
    cloth_ee_gradient,
    cloth_ee_gradient_pinch,
    cloth_vt_gradient,
    cloth_vt_gradient_pinch,
    elasticity_gradient,
    mark_hand_pinch_zone,
    reverse_body_ee_gradient,
    reverse_body_vt_gradient,
    snapshot_body_load,
    snapshot_cloth_ee_load,
    snapshot_cloth_vt_load,
    vertex_gradient,
    vertex_gradient_contact_features,
)
from nedo.nn.fused import FusedOptimizer
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.state import ContactPairs, ContactPlanes, ContactSnapshot, History, State
from nedo.warp_utils import KernelLauncher, from_torch, warp_stream


DEFAULT_PRETRAINED = NEDO_ROOT / "checkpoints" / "2026-12-05.pt"


def load_nedo_network(
    weights_path: str | Path = DEFAULT_PRETRAINED,
    device: torch.device | str = "cuda",
) -> LearnedOptimizer:
    """Load either a legacy 9-ch checkpoint or a new Contact-Aware 24-ch checkpoint."""
    ckpt = load_checkpoint(weights_path)
    net_cfg = ckpt.get("config", {}).get("network", {})
    sd = ckpt["network"]
    in_ch = int(net_cfg.get("in_channels", sd["input_encoder.0.weight"].shape[1]))
    per_vertex_gate = bool(net_cfg.get("per_vertex_gate", "gate_head.0.weight" in sd))
    net = LearnedOptimizer(
        width=int(net_cfg.get("width", 96)),
        depth=int(net_cfg.get("depth", 1)),
        initial_scale=float(net_cfg.get("initial_scale", 1e-4)),
        in_channels=in_ch,
        per_vertex_gate=per_vertex_gate,
    ).to(device).eval()
    net.load_state_dict(sd)
    return net


class PureContactAwareNeDOSolver:
    """100% Pure NeDO Solver with optional Contact-Aware GNN, intra-iteration refresh, and body CCD."""

    def __init__(
        self,
        model,
        body_faces: torch.Tensor,
        *,
        network: LearnedOptimizer | None = None,
        weights_path: str | Path = DEFAULT_PRETRAINED,
        solver_config: SolverConfig | None = None,
        body_mu: torch.Tensor | list[float] | None = None,
        refresh_every: int = 4,
        body_ccd: bool = True,
        lagged_load: bool = False,
        ccd_gamma: float = 0.85,
        component_groups: list[torch.Tensor] | None = None,
        group_slots: list[int] | None = None,
        static_components: set[int] | None = None,
        analytic_ground_y: float | None = None,
        iterations_low: int = 0,
        pinch_cloth_boost: bool = False,
        pinch_k_scale: float = 3.0,
        pinch_mu_scale: float = 1.4,
        reverse_body_vt: bool = False,
        reverse_vt_stiffness_scale: float = 1.0,
        reverse_vt_max_pairs: int = 65536,
        reverse_body_ee: bool = False,
        reverse_ee_stiffness_scale: float = 1.0,
        reverse_ee_sharp_deg: float = 15.0,
        reverse_ee_max_pairs: int = 65536,
    ):
        wp.init()
        self.model = model
        self.device = model.rest.device
        self.config = solver_config or SolverConfig(iterations=14, cuda_graph=True, reuse_contacts=True, dat=True)
        self.network = network.to(self.device).eval() if network is not None else load_nedo_network(weights_path, self.device)
        self.contact_aware = getattr(self.network, "in_channels", 9) > 9
        self.refresh_every = int(refresh_every)
        self.body_ccd = bool(body_ccd)
        self.lagged_load = bool(lagged_load)
        self.ccd_gamma = float(ccd_gamma)
        self.iterations_low = int(iterations_low)
        self.pinch_cloth_boost = bool(pinch_cloth_boost)
        self.pinch_k_scale = float(pinch_k_scale)
        self.pinch_mu_scale = float(pinch_mu_scale)
        self.reverse_body_vt = bool(reverse_body_vt)
        self.reverse_vt_stiffness_scale = float(reverse_vt_stiffness_scale)
        self._rev_vt_max_pairs = int(reverse_vt_max_pairs)
        self.reverse_body_ee = bool(reverse_body_ee)
        self.reverse_ee_stiffness_scale = float(reverse_ee_stiffness_scale)
        self.reverse_ee_sharp_deg = float(reverse_ee_sharp_deg)
        self._rev_ee_max_pairs = int(reverse_ee_max_pairs)

        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(self.device)).sm_count
        self.contact_launch_size = sm_count * 16 * 256

        # Build mesh graph & fused Triton optimizer
        n = len(model.rest)
        loops = torch.arange(n, device=self.device).expand(2, -1)
        g_edges = model.edges if model.graph_edges is None else model.graph_edges
        edges = torch.cat((g_edges.T, g_edges.T.flip(0), loops), dim=1)
        self.graph = MeshGraph.build(edges, n)
        self.use_fused = FusedOptimizer.supports(self.network)
        self.infer_net = FusedOptimizer(self.network, self.graph, n) if self.use_fused else self.network

        # Static Warp views for cloth elasticity
        self._mass_t = model.vertex_mass.contiguous()
        self._faces_t = model.faces.int().contiguous()
        self._dm_t = model.dm_inverse.contiguous()
        self._area_t = model.face_area.contiguous()
        self._hinges_t = model.bending_indices.int().contiguous()
        self._bweight_t = model.bending_weight.contiguous()
        self._edges_t = model.edges.int().contiguous()
        self._mass_wp = from_torch(self._mass_t)
        self._faces_wp = from_torch(self._faces_t)
        self._dm_wp = from_torch(self._dm_t)
        self._area_wp = from_torch(self._area_t)
        self._hinges_wp = from_torch(self._hinges_t)
        self._bweight_wp = from_torch(self._bweight_t)
        self._edges_wp = from_torch(self._edges_t)

        self._face_spheres = model.rest.new_empty((len(model.faces), 4))
        self._edge_spheres = model.rest.new_empty((len(model.edges), 4))
        self._face_spheres_wp = from_torch(self._face_spheres, dtype=wp.vec4)
        self._edge_spheres_wp = from_torch(self._edge_spheres, dtype=wp.vec4)
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_spheres = from_torch(model.rest.new_empty((0, 4)), dtype=wp.vec4)

        # Body contact query & per-component friction
        self.body_query = BodyContactQuery(
            body_faces.to(device=self.device, dtype=torch.int32),
            component_groups=component_groups,
            group_slots=group_slots,
            static_components=static_components,
            analytic_ground_y=analytic_ground_y,
        )
        n_slots = self.body_query.num_slots
        n_sub = self.body_query.num_sub_shapes
        self._body_planes = self.body_query.allocate_planes(n, self.device)
        pf_shape = (n,) if n_sub == 1 else (n, n_sub)
        self._body_prev_faces = torch.full(pf_shape, -1, dtype=torch.int32, device=self.device)
        self._body_cull_radius = max(0.035, 6.0 * model.config.body_contact_radius)

        if body_mu is not None:
            # Auto-expand per-group body_mu to per-slot body_mu when grouped Top-K slots > n_groups
            if len(body_mu) == len(self.body_query.components) and len(body_mu) != n_slots:
                expanded = []
                so = self.body_query._slot_offsets_list
                for g, val in enumerate(body_mu):
                    expanded.extend([float(val)] * (so[g + 1] - so[g]))
                body_mu = expanded
            self._body_mu_t = torch.as_tensor(body_mu, dtype=torch.float32, device=self.device).contiguous()
        else:
            self._body_mu_t = torch.empty(0, dtype=torch.float32, device=self.device)
        self._body_mu_wp = from_torch(self._body_mu_t)

        if self.lagged_load:
            self._lagged_load_t = torch.zeros((n, n_slots), dtype=torch.float32, device=self.device)
        else:
            self._lagged_load_t = torch.empty((0, 0), dtype=torch.float32, device=self.device)
        self._lagged_load_wp = from_torch(self._lagged_load_t)

        # Buffers for gradient, contact features, pinch-zone cloth boost, and CCD
        self._grad_buf = torch.empty_like(model.rest)
        self._cf_buf = torch.zeros((n, 12), dtype=torch.float32, device=self.device)
        self._hdiag_buf = torch.ones((n,), dtype=torch.float32, device=self.device)
        self._ccd_buf = torch.empty_like(model.rest)
        self._pinch_flag_t = torch.zeros((n,), dtype=torch.float32, device=self.device)
        self._pinch_flag_wp = from_torch(self._pinch_flag_t)
        self._cloth_vt_lag_t = torch.empty(0, dtype=torch.float32, device=self.device)
        self._cloth_ee_lag_t = torch.empty(0, dtype=torch.float32, device=self.device)
        if self.reverse_body_vt:
            self._rev_vt_idx = torch.empty(self._rev_vt_max_pairs, dtype=torch.int32, device=self.device)
            self._rev_vt_face = torch.empty(self._rev_vt_max_pairs, dtype=torch.int32, device=self.device)
            self._rev_vt_count = torch.zeros(1, dtype=torch.int32, device=self.device)
            self._rev_vt_query_r = max(0.035, 6.0 * model.config.body_contact_radius)
        else:
            self._rev_vt_idx = None
            self._rev_vt_face = None
            self._rev_vt_count = None
            self._rev_vt_query_r = 0.0
        if self.reverse_body_ee:
            self._rev_ee_idx = torch.empty(self._rev_ee_max_pairs, dtype=torch.int32, device=self.device)
            self._rev_ee_edge = torch.empty(self._rev_ee_max_pairs, dtype=torch.int32, device=self.device)
            self._rev_ee_count = torch.zeros(1, dtype=torch.int32, device=self.device)
            self._rev_ee_query_r = max(0.035, 6.0 * model.config.body_contact_radius)
        else:
            self._rev_ee_idx = None
            self._rev_ee_edge = None
            self._rev_ee_count = None
            self._rev_ee_query_r = 0.0

        # Cloth self-collision detector & DAT
        self.detector = Detector(model, self.config)
        self.dat = DAT(model, query_radius=self.config.query_radius, gamma=self.config.dat_gamma) if self.config.dat else None
        self._empty_pairs = ContactPairs(*(torch.empty(0, dtype=torch.int32, device=self.device) for _ in range(4)))

        self.state = State(
            positions=model.rest.clone(),
            velocity=torch.zeros_like(model.rest),
        )
        self._iter_graph = None
        self._iter_graph_low = None

    @torch.no_grad()
    def _compute_gradient(self, cand, inert, pos, bc, pairs, pair_counts=None,
                          reuse_spheres: bool = False, use_pinch_boost: bool | None = None,
                          b_curr=None, b_next=None, use_reverse_vt: bool = False, use_reverse_ee: bool = False):
        cfg = self.model.config
        mat = self.model.material
        eps = cfg.friction_eps * cfg.dt
        bulk = mat.tri_ka + mat.tri_ke
        slope = (bulk * (1e-10 - 1.0) - mat.tri_ke) / 2e-10
        grad = self._grad_buf
        cloth_fric = mat.friction if mat.cloth_friction is None else mat.cloth_friction
        counts_arg = self._empty_counts if pair_counts is None else pair_counts
        boost_on = self.pinch_cloth_boost if use_pinch_boost is None else bool(use_pinch_boost)

        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            if self.contact_aware or self._body_mu_t.numel() > 0 or self.lagged_load:
                self.launcher.launch(
                    vertex_gradient_contact_features,
                    len(cand),
                    inputs=[
                        (cand, wp.vec3), (inert, wp.vec3), (pos, wp.vec3), self._mass_wp,
                        cfg.dt, cfg.gravity,
                        (bc.collision_points, wp.vec3),
                        (bc.collision_displacement, wp.vec3),
                        (bc.collision_normals, wp.vec3),
                        cfg.body_contact_radius, cfg.body_contact_stiffness, mat.friction, eps,
                        self._body_mu_wp, self._lagged_load_wp,
                        (grad, wp.vec3), (self._cf_buf, wp.float32), (self._hdiag_buf, wp.float32),
                    ],
                )
            else:
                self.launcher.launch(
                    vertex_gradient,
                    len(cand),
                    inputs=[
                        (cand, wp.vec3), (inert, wp.vec3), (pos, wp.vec3), self._mass_wp,
                        cfg.dt, cfg.gravity,
                        (bc.collision_points, wp.vec3),
                        (bc.collision_displacement, wp.vec3),
                        (bc.collision_normals, wp.vec3),
                        cfg.body_contact_radius, cfg.body_contact_stiffness, mat.friction, eps,
                        (grad, wp.vec3),
                    ],
                )

            if use_reverse_vt and b_curr is not None and b_next is not None and self._rev_vt_idx is not None:
                n_sub = len(self.body_query.sub_components)
                single_mesh = wp.uint64(self.body_query.mesh.id) if (n_sub == 1 and self.body_query.mesh is not None) else wp.uint64(0)
                shapes = self.body_query.shape_array if n_sub > 1 else wp.empty(0, dtype=BodyShape, device=str(self.device))
                rev_stride = min(self._rev_vt_idx.shape[0], self.contact_launch_size)
                self.launcher.launch(
                    reverse_body_vt_gradient,
                    rev_stride,
                    inputs=[
                        (cand, wp.vec3),
                        (pos, wp.vec3),
                        self._faces_wp,
                        (b_curr, wp.vec3),
                        (b_next, wp.vec3),
                        self.body_query._rev_v_normals_wp,
                        shapes,
                        single_mesh,
                        self.body_query._rev_v_ids_wp,
                        self.body_query._rev_v_sub_wp,
                        self.body_query._rev_v_slot_wp,
                        self._rev_vt_idx,
                        self._rev_vt_face,
                        self._rev_vt_count,
                        cfg.body_contact_radius,
                        cfg.body_contact_stiffness * self.reverse_vt_stiffness_scale,
                        mat.friction,
                        self._body_mu_wp,
                        eps,
                        rev_stride,
                        (grad, wp.vec3),
                    ],
                )

            if use_reverse_ee and b_curr is not None and b_next is not None and self._rev_ee_idx is not None and len(self.body_query._rev_e_quads) > 0:
                n_sub = len(self.body_query.sub_components)
                single_mesh = wp.uint64(self.body_query.mesh.id) if (n_sub == 1 and self.body_query.mesh is not None) else wp.uint64(0)
                shapes = self.body_query.shape_array if n_sub > 1 else wp.empty(0, dtype=BodyShape, device=str(self.device))
                rev_e_stride = min(self._rev_ee_idx.shape[0], self.contact_launch_size)
                self.launcher.launch(
                    reverse_body_ee_gradient,
                    rev_e_stride,
                    inputs=[
                        (cand, wp.vec3),
                        (pos, wp.vec3),
                        self._edges_wp,
                        (b_curr, wp.vec3),
                        (b_next, wp.vec3),
                        self.body_query._rev_e_quads_wp,
                        self.body_query._rev_e_normals_wp,
                        shapes,
                        single_mesh,
                        self.body_query._rev_e_sub_wp,
                        self.body_query._rev_e_slot_wp,
                        self._rev_ee_idx,
                        self._rev_ee_edge,
                        self._rev_ee_count,
                        cfg.body_contact_radius,
                        cfg.body_contact_stiffness * self.reverse_ee_stiffness_scale,
                        mat.friction,
                        self._body_mu_wp,
                        eps,
                        self.config.edge_eps,
                        rev_e_stride,
                        (grad, wp.vec3),
                    ],
                )

            ecount = max(len(self.model.faces), len(self.model.bending_indices))
            if ecount > 0:
                self.launcher.launch(
                    elasticity_gradient,
                    ecount,
                    inputs=[
                        (cand, wp.vec3), self._faces_wp, self._dm_wp, self._area_wp,
                        self._hinges_wp, self._bweight_wp, mat.tri_ke, bulk, slope, (grad, wp.vec3),
                    ],
                )

            if pairs is not None and cfg.cloth_contact_stiffness != 0.0:
                vt_cap = len(pairs.vertex_ids)
                ee_cap = len(pairs.edge_a)
                if vt_cap or ee_cap:
                    fs_wp = self._face_spheres_wp if vt_cap else self._empty_spheres
                    es_wp = self._edge_spheres_wp if ee_cap else self._empty_spheres
                    if not reuse_spheres:
                        prim_dim = max(len(self.model.faces) if vt_cap else 0, len(self.model.edges) if ee_cap else 0)
                        self.launcher.launch(build_primitive_spheres, prim_dim,
                                             inputs=[(cand, wp.vec3), self._faces_wp, self._edges_wp, fs_wp, es_wp])
                if vt_cap:
                    stride = min(vt_cap, self.contact_launch_size)
                    if boost_on:
                        vt_lag = self._cloth_vt_lag_t if len(self._cloth_vt_lag_t) >= vt_cap else self._cloth_vt_lag_t.new_empty(0)
                        self.launcher.launch(
                            cloth_vt_gradient_pinch, stride,
                            inputs=[
                                (cand, wp.vec3), (pos, wp.vec3), self._faces_wp, fs_wp,
                                pairs.vertex_ids, pairs.face_ids,
                                cfg.cloth_contact_radius, cfg.cloth_contact_stiffness, cloth_fric, eps,
                                self._pinch_flag_wp, self.pinch_k_scale, self.pinch_mu_scale,
                                vt_lag, counts_arg, stride, (grad, wp.vec3),
                            ],
                        )
                    else:
                        self.launcher.launch(
                            cloth_vt_gradient, stride,
                            inputs=[
                                (cand, wp.vec3), (pos, wp.vec3), self._faces_wp, fs_wp,
                                pairs.vertex_ids, pairs.face_ids,
                                cfg.cloth_contact_radius, cfg.cloth_contact_stiffness, cloth_fric, eps,
                                counts_arg, stride, (grad, wp.vec3),
                            ],
                        )
                if ee_cap:
                    stride = min(ee_cap, self.contact_launch_size)
                    if boost_on:
                        ee_lag = self._cloth_ee_lag_t if len(self._cloth_ee_lag_t) >= ee_cap else self._cloth_ee_lag_t.new_empty(0)
                        self.launcher.launch(
                            cloth_ee_gradient_pinch, stride,
                            inputs=[
                                (cand, wp.vec3), (pos, wp.vec3), self._edges_wp, es_wp,
                                pairs.edge_a, pairs.edge_b,
                                cfg.cloth_contact_radius, cfg.cloth_contact_stiffness, cloth_fric, eps,
                                self.config.edge_eps,
                                self._pinch_flag_wp, self.pinch_k_scale, self.pinch_mu_scale,
                                ee_lag, counts_arg, stride, (grad, wp.vec3),
                            ],
                        )
                    else:
                        self.launcher.launch(
                            cloth_ee_gradient, stride,
                            inputs=[
                                (cand, wp.vec3), (pos, wp.vec3), self._edges_wp, es_wp,
                                pairs.edge_a, pairs.edge_b,
                                cfg.cloth_contact_radius, cfg.cloth_contact_stiffness, cloth_fric, eps,
                                self.config.edge_eps, counts_arg, stride, (grad, wp.vec3),
                            ],
                        )
        return grad

    @torch.no_grad()
    def _snapshot_lagged(self, cand, bc, pairs=None, pair_counts=None, do_pinch_boost: bool = True) -> bool:
        cfg = self.model.config
        spheres_built = False
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            if self.lagged_load:
                self.launcher.launch(
                    snapshot_body_load,
                    len(cand),
                    inputs=[
                        (cand, wp.vec3),
                        (bc.collision_points, wp.vec3),
                        (bc.collision_normals, wp.vec3),
                        cfg.body_contact_radius,
                        cfg.body_contact_stiffness,
                        self._lagged_load_wp,
                    ],
                )
            if self.pinch_cloth_boost and do_pinch_boost:
                bq = self.body_query
                glo = bq._group_bounds_lo_wp if getattr(bq, "_use_grouped_union", False) else bq._bounds_lo_wp
                ghi = bq._group_bounds_hi_wp if getattr(bq, "_use_grouped_union", False) else bq._bounds_hi_wp
                self.launcher.launch(
                    mark_hand_pinch_zone,
                    len(cand),
                    inputs=[
                        (cand, wp.vec3),
                        (bc.collision_points, wp.vec3),
                        (bc.collision_normals, wp.vec3),
                        glo,
                        ghi,
                        bq._slot_offsets_wp,
                        self._body_mu_wp,
                        cfg.body_contact_radius,
                        self._pinch_flag_wp,
                    ],
                )
                if pairs is not None and cfg.cloth_contact_stiffness != 0.0:
                    vt_cap = len(pairs.vertex_ids)
                    ee_cap = len(pairs.edge_a)
                    counts_arg = self._empty_counts if pair_counts is None else pair_counts
                    if vt_cap or ee_cap:
                        fs_wp = self._face_spheres_wp if vt_cap else self._empty_spheres
                        es_wp = self._edge_spheres_wp if ee_cap else self._empty_spheres
                        prim_dim = max(len(self.model.faces) if vt_cap else 0, len(self.model.edges) if ee_cap else 0)
                        self.launcher.launch(build_primitive_spheres, prim_dim,
                                             inputs=[(cand, wp.vec3), self._faces_wp, self._edges_wp, fs_wp, es_wp])
                        spheres_built = True
                    if vt_cap and len(self._cloth_vt_lag_t) >= vt_cap:
                        stride = min(vt_cap, self.contact_launch_size)
                        self.launcher.launch(
                            snapshot_cloth_vt_load, stride,
                            inputs=[
                                (cand, wp.vec3), self._faces_wp, fs_wp,
                                pairs.vertex_ids, pairs.face_ids,
                                cfg.cloth_contact_radius, cfg.cloth_contact_stiffness,
                                self._pinch_flag_wp, self.pinch_k_scale,
                                counts_arg, stride, self._cloth_vt_lag_t,
                            ],
                        )
                    if ee_cap and len(self._cloth_ee_lag_t) >= ee_cap:
                        stride = min(ee_cap, self.contact_launch_size)
                        self.launcher.launch(
                            snapshot_cloth_ee_load, stride,
                            inputs=[
                                (cand, wp.vec3), self._edges_wp, es_wp,
                                pairs.edge_a, pairs.edge_b,
                                cfg.cloth_contact_radius, cfg.cloth_contact_stiffness,
                                self.config.edge_eps,
                                self._pinch_flag_wp, self.pinch_k_scale,
                                counts_arg, stride, self._cloth_ee_lag_t,
                            ],
                        )
        return spheres_built

    @torch.no_grad()
    def _run_iterations_eager(self, cand, inert, pos, b_curr, b_next, bc, snap, hist, pair_counts=None, n_iters: int | None = None, low_mode: bool = False):
        needs_refresh = None
        cfg = self.model.config
        do_pinch_boost = self.pinch_cloth_boost and (not low_mode)
        spheres_ready = False
        if self.lagged_load or do_pinch_boost:
            spheres_ready = self._snapshot_lagged(
                cand, bc, snap.contacts, pair_counts=pair_counts, do_pinch_boost=do_pinch_boost
            )
        iters = self.config.iterations if n_iters is None else int(n_iters)
        do_refresh = (not low_mode) and (self.refresh_every > 0)
        do_ccd = (not low_mode) and self.body_ccd
        for it in range(iters):
            if do_refresh and it > 0 and (it % self.refresh_every == 0):
                self.body_query.query_into(
                    cand, b_next, b_curr, bc,
                    max_dist=self._body_cull_radius,
                    cull_radius=self._body_cull_radius,
                    prev_faces=self._body_prev_faces,
                    refit=False,
                )
                if self.lagged_load or do_pinch_boost:
                    spheres_ready = self._snapshot_lagged(
                        cand, bc, snap.contacts, pair_counts=pair_counts, do_pinch_boost=do_pinch_boost
                    )

            grad = self._compute_gradient(
                cand, inert, pos, bc, snap.contacts, pair_counts=pair_counts,
                reuse_spheres=spheres_ready, use_pinch_boost=do_pinch_boost,
                b_curr=b_curr, b_next=b_next,
                use_reverse_vt=(self.reverse_body_vt and (not low_mode)),
                use_reverse_ee=(self.reverse_body_ee and (not low_mode)),
            )
            spheres_ready = False
            if self.contact_aware:
                update, new_h = self.infer_net(
                    gradient=grad[None],
                    history=hist,
                    pinned=self.model.pinned,
                    graph=self.graph,
                    contact_features=self._cf_buf[None],
                    h_diag=self._hdiag_buf[None],
                    radius_ref=cfg.body_contact_radius,
                )
            else:
                update, new_h = self.infer_net(
                    gradient=grad[None],
                    history=hist,
                    pinned=self.model.pinned,
                    graph=self.graph,
                )
            proposed = cand + update[0]
            if do_ccd:
                proposed = self.body_query.ccd_truncate(
                    cand, proposed, bc,
                    body_radius=cfg.body_contact_radius,
                    gamma=self.ccd_gamma,
                    out=self._ccd_buf,
                )
            if self.dat is not None:
                proj = self.dat.project(snap, proposed, cand, pair_counts=pair_counts)
                next_pos = proj.positions
                needs_refresh = proj.needs_refresh
            else:
                next_pos = proposed
            hist = History(new_h.last_gradient, (next_pos - cand)[None], new_h.log_scale)
            cand = next_pos
        return cand, hist, needs_refresh

    @torch.no_grad()
    def _sync_static_pairs(self, snap: ContactSnapshot):
        pairs = snap.contacts
        nv = pairs.vertex_ids.numel()
        ne = pairs.edge_a.numel()
        if not hasattr(self, "_g_vt_v") or nv > len(self._g_vt_v) or ne > len(self._g_ee_a):
            vt_cap = max(65536, int(nv * 2))
            ee_cap = max(131072, int(ne * 2))
            self._g_vt_v = torch.empty(vt_cap, dtype=torch.int32, device=self.device)
            self._g_vt_f = torch.empty(vt_cap, dtype=torch.int32, device=self.device)
            self._g_ee_a = torch.empty(ee_cap, dtype=torch.int32, device=self.device)
            self._g_ee_b = torch.empty(ee_cap, dtype=torch.int32, device=self.device)
            if self.pinch_cloth_boost:
                self._cloth_vt_lag_t = torch.zeros(vt_cap, dtype=torch.float32, device=self.device)
                self._cloth_ee_lag_t = torch.zeros(ee_cap, dtype=torch.float32, device=self.device)
            self._g_ref = snap.reference.clone()
            self._g_pair_counts = torch.zeros(2, dtype=torch.int32, device=self.device)
            self._g_snap = ContactSnapshot(self._g_ref, ContactPairs(self._g_vt_v, self._g_vt_f, self._g_ee_a, self._g_ee_b))
            self._iter_graph = None
            self._iter_graph_low = None
        if nv > 0:
            self._g_vt_v[:nv].copy_(pairs.vertex_ids)
            self._g_vt_f[:nv].copy_(pairs.face_ids)
        if ne > 0:
            self._g_ee_a[:ne].copy_(pairs.edge_a)
            self._g_ee_b[:ne].copy_(pairs.edge_b)
        self._g_ref.copy_(snap.reference)
        self._g_pair_counts[0] = nv
        self._g_pair_counts[1] = ne

    @torch.no_grad()
    def _ensure_iter_graph(self, st, b_curr, b_next):
        if self._iter_graph is not None:
            return
        if not hasattr(self, "_g_pos"):
            self._g_pos = st.positions.clone()
            self._g_inert = st.inertial.clone()
            self._g_cand = st.candidate.clone()
            self._g_b_curr = b_curr.clone()
            self._g_b_next = b_next.clone()
            self._g_h_grad = st.history.last_gradient.clone()
            self._g_h_upd = st.history.last_update.clone()
            self._g_h_scale = st.history.log_scale.clone()
            # Bind _body_planes directly as graph buffer (eliminates 6 large copies/step!)
            self._g_bc = self._body_planes

        self._g_pos.copy_(st.positions)
        self._g_inert.copy_(st.inertial)
        self._g_cand.copy_(st.candidate)
        self._g_b_curr.copy_(b_curr)
        self._g_b_next.copy_(b_next)
        self._g_h_grad.copy_(st.history.last_gradient)
        self._g_h_upd.copy_(st.history.last_update)
        self._g_h_scale.copy_(st.history.log_scale)

        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            h_in = History(self._g_h_grad, self._g_h_upd, self._g_h_scale)
            self._run_iterations_eager(
                self._g_cand, self._g_inert, self._g_pos, self._g_b_curr, self._g_b_next,
                self._g_bc, self._g_snap, h_in, pair_counts=self._g_pair_counts,
                n_iters=self.config.iterations,
            )
        torch.cuda.current_stream(self.device).wait_stream(side)

        def _capture(n_it: int, low_mode: bool):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=side):
                h_in = History(self._g_h_grad, self._g_h_upd, self._g_h_scale)
                cand_out, h_out, ref_out = self._run_iterations_eager(
                    self._g_cand, self._g_inert, self._g_pos, self._g_b_curr, self._g_b_next,
                    self._g_bc, self._g_snap, h_in, pair_counts=self._g_pair_counts,
                    n_iters=n_it, low_mode=low_mode,
                )
                self._g_cand.copy_(cand_out)
                self._g_h_grad.copy_(h_out.last_gradient)
                self._g_h_upd.copy_(h_out.last_update)
                self._g_h_scale.copy_(h_out.log_scale)
                ref_slot = ref_out
            return g, ref_slot

        self._iter_graph, self._g_refresh_out = _capture(self.config.iterations, False)
        if 0 < self.iterations_low < self.config.iterations:
            self._iter_graph_low, self._g_refresh_out_low = _capture(self.iterations_low, True)
        else:
            self._iter_graph_low, self._g_refresh_out_low = None, None

    @torch.no_grad()
    def step(self, body_current: torch.Tensor, body_next: torch.Tensor, *, use_low_iters: bool = False) -> dict:
        t0 = time.perf_counter()
        st = self.state
        cfg = self.model.config
        dt = cfg.dt
        damping = math.exp(-cfg.damping_rate * dt) if cfg.damping_rate else 1.0

        self.body_query.query_into(
            st.positions, body_next, body_current, self._body_planes,
            max_dist=self._body_cull_radius,
            cull_radius=self._body_cull_radius,
            prev_faces=self._body_prev_faces,
            refit=True,
        )
        st.body_contact = self._body_planes
        st.inertial = st.positions + (dt * damping) * st.velocity

        snapshot_updated = False
        if self.dat is not None:
            if not self.config.reuse_contacts or st.collision_snapshot is None:
                pairs = self.detector.detect(st.positions, self.config.query_radius, capture=True)
                st.collision_snapshot = ContactSnapshot(st.positions.clone(), pairs)
                snapshot_updated = True
            proj = self.dat.project(st.collision_snapshot, st.inertial, st.positions)
            st.candidate = proj.positions.detach()
            if proj.needs_refresh[0]:
                pairs = self.detector.detect(st.candidate, self.config.query_radius, capture=True)
                st.collision_snapshot = ContactSnapshot(st.candidate.clone(), pairs)
                snapshot_updated = True
        else:
            if cfg.cloth_contact_stiffness == 0.0:
                st.collision_snapshot = ContactSnapshot(st.inertial.clone(), self._empty_pairs)
            else:
                pairs = self.detector.detect(st.inertial, self.config.query_radius, capture=True)
                st.collision_snapshot = ContactSnapshot(st.inertial.clone(), pairs)
            st.candidate = st.inertial.detach()
            snapshot_updated = True

        if (self.reverse_body_vt or self.reverse_body_ee) and (not use_low_iters):
            fs_wp = self._face_spheres_wp if self.reverse_body_vt else self._empty_spheres
            es_wp = self._edge_spheres_wp if self.reverse_body_ee else self._empty_spheres
            prim_dim = max(
                len(self.model.faces) if self.reverse_body_vt else 0,
                len(self.model.edges) if self.reverse_body_ee else 0,
            )
            if prim_dim > 0:
                with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                    self.launcher.launch(
                        build_primitive_spheres,
                        prim_dim,
                        inputs=[(st.candidate, wp.vec3), self._faces_wp, self._edges_wp, fs_wp, es_wp],
                    )
            if self.reverse_body_vt:
                self.body_query.detect_reverse_vt(
                    body_next,
                    self._face_spheres_wp,
                    len(self.model.faces),
                    self._rev_vt_query_r,
                    self._rev_vt_idx,
                    self._rev_vt_face,
                    self._rev_vt_count,
                )
            if self.reverse_body_ee:
                self.body_query.detect_reverse_ee(
                    body_next,
                    self._edge_spheres_wp,
                    len(self.model.edges),
                    self._rev_ee_query_r,
                    self._rev_ee_idx,
                    self._rev_ee_edge,
                    self._rev_ee_count,
                    sharp_deg=self.reverse_ee_sharp_deg,
                )

        history_reset = st.history is None
        if history_reset:
            st.history = self.network.initial_history(st.positions[None])

        if self.config.cuda_graph:
            if snapshot_updated or not hasattr(self, "_g_vt_v"):
                self._sync_static_pairs(st.collision_snapshot)
            self._ensure_iter_graph(st, body_current, body_next)
            self._g_pos.copy_(st.positions)
            self._g_inert.copy_(st.inertial)
            self._g_cand.copy_(st.candidate)
            self._g_b_curr.copy_(body_current)
            self._g_b_next.copy_(body_next)
            if history_reset or (st.history.last_gradient.data_ptr() != self._g_h_grad.data_ptr()):
                self._g_h_grad.copy_(st.history.last_gradient)
                self._g_h_upd.copy_(st.history.last_update)
                self._g_h_scale.copy_(st.history.log_scale)
            if use_low_iters and self._iter_graph_low is not None:
                self._iter_graph_low.replay()
                ref_out = self._g_refresh_out_low
            else:
                self._iter_graph.replay()
                ref_out = self._g_refresh_out
            st.history = History(self._g_h_grad, self._g_h_upd, self._g_h_scale)
            st.velocity.copy_(self._g_cand).sub_(st.positions).mul_(1.0 / dt)
            st.positions.copy_(self._g_cand)
            st.candidate = st.positions
            if self.dat is not None and ref_out is not None and ref_out[0]:
                pairs = self.detector.detect(st.positions, self.config.query_radius, capture=True)
                st.collision_snapshot = ContactSnapshot(st.positions.clone(), pairs)
                self._sync_static_pairs(st.collision_snapshot)
        else:
            n_it = self.iterations_low if (use_low_iters and self.iterations_low > 0) else self.config.iterations
            cand_out, h_out, ref_out = self._run_iterations_eager(
                st.candidate, st.inertial, st.positions, body_current, body_next,
                st.body_contact, st.collision_snapshot, st.history, n_iters=n_it,
            )
            st.candidate = cand_out.detach()
            st.history = History(h_out.last_gradient.detach(), h_out.last_update.detach(), h_out.log_scale.detach())
            if self.dat is not None and ref_out is not None and ref_out[0]:
                pairs = self.detector.detect(st.candidate, self.config.query_radius, capture=True)
                st.collision_snapshot = ContactSnapshot(st.candidate.clone(), pairs)
            st.velocity = (st.candidate - st.positions) / dt
            st.positions = st.candidate.detach()

        st.frame += 1
        return {"step_ms": (time.perf_counter() - t0) * 1000.0}
