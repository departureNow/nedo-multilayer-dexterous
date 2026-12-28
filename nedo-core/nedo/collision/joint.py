from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import torch

from ..state import ContactPairs, ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch
from .body import _components
from .dat import DAT
from .hash import Detector, query_bipartite
from .topology import contact_filter_keys, mesh_topology


@dataclass(frozen=True)
class JointBodyConfig:
    refresh_interval: int | None = 1
    self_contact: bool = False
    pair_contact_stiffness: float = 0.0
    pair_contact_radius: float | None = None
    non_tearing: bool = False
    decoupled_sliding: bool = False
    comoving_frame: bool = False
    tangent_keep: float = 1.0
    body_strain_limit: float = 0.25
    body_relax_passes: int = 48
    max_local_body_step: float = 0.0
    max_substeps: int = 4
    dat_mode: str | None = None


@dataclass(frozen=True)
class _JointMesh:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    config: object
    faces_i32: torch.Tensor | None = None
    edges_i32: torch.Tensor | None = None
    vertex_triangle_filter: torch.Tensor | None = None
    edge_edge_filter: torch.Tensor | None = None


def _primitive_extents(positions, primitives):
    pts = positions[primitives]
    return (pts.max(1).values - pts.min(1).values).max(1).values


def _remap_keys(keys, old_cols, new_cols, row_offset=0, col_offset=0):
    return (keys // old_cols + row_offset) * new_cols + (keys % old_cols + col_offset)


class BodyDAT:
    def __init__(self, cloth, body, body_faces, solver_config, config: JointBodyConfig):
        self.nv = len(cloth.rest)
        self.nf = len(cloth.faces)
        self.ne = len(cloth.edges)
        self.config = config
        self.body_surface = torch.zeros(len(body), dtype=torch.bool, device=body.device)
        self.body_surface[body_faces.flatten()] = True
        self.has_unused_vertices = not bool(self.body_surface.all())
        self.surface_vertices = torch.cat((torch.ones(self.nv, dtype=torch.bool, device=body.device),
                                           self.body_surface))

        # Build connected-component IDs per body vertex (-1 for unused vertices) for non-tearing advancement
        # and choose the primary moving body component as the comoving frame anchor.
        self.body_comp_id = torch.full((len(body),), -1, dtype=torch.int32, device=body.device)
        body_comps = _components(body_faces) if len(body_faces) else []
        comp_vert_sets = []
        for cid, comp_f in enumerate(body_comps):
            v_ids = torch.unique(comp_f)
            self.body_comp_id[v_ids] = cid
            comp_vert_sets.append(v_ids)
        self.num_body_comps = max(len(body_comps), 1)
        self._body_comp_id_wp = from_torch(self.body_comp_id)
        self._comp_alpha = torch.ones(self.num_body_comps, dtype=torch.float32, device=body.device)
        self._comp_ball_alpha = torch.ones(self.num_body_comps, dtype=torch.float32, device=body.device)
        total_surf = int(self.body_surface.sum().item())
        if comp_vert_sets and max(len(vs) for vs in comp_vert_sets) > 0.5 * total_surf:
            self.comoving_anchor_indices = max(comp_vert_sets, key=len)
        else:
            self.comoving_anchor_indices = self.body_surface.nonzero().flatten()

        body_edges, _, _ = mesh_topology(body_faces)
        # Bridge attached human sub-components (e.g. hair, eyeballs, fingers) to the main body
        # and compute exact body graph diameter so _relax_body_lag_edges covers every hop without tearing.
        bridge_edges = []
        if len(comp_vert_sets) > 1 and len(self.comoving_anchor_indices) > 0:
            main_ids = self.comoving_anchor_indices
            main_pts = body[main_ids]
            for vs in comp_vert_sets:
                if len(vs) == len(main_ids) and torch.equal(vs, main_ids):
                    continue
                pts_c = body[vs]
                ext_c = float((pts_c.max(dim=0).values - pts_c.min(dim=0).values).max().item())
                if ext_c > 1.2:
                    continue  # Exclude large static environment colliders (e.g. floor)
                # Sample up to 8 evenly-spaced vertices of the sub-component and bridge close ones (<5 cm).
                step = max(len(vs) // 8, 1)
                sample = vs[::step][:8]
                dmat = torch.cdist(body[sample], main_pts)
                min_d, min_j = dmat.min(dim=1)
                if float(min_d.min().item()) < 0.05:
                    for k_s in range(len(sample)):
                        d_ks = float(min_d[k_s].item())
                        if 0.002 <= d_ks < 0.08:
                            u = int(sample[k_s].item())
                            v = int(main_ids[min_j[k_s]].item())
                            bridge_edges.append((u, v) if u < v else (v, u))
        if bridge_edges:
            be_extra = torch.tensor(bridge_edges, dtype=body_edges.dtype, device=body_edges.device)
            relax_edges = torch.cat((body_edges, be_extra), dim=0)
        else:
            relax_edges = body_edges

        body_diam = 0
        if len(relax_edges) > 0:
            re_np = relax_edges.detach().cpu().numpy()
            rows = np.concatenate((re_np[:, 0], re_np[:, 1]))
            cols = np.concatenate((re_np[:, 1], re_np[:, 0]))
            g = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(body), len(body)))
            start_v = int(self.comoving_anchor_indices[0].item()) if len(self.comoving_anchor_indices) else int(re_np[0, 0])
            d1 = shortest_path(g, directed=False, indices=start_v, unweighted=True)
            fin1 = np.isfinite(d1)
            if fin1.any():
                far1 = int(np.argmax(np.where(fin1, d1, -1.0)))
                d2 = shortest_path(g, directed=False, indices=far1, unweighted=True)
                fin2 = np.isfinite(d2)
                if fin2.any():
                    body_diam = int(np.max(d2[fin2]))
        self.body_graph_diameter = body_diam
        self._effective_relax_passes = max(int(config.body_relax_passes), int(1.5 * body_diam) + 12)
        self._body_edges_i32 = body_edges.to(torch.int32).contiguous()
        self._relax_edges_i32 = relax_edges.to(torch.int32).contiguous()
        self._relax_edges_wp = from_torch(self._relax_edges_i32)
        self.last_refreshed = False
        self._safe_frac = torch.ones(len(body), dtype=torch.float32, device=body.device)
        self._ball_budget = torch.ones(len(body), dtype=torch.float32, device=body.device)
        self._body_lag = torch.zeros(len(body), dtype=torch.float32, device=body.device)
        faces = torch.cat((cloth.faces, body_faces + self.nv))
        edges = torch.cat((cloth.edges, body_edges + self.nv))
        rest = torch.cat((cloth.rest, body))
        self.model = _JointMesh(
            rest=rest,
            faces=faces,
            edges=edges,
            config=cloth.config,
            faces_i32=faces.int().contiguous(),
            edges_i32=edges.int().contiguous(),
        )
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)

        det_model = self._build_detector_mesh(cloth, body, body_faces, body_edges, solver_config.filter_rings)
        self.detector = Detector(det_model, self.solver_config)
        self.dat_mode = config.dat_mode if config.dat_mode is not None else solver_config.dat_mode
        self.dat = DAT(
            self.model,
            query_radius=solver_config.query_radius,
            gamma=solver_config.dat_gamma,
            mode=self.dat_mode,
        )
        self.faces_wp = from_torch(self.model.faces_i32)
        self.edges_wp = from_torch(self.model.edges_i32)
        self.pressure_launcher = KernelLauncher()
        self._current_buf = torch.empty_like(rest)
        self._proposal_buf = torch.empty_like(rest)
        self.snapshot = None
        self.cloth_snapshot = None
        self.updates = 0
        self.detections = 0

    def _build_detector_mesh(self, cloth, body, body_faces, body_edges, filter_rings):
        # Keep oversized collider primitives (e.g. ground planes) out of the fine spatial hash grid.
        cloth_ext = float(_primitive_extents(cloth.rest, cloth.faces).max()) if self.nf else 0.0
        large_thresh = max(4.0 * cloth_ext, 0.08)
        bf_large = None
        be_large = None
        if not self.config.self_contact:
            if len(body_faces):
                bf_large = _primitive_extents(body, body_faces) > large_thresh
            if len(body_edges):
                be_large = _primitive_extents(body, body_edges) > large_thresh
        self.has_large = bf_large is not None and bool(bf_large.any() or be_large.any())

        if self.has_large:
            small_bf_ids = (~bf_large).nonzero().flatten()
            large_bf_ids = bf_large.nonzero().flatten()
            small_be_ids = (~be_large).nonzero().flatten()
            large_be_ids = be_large.nonzero().flatten()
            small_faces = torch.cat((cloth.faces, body_faces[small_bf_ids] + self.nv))
            small_edges = torch.cat((cloth.edges, body_edges[small_be_ids] + self.nv))
            self.small_face_map = torch.cat((
                torch.arange(self.nf, dtype=torch.int32, device=body.device),
                (small_bf_ids + self.nf).to(torch.int32),
            ))
            self.small_edge_map = torch.cat((
                torch.arange(self.ne, dtype=torch.int32, device=body.device),
                (small_be_ids + self.ne).to(torch.int32),
            ))
            self.large_faces = (body_faces[large_bf_ids] + self.nv).int().contiguous()
            self.large_edges = (body_edges[large_be_ids] + self.nv).int().contiguous()
            self.large_face_map = (large_bf_ids + self.nf).to(torch.int32)
            self.large_edge_map = (large_be_ids + self.ne).to(torch.int32)
            self.cloth_edges_i32 = cloth.edges.int().contiguous()
            vt = _remap_keys(cloth.vertex_triangle_filter, self.nf, len(small_faces)).sort().values
            ee = _remap_keys(cloth.edge_edge_filter, self.ne, len(small_edges)).sort().values
            return _JointMesh(
                rest=self.model.rest,
                faces=small_faces,
                edges=small_edges,
                config=cloth.config,
                vertex_triangle_filter=vt,
                edge_edge_filter=ee,
            )

        body_vt, body_ee = contact_filter_keys(body_faces, body_edges, len(body), filter_rings)
        vt = torch.cat((
            _remap_keys(cloth.vertex_triangle_filter, self.nf, len(self.model.faces)),
            _remap_keys(body_vt, len(body_faces), len(self.model.faces), row_offset=self.nv, col_offset=self.nf),
        )).sort().values
        ee = torch.cat((
            _remap_keys(cloth.edge_edge_filter, self.ne, len(self.model.edges)),
            _remap_keys(body_ee, len(body_edges), len(self.model.edges), row_offset=self.ne, col_offset=self.ne),
        )).sort().values
        return replace(self.model, vertex_triangle_filter=vt, edge_edge_filter=ee)

    def pack(self, cloth: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return torch.cat((cloth, body), out=self._current_buf)

    @torch.no_grad()
    def detect(self, positions):
        reference = positions.clone()
        pairs = self.detector.detect(reference, self.dat.query_radius, capture=positions.is_cuda)
        keep_vt = self.surface_vertices[pairs.vertex_ids]
        if self.config.self_contact:
            keep_ee = torch.ones_like(pairs.edge_a, dtype=torch.bool)
        else:
            keep_vt &= (pairs.vertex_ids < self.nv) | (pairs.face_ids < self.nf)
            keep_ee = (pairs.edge_a < self.ne) | (pairs.edge_b < self.ne)
        pairs = pairs.select(keep_vt, keep_ee)

        vt_v = pairs.vertex_ids
        vt_f = pairs.face_ids
        ee_a = pairs.edge_a
        ee_b = pairs.edge_b
        if self.has_large:
            vt_f = self.small_face_map[vt_f]
            ee_a = self.small_edge_map[ee_a]
            ee_b = self.small_edge_map[ee_b]
            lv, lf, lea, leb = query_bipartite(
                reference, self.nv, self.cloth_edges_i32, self.large_faces, self.large_edges,
                self.dat.query_radius, self.solver_config.edge_eps)
            if lv.numel():
                vt_v = torch.cat((vt_v, lv))
                vt_f = torch.cat((vt_f, self.large_face_map[lf]))
            if lea.numel():
                ee_a = torch.cat((ee_a, lea))
                ee_b = torch.cat((ee_b, self.large_edge_map[leb]))

        pairs = ContactPairs(vt_v, vt_f, ee_a, ee_b)
        self.snapshot = ContactSnapshot(reference, pairs)

        cloth_vt = (pairs.vertex_ids < self.nv) & (pairs.face_ids < self.nf)
        cloth_ee = (pairs.edge_a < self.ne) & (pairs.edge_b < self.ne)
        self.cloth_snapshot = ContactSnapshot(reference[:self.nv], pairs.select(cloth_vt, cloth_ee))

        # Cloth vertices already get nearest-body forces; keep body-vertex/cloth-face and cross EE pairs.
        cross_vt = (pairs.vertex_ids >= self.nv) & (pairs.face_ids < self.nf)
        cross_ee = (pairs.edge_a < self.ne) & (pairs.edge_b >= self.ne)
        self.cross_pairs = pairs.select(cross_vt, cross_ee)

        # All pairs involving at least one body primitive (for non-tearing body-only DAT pass).
        body_vt = (pairs.vertex_ids >= self.nv) | (pairs.face_ids >= self.nf)
        body_ee = (pairs.edge_a >= self.ne) | (pairs.edge_b >= self.ne)
        self.body_cross_pairs = pairs.select(body_vt, body_ee)

        self.updates = 0
        self.detections += 1

    @torch.no_grad()
    def project(self, cloth, body, cloth_proposal, body_proposal, *, current=None):
        if current is None:
            current = torch.cat((cloth, body), out=self._current_buf)
        if self.snapshot is None or (self.config.refresh_interval is not None
                                      and self.updates >= self.config.refresh_interval):
            self.detect(current)

        if self.config.non_tearing:
            # Stage 1: Cloth-first projection (with optional normal/tangential decoupled sliding)
            # while keeping the body stationary so fast body proposals never falsely clip cloth motion.
            cloth_prop_full = torch.cat((cloth_proposal, body), out=self._proposal_buf)
            res1 = self.dat.project(
                self.snapshot,
                cloth_prop_full,
                current,
                decoupled_sliding=self.config.decoupled_sliding,
                tangent_keep=self.config.tangent_keep,
                mode=self.dat_mode,
            )
            cur_after_cloth = res1.positions
            self.updates += 1
            ref1 = bool(int(res1.needs_refresh[0].item()))
            if ref1:
                self.detect(cur_after_cloth)

            # Stage 2: Non-tearing component-uniform body advancement against the already-cleared cloth.
            if body_proposal is body:
                self.last_body_moved = False
                self.last_refreshed = ref1
                return cur_after_cloth[:self.nv], cur_after_cloth[self.nv:]

            if self.config.body_strain_limit <= 0.0:
                res2 = self.dat.project_body_uniform(
                    self.snapshot,
                    self.body_cross_pairs,
                    body_proposal,
                    cur_after_cloth,
                    self.nv,
                    self._body_comp_id_wp,
                    self._comp_alpha,
                    self._comp_ball_alpha,
                )
            else:
                res2 = self.dat.project_body_coherent(
                    self.snapshot,
                    self.body_cross_pairs,
                    body_proposal,
                    cur_after_cloth,
                    self.nv,
                    self._body_comp_id_wp,
                    self._relax_edges_wp,
                    len(self._relax_edges_i32),
                    self._comp_alpha,
                    self._comp_ball_alpha,
                    self._safe_frac,
                    self._ball_budget,
                    self._body_lag,
                    strain_limit=self.config.body_strain_limit,
                    relax_passes=self._effective_relax_passes,
                )
            positions = res2.positions
            refresh, moved = res2.needs_refresh.tolist()
            if refresh:
                self.detect(positions)
            self.last_body_moved = bool(moved)
            self.last_refreshed = bool(ref1 or refresh)
            return positions[:self.nv], positions[self.nv:]

        proposal = torch.cat((cloth_proposal, body_proposal), out=self._proposal_buf)
        track_from = -1 if self.has_unused_vertices else self.nv
        result = self.dat.project(
            self.snapshot,
            proposal,
            current,
            track_moved_from=track_from,
            decoupled_sliding=self.config.decoupled_sliding,
            tangent_keep=self.config.tangent_keep,
            mode=self.dat_mode,
        )
        positions = result.positions
        self.updates += 1
        if self.has_unused_vertices:
            positions[self.nv:] = torch.where(self.body_surface[:, None], positions[self.nv:], body_proposal)
            body_moved = (positions[self.nv:] != body).any().to(torch.int32)
            refresh, moved = torch.stack((result.needs_refresh[0], body_moved)).tolist()
        else:
            refresh, moved = result.needs_refresh.tolist()
        if refresh:
            self.detect(positions)
        self.last_body_moved = bool(moved)
        self.last_refreshed = bool(refresh)
        return positions[:self.nv], positions[self.nv:]
