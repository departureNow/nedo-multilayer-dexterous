"""Unified NeDO Multi-Physics Solver: Rigid Bodies + Soft Volumetric Bodies + Cloth
ALL solved simultaneously inside ONE NeDO LearnedOptimizer graph + ONE DAT contact truncator.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

from paths import NEDO_ROOT as NEDO_GITHUB_DIR
if str(NEDO_GITHUB_DIR) not in sys.path:
    sys.path.insert(0, str(NEDO_GITHUB_DIR))

from nedo_contact_vcycle import VCycleContactEnhancer
from nedo.collision import BodyContactQuery, DAT, Detector
from nedo.collision.topology import contact_filter_keys, mesh_topology
from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial, inference_weights, load_checkpoint
from nedo.energy.kernels import (
    build_primitive_spheres,
    cloth_ee_gradient,
    cloth_vt_gradient,
    elasticity_gradient,
    vertex_gradient,
)
from nedo.energy.tet import _tet_gradient
from nedo.nn.fused import FusedOptimizer
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.state import ContactPairs, ContactSnapshot, History, State
from nedo.warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _rigid_reset(com: wp.array[wp.vec3], cov: wp.array[wp.mat33]):
    b = wp.tid()
    com[b] = wp.vec3(0.0)
    cov[b] = wp.mat33(0.0)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _rigid_accum_com(
    x: wp.array[wp.vec3],
    v_ids: wp.array[wp.int32],
    b_ids: wp.array[wp.int32],
    v_mass: wp.array[float],
    com: wp.array[wp.vec3],
):
    k = wp.tid()
    b = b_ids[k]
    wp.atomic_add(com, b, x[v_ids[k]] * v_mass[k])


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _rigid_div_com(com: wp.array[wp.vec3], total_mass: wp.array[float]):
    b = wp.tid()
    com[b] = com[b] / total_mass[b]


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _rigid_accum_cov(
    x: wp.array[wp.vec3],
    v_ids: wp.array[wp.int32],
    b_ids: wp.array[wp.int32],
    v_mass: wp.array[float],
    rest_local: wp.array[wp.vec3],
    com: wp.array[wp.vec3],
    cov: wp.array[wp.mat33],
):
    k = wp.tid()
    b = b_ids[k]
    d = (x[v_ids[k]] - com[b]) * v_mass[k]
    r = rest_local[k]
    m = wp.outer(d, r)
    wp.atomic_add(cov, b, m)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _rigid_polar_svd(cov: wp.array[wp.mat33], rot: wp.array[wp.mat33]):
    b = wp.tid()
    u = wp.mat33(0.0)
    s = wp.vec3(0.0)
    v = wp.mat33(0.0)
    wp.svd3(cov[b], u, s, v)
    r = u * wp.transpose(v)
    if wp.determinant(r) < 0.0:
        u = wp.matrix_from_cols(
            wp.vec3(u[0, 0], u[1, 0], u[2, 0]),
            wp.vec3(u[0, 1], u[1, 1], u[2, 1]),
            wp.vec3(-u[0, 2], -u[1, 2], -u[2, 2]),
        )
        r = u * wp.transpose(v)
    rot[b] = r


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _rigid_apply_grad(
    x: wp.array[wp.vec3],
    v_ids: wp.array[wp.int32],
    b_ids: wp.array[wp.int32],
    v_mass: wp.array[float],
    rest_local: wp.array[wp.vec3],
    com: wp.array[wp.vec3],
    rot: wp.array[wp.mat33],
    stiffness: wp.array[float],
    act_stiffness: wp.array[float],
    grav_comp: wp.array[float],
    targets: wp.array[wp.vec3],
    has_target: wp.array[wp.int32],
    gradient: wp.array[wp.vec3],
):
    k = wp.tid()
    vi = v_ids[k]
    b = b_ids[k]
    m = v_mass[k]
    xi = x[vi]
    x_rig = rot[b] * rest_local[k] + com[b]
    g = (stiffness[b] * m) * (xi - x_rig)
    if grav_comp[b] != 0.0:
        g = wp.vec3(g[0], g[1] - grav_comp[b] * m, g[2])
    if has_target[b] != 0 and act_stiffness[b] > 0.0:
        g = g + (act_stiffness[b] * m) * (xi - targets[k])
    gradient[vi] = gradient[vi] + g


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _air_volume_reset(vol_out: wp.array[float]):
    vol_out[0] = 0.0


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _air_volume_accum(
    x: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    vol_out: wp.array[float],
):
    f = wp.tid()
    a = x[faces[f, 0]]
    b = x[faces[f, 1]]
    c = x[faces[f, 2]]
    v6 = wp.dot(a, wp.cross(b, c))
    wp.atomic_add(vol_out, 0, v6 / 6.0)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _air_pressure_grad(
    x: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    vol_cur: wp.array[float],
    solid_vol: float,
    rest_air_vol: float,
    air_k: float,
    gradient: wp.array[wp.vec3],
):
    f = wp.tid()
    v_air = wp.max(vol_cur[0] - solid_vol, 0.15 * rest_air_vol)
    # dE/dV = air_k * (v_air - rest_air_vol) / rest_air_vol (negative when compressed -> pushes outward!)
    dE_dV = air_k * (v_air - rest_air_vol) / rest_air_vol
    scale = dE_dV / 6.0
    ia, ib, ic = faces[f, 0], faces[f, 1], faces[f, 2]
    a, b, c = x[ia], x[ib], x[ic]
    wp.atomic_add(gradient, ia, scale * wp.cross(b, c))
    wp.atomic_add(gradient, ib, scale * wp.cross(c, a))
    wp.atomic_add(gradient, ic, scale * wp.cross(a, b))


@dataclass
class RigidSpec:
    name: str
    vertex_slice: slice
    rest_local: torch.Tensor       # (V_r, 3) centered at COM
    rest_com: torch.Tensor         # (3,)
    masses: torch.Tensor           # (V_r,)
    total_mass: float
    stiffness: float = 80000.0     # s^-2 (scales with vertex mass)
    actuator_stiffness: float = 0.0
    gravity_scale: float = 1.0
    color: str = "#475569"


@dataclass
class UnifiedModel:
    rest: torch.Tensor
    faces: torch.Tensor                 # ALL surface triangles (rigid + soft boundary + cloth)
    edges: torch.Tensor                 # ALL surface edges
    graph_edges: torch.Tensor           # Edges for NeDO GNN message passing
    vertex_mass: torch.Tensor
    pinned: torch.Tensor
    vertex_triangle_filter: torch.Tensor
    edge_edge_filter: torch.Tensor
    # Cloth subset
    cloth_faces: torch.Tensor
    cloth_dm_inverse: torch.Tensor
    cloth_face_area: torch.Tensor
    cloth_bending_indices: torch.Tensor
    cloth_bending_weight: torch.Tensor
    cloth_material: Material
    # Soft volumetric tet subset
    tets: torch.Tensor
    tet_dm_inverse: torch.Tensor
    tet_volume: torch.Tensor
    tet_material: TetMaterial
    # Rigid body specs (solved as vertices inside the same NeDO GNN!)
    rigid_specs: list[RigidSpec]
    # Config & rendering metadata
    config: PhysicsConfig
    face_component_id: np.ndarray
    component_colors: list[str]
    component_names: list[str]


def _unique_edges(cells: torch.Tensor) -> torch.Tensor:
    n = cells.shape[1]
    pairs = torch.cat([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)])
    return pairs.sort(dim=1).values.unique(dim=0)


def _polar_rigid_targets(x: torch.Tensor, rest_local: torch.Tensor, masses: torch.Tensor, total_mass: float):
    """Branch-free GPU SE(3) polar projection (zero host-device sync)."""
    com = (x * masses[:, None]).sum(dim=0) / total_mass
    centered = x - com[None, :]
    cov = (centered * masses[:, None]).T @ rest_local
    u, _s, vh = torch.linalg.svd(cov)
    det = torch.linalg.det(u @ vh)
    fix = torch.ones(3, dtype=x.dtype, device=x.device)
    fix[2] = torch.where(det < 0.0, -1.0, 1.0)
    rot = (u * fix[None, :]) @ vh
    target = rest_local @ rot.T + com[None, :]
    return target, rot, com


class UnifiedModelBuilder:
    """Assemble Cloth + Soft Tet Bodies + Rigid Bodies into ONE unified NeDO mesh & graph."""

    def __init__(self, device: torch.device):
        self.device = device
        self._rest_parts: list[torch.Tensor] = []
        self._mass_parts: list[torch.Tensor] = []
        self._surface_faces_parts: list[torch.Tensor] = []
        self._graph_edge_parts: list[torch.Tensor] = []
        self._face_comp_parts: list[np.ndarray] = []
        self._comp_colors: list[str] = []
        self._comp_names: list[str] = []

        self._cloth_faces_parts: list[torch.Tensor] = []
        self._cloth_dm_inv_parts: list[torch.Tensor] = []
        self._cloth_area_parts: list[torch.Tensor] = []
        self._cloth_hinge_parts: list[torch.Tensor] = []
        self._cloth_bend_w_parts: list[torch.Tensor] = []

        self._tet_parts: list[torch.Tensor] = []
        self._tet_dm_inv_parts: list[torch.Tensor] = []
        self._tet_vol_parts: list[torch.Tensor] = []

        self._rigid_specs: list[RigidSpec] = []
        self._vertex_offset = 0

    def add_cloth(self, name: str, rest: torch.Tensor, faces: torch.Tensor, material: Material, color: str = "#2a9d8f"):
        v0 = self._vertex_offset
        nv = len(rest)
        triangles = rest[faces]
        e1 = triangles[:, 1] - triangles[:, 0]
        e2 = triangles[:, 2] - triangles[:, 0]
        cross = torch.cross(e1, e2, dim=-1)
        area = 0.5 * cross.norm(dim=-1)
        b0 = F.normalize(e1, dim=-1)
        b1 = F.normalize(torch.cross(F.normalize(cross, dim=-1), b0, dim=-1), dim=-1)
        dm = torch.stack((b0, b1), dim=-2) @ torch.stack((e1, e2), dim=-1)
        dm_inv = torch.linalg.inv(dm)

        v_area = rest.new_zeros(nv)
        for c in range(3):
            v_area.index_add_(0, faces[:, c], area / 3.0)
        masses = v_area * material.density

        edges, face_pairs, shared_edges = mesh_topology(faces)
        hinge_faces = faces[face_pairs]
        opposite = hinge_faces[
            (hinge_faces != shared_edges[:, None, :1]) & (hinge_faces != shared_edges[:, None, 1:])
        ].reshape(-1, 2)
        hinges = torch.cat((opposite, shared_edges), dim=-1) + v0
        hinge_len = (rest[shared_edges[:, 1]] - rest[shared_edges[:, 0]]).norm(dim=-1)
        bend_w = material.edge_ke * hinge_len

        comp_id = len(self._comp_names)
        self._comp_names.append(name)
        self._comp_colors.append(color)
        self._rest_parts.append(rest.detach().clone())
        self._mass_parts.append(masses)
        self._surface_faces_parts.append(faces + v0)
        self._graph_edge_parts.append(edges + v0)
        self._face_comp_parts.append(np.full(len(faces), comp_id, dtype=np.int64))

        self._cloth_faces_parts.append(faces + v0)
        self._cloth_dm_inv_parts.append(dm_inv)
        self._cloth_area_parts.append(area)
        self._cloth_hinge_parts.append(hinges)
        self._cloth_bend_w_parts.append(bend_w)

        self._vertex_offset += nv
        return slice(v0, v0 + nv)

    def add_soft_tet(self, name: str, rest: torch.Tensor, tets: torch.Tensor, material: TetMaterial, color: str = "#e07a5f"):
        v0 = self._vertex_offset
        nv = len(rest)
        corners = rest[tets]
        dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
        vol = torch.linalg.det(dm.double()).to(rest.dtype) / 6.0
        if (vol <= 0).any():
            raise ValueError(f"Soft body {name} has non-positive tet volume")
        dm_inv = torch.linalg.inv(dm.double()).to(rest.dtype).contiguous()

        v_vol = rest.new_zeros(nv)
        for c in range(4):
            v_vol.index_add_(0, tets[:, c], vol / 4.0)
        masses = v_vol * material.density

        # Outward boundary faces
        all_f = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        _, inv, counts = all_f.sort(dim=1).values.unique(dim=0, return_inverse=True, return_counts=True)
        boundary_faces = all_f[counts[inv] == 1]
        g_edges = _unique_edges(tets)

        comp_id = len(self._comp_names)
        self._comp_names.append(name)
        self._comp_colors.append(color)
        self._rest_parts.append(rest.detach().clone())
        self._mass_parts.append(masses)
        self._surface_faces_parts.append(boundary_faces + v0)
        self._graph_edge_parts.append(g_edges + v0)
        self._face_comp_parts.append(np.full(len(boundary_faces), comp_id, dtype=np.int64))

        self._tet_parts.append(tets + v0)
        self._tet_dm_inv_parts.append(dm_inv)
        self._tet_vol_parts.append(vol)

        self._vertex_offset += nv
        return slice(v0, v0 + nv)

    def add_rigid(
        self,
        name: str,
        rest: torch.Tensor,
        faces: torch.Tensor,
        *,
        total_mass: float,
        stiffness: float = 90000.0,
        actuator_stiffness: float = 0.0,
        gravity_scale: float = 1.0,
        color: str = "#475569",
    ):
        v0 = self._vertex_offset
        nv = len(rest)
        # Distribute mass proportional to vertex area
        tri = rest[faces]
        area = 0.5 * torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
        v_area = rest.new_zeros(nv)
        for c in range(3):
            v_area.index_add_(0, faces[:, c], area / 3.0)
        masses = v_area * (total_mass / v_area.sum().clamp_min(1e-12))
        rest_com = (rest * masses[:, None]).sum(dim=0) / total_mass
        rest_local = (rest - rest_com[None, :]).detach().clone()

        edges, _, _ = mesh_topology(faces)
        # Add cross-bracing edges so GNN propagates rigid motion globally in 1 hop
        hub = torch.zeros(nv - 1, dtype=torch.long, device=self.device)
        spokes = torch.arange(1, nv, dtype=torch.long, device=self.device)
        brace = torch.stack((hub, spokes), dim=1)
        g_edges = torch.cat((edges, brace), dim=0).sort(dim=1).values.unique(dim=0)

        comp_id = len(self._comp_names)
        self._comp_names.append(name)
        self._comp_colors.append(color)
        self._rest_parts.append(rest.detach().clone())
        self._mass_parts.append(masses)
        self._surface_faces_parts.append(faces + v0)
        self._graph_edge_parts.append(g_edges + v0)
        self._face_comp_parts.append(np.full(len(faces), comp_id, dtype=np.int64))

        vslice = slice(v0, v0 + nv)
        self._rigid_specs.append(
            RigidSpec(
                name=name,
                vertex_slice=vslice,
                rest_local=rest_local,
                rest_com=rest_com,
                masses=masses,
                total_mass=total_mass,
                stiffness=stiffness,
                actuator_stiffness=actuator_stiffness,
                gravity_scale=gravity_scale,
                color=color,
            )
        )
        self._vertex_offset += nv
        return vslice

    def build(
        self,
        cloth_material: Material,
        tet_material: TetMaterial,
        physics_config: PhysicsConfig,
        *,
        filter_rings: int = 2,
    ) -> UnifiedModel:
        rest = torch.cat(self._rest_parts, dim=0).contiguous()
        vertex_mass = torch.cat(self._mass_parts, dim=0).contiguous()
        faces = torch.cat(self._surface_faces_parts, dim=0).contiguous()
        edges = _unique_edges(faces)
        graph_edges = torch.cat(self._graph_edge_parts, dim=0).sort(dim=1).values.unique(dim=0).contiguous()
        vt_filter, ee_filter = contact_filter_keys(faces, edges, len(rest), filter_rings)
        face_comp = np.concatenate(self._face_comp_parts)

        def _cat_or_empty(parts, shape, dtype):
            return torch.cat(parts, dim=0).contiguous() if parts else torch.empty(shape, dtype=dtype, device=self.device)

        return UnifiedModel(
            rest=rest,
            faces=faces,
            edges=edges,
            graph_edges=graph_edges,
            vertex_mass=vertex_mass,
            pinned=torch.zeros(len(rest), dtype=torch.bool, device=self.device),
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            cloth_faces=_cat_or_empty(self._cloth_faces_parts, (0, 3), torch.long),
            cloth_dm_inverse=_cat_or_empty(self._cloth_dm_inv_parts, (0, 2, 2), torch.float32),
            cloth_face_area=_cat_or_empty(self._cloth_area_parts, (0,), torch.float32),
            cloth_bending_indices=_cat_or_empty(self._cloth_hinge_parts, (0, 4), torch.long),
            cloth_bending_weight=_cat_or_empty(self._cloth_bend_w_parts, (0,), torch.float32),
            cloth_material=cloth_material,
            tets=_cat_or_empty(self._tet_parts, (0, 4), torch.long),
            tet_dm_inverse=_cat_or_empty(self._tet_dm_inv_parts, (0, 3, 3), torch.float32),
            tet_volume=_cat_or_empty(self._tet_vol_parts, (0,), torch.float32),
            tet_material=tet_material,
            rigid_specs=self._rigid_specs,
            config=physics_config,
            face_component_id=face_comp,
            component_colors=self._comp_colors,
            component_names=self._comp_names,
        )


class UnifiedNeDOSolver:
    """Single NeDO LearnedOptimizer + Single DAT solving Rigid + Soft + Cloth simultaneously."""

    def __init__(
        self,
        model: UnifiedModel,
        ground_vertices: torch.Tensor,
        ground_faces: torch.Tensor,
        *,
        solver_config: SolverConfig,
        checkpoint_path: Path = NEDO_GITHUB_DIR / "checkpoints" / "2026-12-05.pt",
    ):
        wp.init()
        self.model = model
        self.config = solver_config
        self.device = model.rest.device
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(self.device)).sm_count
        self.contact_launch_size = sm_count * 16 * 256

        # Load pretrained NeDO GNN
        weights = inference_weights(load_checkpoint(checkpoint_path))
        self.network = LearnedOptimizer(**weights["config"]["network"]).to(self.device).eval()
        self.network.load_state_dict(weights["network"])

        # Unified GNN graph over ALL vertices (rigid + soft + cloth)
        loops = torch.arange(len(model.rest), device=self.device).expand(2, -1)
        g_edges = torch.cat((model.graph_edges.T, model.graph_edges.T.flip(0), loops), dim=1)
        self.graph = MeshGraph.build(g_edges, len(model.rest))
        self.fused_net = FusedOptimizer(self.network, self.graph, len(model.rest)) if FusedOptimizer.supports(self.network) else self.network

        # Unified all-pairs collision detector + DAT over ALL surface triangles
        self.detector = Detector(model, solver_config)
        self.dat = DAT(model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma) if solver_config.dat else None
        self.ground_vertices = ground_vertices.contiguous()
        self.ground_faces = ground_faces.contiguous()
        self.body_query = BodyContactQuery(ground_faces)
        self._body_planes = self.body_query.allocate_planes(len(model.rest), self.device)
        n_comp = len(self.body_query.components)
        pf_shape = (len(model.rest),) if n_comp == 1 else (len(model.rest), n_comp)
        self._body_prev_faces = torch.full(pf_shape, -1, dtype=torch.int32, device=self.device)
        self._body_cull_radius = max(0.025, 6.0 * model.config.body_contact_radius)

        # Warp static views
        self._mass_wp = from_torch(model.vertex_mass)
        self._faces_i32 = model.faces.int().contiguous()
        self._edges_i32 = model.edges.int().contiguous()
        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)

        self._cloth_faces_i32 = model.cloth_faces.int().contiguous()
        self._cloth_hinges_i32 = model.cloth_bending_indices.int().contiguous()
        self._cloth_faces_wp = from_torch(self._cloth_faces_i32)
        self._cloth_dm_wp = from_torch(model.cloth_dm_inverse)
        self._cloth_area_wp = from_torch(model.cloth_face_area)
        self._cloth_hinges_wp = from_torch(self._cloth_hinges_i32)
        self._cloth_bend_wp = from_torch(model.cloth_bending_weight)

        self._tets_i32 = model.tets.int().contiguous()
        self._tets_wp = from_torch(self._tets_i32)
        self._tet_dm_wp = from_torch(model.tet_dm_inverse, dtype=wp.mat33)
        self._tet_vol_wp = from_torch(model.tet_volume)
        self._tet_mu, self._tet_lam = model.tet_material.lame

        # AVBD-NeDO Enhancer: Unilateral Separation Gate + Local Diagonal Hessian Preconditioner
        # + Implicit Coulomb Cone + Scheme 2 V-Cycle Super-Node + Warp Per-Tet Anti-Inversion
        num_c_slots = int(self._body_planes.collision_points.shape[1])
        self.vcycle_enhancer = VCycleContactEnhancer(
            len(model.rest),
            model.tets,
            model.tet_dm_inverse,
            num_c_slots,
            model.vertex_mass,
            model.config.dt,
            model.config.body_contact_stiffness,
            model.config.body_contact_radius,
            model.cloth_material.friction,
            self.device,
        )

        self._face_spheres = model.rest.new_empty((len(model.faces), 4))
        self._edge_spheres = model.rest.new_empty((len(model.edges), 4))
        self._face_spheres_wp = from_torch(self._face_spheres, dtype=wp.vec4)
        self._edge_spheres_wp = from_torch(self._edge_spheres, dtype=wp.vec4)
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_spheres = from_torch(model.rest.new_empty((0, 4)), dtype=wp.vec4)

        # Packed GPU arrays for Warp rigid-body polar SVD & gradient (zero cuSOLVER/host overhead!)
        self._num_rigids = len(model.rigid_specs)
        if self._num_rigids > 0:
            v_ids_list, b_ids_list, v_mass_list, rest_loc_list = [], [], [], []
            tot_m, stiff, act_stiff, g_comp = [], [], [], []
            self._rigid_name_to_slice: dict[str, tuple[int, int, int]] = {}
            offset_r = 0
            for b_idx, spec in enumerate(model.rigid_specs):
                nv_r = len(spec.masses)
                v_ids_list.append(torch.arange(spec.vertex_slice.start, spec.vertex_slice.stop, dtype=torch.int32, device=self.device))
                b_ids_list.append(torch.full((nv_r,), b_idx, dtype=torch.int32, device=self.device))
                v_mass_list.append(spec.masses.contiguous())
                rest_loc_list.append(spec.rest_local.contiguous())
                tot_m.append(spec.total_mass)
                stiff.append(spec.stiffness)
                act_stiff.append(spec.actuator_stiffness)
                g_comp.append((1.0 - spec.gravity_scale) * model.config.gravity)
                self._rigid_name_to_slice[spec.name] = (b_idx, offset_r, offset_r + nv_r)
                offset_r += nv_r
            self._r_vids = torch.cat(v_ids_list).contiguous()
            self._r_bids = torch.cat(b_ids_list).contiguous()
            self._r_mass = torch.cat(v_mass_list).contiguous()
            self._r_rest = torch.cat(rest_loc_list).contiguous()
            self._r_tot_mass = torch.tensor(tot_m, dtype=torch.float32, device=self.device)
            self._r_stiff = torch.tensor(stiff, dtype=torch.float32, device=self.device)
            self._r_act_stiff = torch.tensor(act_stiff, dtype=torch.float32, device=self.device)
            self._r_gcomp = torch.tensor(g_comp, dtype=torch.float32, device=self.device)
            self._r_com = torch.zeros((self._num_rigids, 3), dtype=torch.float32, device=self.device)
            self._r_cov = torch.zeros((self._num_rigids, 3, 3), dtype=torch.float32, device=self.device)
            self._r_rot = torch.zeros((self._num_rigids, 3, 3), dtype=torch.float32, device=self.device)
            self._r_targets = torch.zeros((offset_r, 3), dtype=torch.float32, device=self.device)
            self._r_has_target = torch.zeros((self._num_rigids,), dtype=torch.int32, device=self.device)

            self._r_vids_wp = from_torch(self._r_vids)
            self._r_bids_wp = from_torch(self._r_bids)
            self._r_mass_wp = from_torch(self._r_mass)
            self._r_rest_wp = from_torch(self._r_rest, dtype=wp.vec3)
            self._r_tot_mass_wp = from_torch(self._r_tot_mass)
            self._r_stiff_wp = from_torch(self._r_stiff)
            self._r_act_stiff_wp = from_torch(self._r_act_stiff)
            self._r_gcomp_wp = from_torch(self._r_gcomp)
            self._r_com_wp = from_torch(self._r_com, dtype=wp.vec3)
            self._r_cov_wp = from_torch(self._r_cov, dtype=wp.mat33)
            self._r_rot_wp = from_torch(self._r_rot, dtype=wp.mat33)
            self._r_targets_wp = from_torch(self._r_targets, dtype=wp.vec3)
            self._r_has_target_wp = from_torch(self._r_has_target)
            self._r_nv = offset_r
        else:
            self._r_nv = 0

        self._grad_buf = torch.empty_like(model.rest)
        self._iter_graph = None
        self._graph_pair_key = None
        # Optional sealed-bag internal air pressure parameters (set via enable_sealed_air_bag)
        self._air_faces_wp = None
        self._air_num_faces = 0
        self._air_vol_buf = torch.zeros(1, dtype=torch.float32, device=self.device)
        self._air_vol_wp = from_torch(self._air_vol_buf)
        self._air_solid_vol = 0.0
        self._air_rest_vol = 1.0
        self._air_stiffness = 0.0
        self.state = State(model.rest.clone(), torch.zeros_like(model.rest))

    def enable_sealed_air_bag(
        self,
        bag_faces: torch.Tensor,
        *,
        solid_volume: float,
        fill_ratio: float = 1.08,
        air_stiffness: float = 180.0,
    ):
        """Attach ideal-gas internal air pressure to a closed outward-wound cloth bag."""
        self._air_faces_i32 = bag_faces.to(device=self.device, dtype=torch.int32).contiguous()
        self._air_faces_wp = from_torch(self._air_faces_i32)
        self._air_num_faces = len(self._air_faces_i32)
        # Compute initial enclosed bag volume
        tri = self.model.rest[bag_faces]
        v_init = float((tri[:, 0] * torch.cross(tri[:, 1], tri[:, 2], dim=-1)).sum().item() / 6.0)
        if v_init <= 0.0:
            raise ValueError(f"Sealed bag faces must have positive outward volume, got {v_init:.6f}")
        self._air_solid_vol = float(solid_volume)
        self._air_rest_vol = float(max(v_init - solid_volume, 1e-5) * fill_ratio)
        self._air_stiffness = float(air_stiffness)
        self._iter_graph = None
        return v_init

    @torch.no_grad()
    def _update_rigid_targets(self, rigid_targets):
        if self._num_rigids == 0:
            return
        self._r_has_target.zero_()
        if rigid_targets:
            for name, tgt in rigid_targets.items():
                if name in self._rigid_name_to_slice:
                    b_idx, lo, hi = self._rigid_name_to_slice[name]
                    self._r_targets[lo:hi].copy_(tgt)
                    self._r_has_target[b_idx] = 1

    @torch.no_grad()
    def _unified_gradient(self, candidate, inertial, current, body_contact, cloth_pairs, out=None, pair_counts=None):
        m = self.model
        cfg = m.config
        cmat = m.cloth_material
        gradient = self._grad_buf if out is None else out
        eps = cfg.friction_eps * cfg.dt
        bulk = cmat.tri_ka + cmat.tri_ke
        slope = (bulk * (1e-10 - 1.0) - cmat.tri_ke) / 2e-10
        counts_arg = self._empty_counts if pair_counts is None else pair_counts

        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            # 1. Unified inertia + gravity + static ground contact (ALL vertices)
            self.launcher.launch(
                vertex_gradient,
                len(candidate),
                inputs=[
                    (candidate, wp.vec3),
                    (inertial, wp.vec3),
                    (current, wp.vec3),
                    self._mass_wp,
                    cfg.dt,
                    cfg.gravity,
                    (body_contact.collision_points, wp.vec3),
                    (body_contact.collision_displacement, wp.vec3),
                    (body_contact.collision_normals, wp.vec3),
                    cfg.body_contact_radius,
                    cfg.body_contact_stiffness,
                    cmat.friction,
                    eps,
                    (gradient, wp.vec3),
                ],
            )
            # 2. Cloth stretching & bending
            ecount = max(len(m.cloth_faces), len(m.cloth_bending_indices))
            if ecount > 0:
                self.launcher.launch(
                    elasticity_gradient,
                    ecount,
                    inputs=[
                        (candidate, wp.vec3),
                        self._cloth_faces_wp,
                        self._cloth_dm_wp,
                        self._cloth_area_wp,
                        self._cloth_hinges_wp,
                        self._cloth_bend_wp,
                        cmat.tri_ke,
                        bulk,
                        slope,
                        (gradient, wp.vec3),
                    ],
                )
            # 3. Soft volumetric tetrahedral elasticity
            if len(m.tets) > 0:
                self.launcher.launch(
                    _tet_gradient,
                    len(m.tets),
                    inputs=[
                        (candidate, wp.vec3),
                        self._tets_wp,
                        self._tet_dm_wp,
                        self._tet_vol_wp,
                        self._tet_mu,
                        self._tet_lam,
                        (gradient, wp.vec3),
                    ],
                )
            # 4. Unified all-pairs VT & EE contact + friction (Rigid<->Rigid, Rigid<->Soft, Rigid<->Cloth, Soft<->Cloth, Self)
            if cloth_pairs is not None and cfg.cloth_contact_stiffness != 0.0:
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                if vt_cap or ee_cap:
                    fs_wp = self._face_spheres_wp if vt_cap else self._empty_spheres
                    es_wp = self._edge_spheres_wp if ee_cap else self._empty_spheres
                    prim_dim = max(len(m.faces) if vt_cap else 0, len(m.edges) if ee_cap else 0)
                    self.launcher.launch(
                        build_primitive_spheres,
                        prim_dim,
                        inputs=[(candidate, wp.vec3), self._faces_wp, self._edges_wp, fs_wp, es_wp],
                    )
                fric = cmat.friction if cmat.cloth_friction is None else cmat.cloth_friction
                if vt_cap:
                    stride = min(vt_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_vt_gradient,
                        stride,
                        inputs=[
                            (candidate, wp.vec3),
                            (current, wp.vec3),
                            self._faces_wp,
                            fs_wp,
                            cloth_pairs.vertex_ids,
                            cloth_pairs.face_ids,
                            cfg.cloth_contact_radius,
                            cfg.cloth_contact_stiffness,
                            fric,
                            eps,
                            counts_arg,
                            stride,
                            (gradient, wp.vec3),
                        ],
                    )
                if ee_cap:
                    stride = min(ee_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_ee_gradient,
                        stride,
                        inputs=[
                            (candidate, wp.vec3),
                            (current, wp.vec3),
                            self._edges_wp,
                            es_wp,
                            cloth_pairs.edge_a,
                            cloth_pairs.edge_b,
                            cfg.cloth_contact_radius,
                            cfg.cloth_contact_stiffness,
                            fric,
                            eps,
                            self.config.edge_eps,
                            counts_arg,
                            stride,
                            (gradient, wp.vec3),
                        ],
                    )
            # 5. Warp GPU rigid-body SE(3) polar-SVD + actuator gradient (zero cuSOLVER/host sync!)
            if self._num_rigids > 0:
                self.launcher.launch(_rigid_reset, self._num_rigids, inputs=[self._r_com_wp, self._r_cov_wp])
                self.launcher.launch(
                    _rigid_accum_com,
                    self._r_nv,
                    inputs=[(candidate, wp.vec3), self._r_vids_wp, self._r_bids_wp, self._r_mass_wp, self._r_com_wp],
                )
                self.launcher.launch(_rigid_div_com, self._num_rigids, inputs=[self._r_com_wp, self._r_tot_mass_wp])
                self.launcher.launch(
                    _rigid_accum_cov,
                    self._r_nv,
                    inputs=[
                        (candidate, wp.vec3), self._r_vids_wp, self._r_bids_wp, self._r_mass_wp,
                        self._r_rest_wp, self._r_com_wp, self._r_cov_wp,
                    ],
                )
                self.launcher.launch(_rigid_polar_svd, self._num_rigids, inputs=[self._r_cov_wp, self._r_rot_wp])
                self.launcher.launch(
                    _rigid_apply_grad,
                    self._r_nv,
                    inputs=[
                        (candidate, wp.vec3), self._r_vids_wp, self._r_bids_wp, self._r_mass_wp,
                        self._r_rest_wp, self._r_com_wp, self._r_rot_wp,
                        self._r_stiff_wp, self._r_act_stiff_wp, self._r_gcomp_wp,
                        self._r_targets_wp, self._r_has_target_wp, (gradient, wp.vec3),
                    ],
                )
            # 6. Sealed air-filled bag internal pressure gradient (runs inside CUDA Graph!)
            if self._air_num_faces > 0 and self._air_stiffness > 0.0:
                self.launcher.launch(_air_volume_reset, 1, inputs=[self._air_vol_wp])
                self.launcher.launch(
                    _air_volume_accum, self._air_num_faces,
                    inputs=[(candidate, wp.vec3), self._air_faces_wp, self._air_vol_wp],
                )
                self.launcher.launch(
                    _air_pressure_grad, self._air_num_faces,
                    inputs=[
                        (candidate, wp.vec3), self._air_faces_wp, self._air_vol_wp,
                        self._air_solid_vol, self._air_rest_vol, self._air_stiffness,
                        (gradient, wp.vec3),
                    ],
                )

        return gradient

    @torch.no_grad()
    def _run_iterations_eager(self, cand, inert, pos, bc, snap, hist, pair_counts=None):
        needs_refresh = None
        for _ in range(self.config.iterations):
            grad = self._unified_gradient(cand, inert, pos, bc, snap.contacts, pair_counts=pair_counts)
            update, new_h = self.fused_net(gradient=grad[None], history=hist, pinned=self.model.pinned, graph=self.graph)
            upd_refined = self.vcycle_enhancer.refine_update(
                cand, pos, update[0], hist.last_update[0], bc, self.model.pinned,
            )
            proposed = cand + upd_refined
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
        # Grow static pair buffers only if capacity exceeded (rare!)
        if not hasattr(self, "_g_vt_v") or nv > len(self._g_vt_v) or ne > len(self._g_ee_a):
            vt_cap = max(65536, int(nv * 2))
            ee_cap = max(131072, int(ne * 2))
            self._g_vt_v = torch.empty(vt_cap, dtype=torch.int32, device=self.device)
            self._g_vt_f = torch.empty(vt_cap, dtype=torch.int32, device=self.device)
            self._g_ee_a = torch.empty(ee_cap, dtype=torch.int32, device=self.device)
            self._g_ee_b = torch.empty(ee_cap, dtype=torch.int32, device=self.device)
            self._g_ref = snap.reference.clone()
            self._g_pair_counts = torch.zeros(2, dtype=torch.int32, device=self.device)
            self._g_snap = ContactSnapshot(self._g_ref, ContactPairs(self._g_vt_v, self._g_vt_f, self._g_ee_a, self._g_ee_b))
            self._iter_graph = None  # trigger single recapture for new capacity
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
    def _ensure_iter_graph(self, st):
        if self._iter_graph is not None:
            return
        # Allocate static input buffers once
        if not hasattr(self, "_g_pos"):
            self._g_pos = st.positions.clone()
            self._g_inert = st.inertial.clone()
            self._g_cand = st.candidate.clone()
            self._g_h_grad = st.history.last_gradient.clone()
            self._g_h_upd = st.history.last_update.clone()
            self._g_h_scale = st.history.log_scale.clone()
            self._g_bc_pts = st.body_contact.collision_points.clone()
            self._g_bc_disp = st.body_contact.collision_displacement.clone()
            self._g_bc_nrm = st.body_contact.collision_normals.clone()
            from nedo.state import ContactPlanes
            self._g_bc = ContactPlanes(self._g_bc_pts, self._g_bc_disp, self._g_bc_nrm)

        self._g_pos.copy_(st.positions)
        self._g_inert.copy_(st.inertial)
        self._g_cand.copy_(st.candidate)
        self._g_h_grad.copy_(st.history.last_gradient)
        self._g_h_upd.copy_(st.history.last_update)
        self._g_h_scale.copy_(st.history.log_scale)
        self._g_bc_pts.copy_(st.body_contact.collision_points)
        self._g_bc_disp.copy_(st.body_contact.collision_displacement)
        self._g_bc_nrm.copy_(st.body_contact.collision_normals)

        # Warmup on side stream before single CUDA Graph capture
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            h_in = History(self._g_h_grad, self._g_h_upd, self._g_h_scale)
            self._run_iterations_eager(
                self._g_cand, self._g_inert, self._g_pos, self._g_bc, self._g_snap, h_in,
                pair_counts=self._g_pair_counts,
            )
        torch.cuda.current_stream(self.device).wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            h_in = History(self._g_h_grad, self._g_h_upd, self._g_h_scale)
            cand_out, h_out, ref_out = self._run_iterations_eager(
                self._g_cand, self._g_inert, self._g_pos, self._g_bc, self._g_snap, h_in,
                pair_counts=self._g_pair_counts,
            )
            self._g_cand.copy_(cand_out)
            self._g_h_grad.copy_(h_out.last_gradient)
            self._g_h_upd.copy_(h_out.last_update)
            self._g_h_scale.copy_(h_out.log_scale)
            self._g_refresh_out = ref_out

        self._iter_graph = graph

    @torch.no_grad()
    def step(
        self,
        t: float,
        rigid_target_fn: Callable[[float], dict[str, torch.Tensor]] | None = None,
        *,
        body_current: torch.Tensor | None = None,
        body_next: torch.Tensor | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        self.vcycle_enhancer.warm_start_step()
        st = self.state
        cfg = self.model.config
        dt = cfg.dt
        damping = math.exp(-cfg.damping_rate * dt) if cfg.damping_rate else 1.0
        rigid_targets = None if rigid_target_fn is None else rigid_target_fn(t + dt)
        self._update_rigid_targets(rigid_targets)

        b_curr = self.ground_vertices if body_current is None else body_current
        b_next = self.ground_vertices if body_next is None else body_next
        self.body_query.query_into(
            st.positions,
            b_next,
            b_curr,
            self._body_planes,
            max_dist=self._body_cull_radius,
            cull_radius=self._body_cull_radius,
            prev_faces=self._body_prev_faces,
        )
        # Algorithmic Fix #1 & #3: Unilateral Separation Gate + Sign-Parity Flip Guard BEFORE gradient!
        self.vcycle_enhancer.filter_body_contacts(st.positions, self._body_planes)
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
            pairs = self.detector.detect(st.inertial, self.config.query_radius, capture=True)
            st.collision_snapshot = ContactSnapshot(st.inertial.clone(), pairs)
            st.candidate = st.inertial.detach()
            snapshot_updated = True

        if st.history is None:
            st.history = self.network.initial_history(st.positions[None])

        if self.config.cuda_graph:
            if snapshot_updated or not hasattr(self, "_g_vt_v"):
                self._sync_static_pairs(st.collision_snapshot)
            self._ensure_iter_graph(st)
            self._g_pos.copy_(st.positions)
            self._g_inert.copy_(st.inertial)
            self._g_cand.copy_(st.candidate)
            self._g_h_grad.copy_(st.history.last_gradient)
            self._g_h_upd.copy_(st.history.last_update)
            self._g_h_scale.copy_(st.history.log_scale)
            self._g_bc_pts.copy_(st.body_contact.collision_points)
            self._g_bc_disp.copy_(st.body_contact.collision_displacement)
            self._g_bc_nrm.copy_(st.body_contact.collision_normals)
            self._iter_graph.replay()
            st.candidate = self._g_cand.clone()
            st.history = History(self._g_h_grad.clone(), self._g_h_upd.clone(), self._g_h_scale.clone())
            if self.dat is not None and self._g_refresh_out is not None and self._g_refresh_out[0]:
                pairs = self.detector.detect(st.candidate, self.config.query_radius, capture=True)
                st.collision_snapshot = ContactSnapshot(st.candidate.clone(), pairs)
                self._sync_static_pairs(st.collision_snapshot)
        else:
            cand_out, h_out, ref_out = self._run_iterations_eager(
                st.candidate, st.inertial, st.positions, st.body_contact, st.collision_snapshot, st.history
            )
            st.candidate = cand_out.detach()
            st.history = History(h_out.last_gradient.detach(), h_out.last_update.detach(), h_out.log_scale.detach())
            if self.dat is not None and ref_out is not None and ref_out[0]:
                pairs = self.detector.detect(st.candidate, self.config.query_radius, capture=True)
                st.collision_snapshot = ContactSnapshot(st.candidate.clone(), pairs)

        st.previous_velocity = st.velocity.clone()
        st.velocity = (st.candidate - st.positions) / dt
        st.positions = st.candidate.detach()
        st.frame += 1

        step_ms = (time.perf_counter() - t0) * 1000.0
        return {"step_ms": step_ms}

    @torch.no_grad()
    def rigid_shape_errors_mm(self) -> dict[str, float]:
        """Measure max vertex deviation (mm) from exact SE(3) rigid shape for every rigid body."""
        errs = {}
        for spec in self.model.rigid_specs:
            x_r = self.state.positions[spec.vertex_slice]
            x_rig, _, _ = _polar_rigid_targets(x_r, spec.rest_local, spec.masses, spec.total_mass)
            errs[spec.name] = float((x_r - x_rig).norm(dim=-1).max().item() * 1000.0)
        return errs
