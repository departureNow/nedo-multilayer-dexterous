#!/usr/bin/env python3
"""Unified 100% Pure NeDO + Real 12-DOF XHand True-Newton Force-Feedback Grasping Benchmark.

Tests 4 distinct physical object classes with the EXACT same:
  - Official 12-DOF XHand URDF + 13 independent watertight convex-hull links (zero sign-parity black holes!)
  - Exact NeDO quadratic contact force sensor matching nedo/energy/contact.py:13: f_n = k * (pen / r) * pen
  - Per-vertex deduplicated true opposing-jaw pinch force: F_pinch = min(F_thumb, F_fingers)
  - Closed-loop bidirectional admittance force controller regulating F_pinch to realistic XHand Newton range (2-9 N)
  - Newton's 2nd/3rd law mid-air hover force-balance audit: F_lift_y == m * g

Objects tested:
  1. towel_plush   : Soft plush cotton towel (Cloth, ~65 g / 0.64 N) -> F_tgt = 2.0 N
  2. elastic_bunny : Soft silicone Stanford Bunny (Volumetric Tet, E=28 kPa, ~185 g / 1.81 N) -> F_tgt = 4.5 N
  3. rigid_box     : Rigid wooden/ABS cube (High-E Tet, E=500 kPa, ~258 g / 2.53 N) -> F_tgt = 5.5 N
  4. heavy_can     : Heavy rigid cylinder can (High-E Tet, E=600 kPa, ~425 g / 4.17 N) -> F_tgt = 8.5 N
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
from paths import NEDO_ROOT as NEDO_GITHUB_DIR
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NEDO_GITHUB_DIR))

from nedo.collision.topology import morton_mesh_permutation
from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial, inference_weights, load_checkpoint, resolve_device
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

from rigid_body import make_box_rigid_body
from xhand_kinematics import XHandModel, make_tf

OUT_DIR = ROOT / "outputs" / "xhand_true_force_multi_obj"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def make_folded_towel(width: float = 0.18, depth: float = 0.18, nx: int = 21, nz: int = 21, y0: float = 0.004, gap_y: float = 0.0030):
    """Build a realistic 2-ply neatly folded cotton washcloth joined cleanly along the -X fold seam."""
    xs = np.linspace(-0.5 * width, 0.5 * width, nx, dtype=np.float32)
    zs = np.linspace(-0.5 * depth, 0.5 * depth, nz, dtype=np.float32)
    xx, zz = np.meshgrid(xs, zs, indexing="ij")
    v_bot = np.stack([xx, np.full_like(xx, y0), zz], axis=-1).reshape(-1, 3)
    y_top = np.full((nx - 1, nz), y0 + gap_y, dtype=np.float32)
    v_top = np.stack([xx[1:], y_top, zz[1:]], axis=-1).reshape(-1, 3)
    verts = np.vstack([v_bot, v_top]).astype(np.float32)

    n_bot = nx * nz

    def bot_id(i, j):
        return i * nz + j

    def top_id(i, j):
        return bot_id(0, j) if i == 0 else n_bot + (i - 1) * nz + j

    faces = []
    for i in range(nx - 1):
        for j in range(nz - 1):
            a, b, c, d = bot_id(i, j), bot_id(i + 1, j), bot_id(i, j + 1), bot_id(i + 1, j + 1)
            if (i + j) % 2 == 0:
                faces.extend([[a, c, d], [a, d, b]])
            else:
                faces.extend([[a, c, b], [b, c, d]])
            a, b, c, d = top_id(i, j), top_id(i + 1, j), top_id(i, j + 1), top_id(i + 1, j + 1)
            if (i + j) % 2 == 0:
                faces.extend([[a, d, c], [a, b, d]])
            else:
                faces.extend([[a, b, c], [b, d, c]])
    return verts, np.asarray(faces, dtype=np.int64)


def make_tet_box(extents=(0.062, 0.064, 0.062), divisions=(5, 5, 5), y0: float = 0.003):
    """Build a positively-oriented structured tetrahedral mesh of a 3D box (6 tets per voxel)."""
    nx, ny, nz = divisions
    xs = np.linspace(-0.5 * extents[0], 0.5 * extents[0], nx + 1, dtype=np.float32)
    ys = np.linspace(y0, y0 + extents[1], ny + 1, dtype=np.float32)
    zs = np.linspace(-0.5 * extents[2], 0.5 * extents[2], nz + 1, dtype=np.float32)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    def vid(i, j, k):
        return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v000 = vid(i, j, k)
                v100 = vid(i + 1, j, k)
                v010 = vid(i, j + 1, k)
                v110 = vid(i + 1, j + 1, k)
                v001 = vid(i, j, k + 1)
                v101 = vid(i + 1, j, k + 1)
                v011 = vid(i, j + 1, k + 1)
                v111 = vid(i + 1, j + 1, k + 1)
                # Kuhn 6-tet decomposition of unit cube
                cube_tets = [
                    (v000, v100, v110, v111),
                    (v000, v110, v010, v111),
                    (v000, v010, v011, v111),
                    (v000, v011, v001, v111),
                    (v000, v001, v101, v111),
                    (v000, v101, v100, v111),
                ]
                for a, b, c, d in cube_tets:
                    det = np.linalg.det(np.stack([verts[b] - verts[a], verts[c] - verts[a], verts[d] - verts[a]], axis=1))
                    if det < 0:
                        tets.append([a, c, b, d])
                    else:
                        tets.append([a, b, c, d])
    return verts.astype(np.float32), np.asarray(tets, dtype=np.int64)


def make_tet_cylinder(radius: float = 0.031, height: float = 0.110, n_rad: int = 12, n_h: int = 6, y0: float = 0.003):
    """Build a positively-oriented structured tetrahedral cylinder (central axis + 2 radial rings)."""
    verts = []
    ys = np.linspace(y0, y0 + height, n_h + 1, dtype=np.float32)
    r_mid = 0.52 * radius
    angles = np.linspace(0.0, 2.0 * math.pi, n_rad, endpoint=False, dtype=np.float32)

    # Layer layout: 0 = center, 1..n_rad = inner ring, n_rad+1..2*n_rad = outer ring
    stride = 1 + 2 * n_rad
    for y in ys:
        verts.append([0.0, float(y), 0.0])
        for a in angles:
            verts.append([float(r_mid * math.cos(a)), float(y), float(r_mid * math.sin(a))])
        for a in angles:
            verts.append([float(radius * math.cos(a)), float(y), float(radius * math.sin(a))])
    verts = np.asarray(verts, dtype=np.float32)

    tets = []

    def add_tet(a, b, c, d):
        det = np.linalg.det(np.stack([verts[b] - verts[a], verts[c] - verts[a], verts[d] - verts[a]], axis=1))
        if det < 0:
            tets.append([a, c, b, d])
        else:
            tets.append([a, b, c, d])

    def add_prism(p0, p1, p2, q0, q1, q2):
        # 3-tet decomposition of triangular prism (p0,p1,p2) -> (q0,q1,q2)
        add_tet(p0, p1, p2, q2)
        add_tet(p0, p1, q2, q1)
        add_tet(p0, q1, q2, q0)

    for j in range(n_h):
        b0 = j * stride
        b1 = (j + 1) * stride
        for k in range(n_rad):
            kn = (k + 1) % n_rad
            # Inner wedge prism: center -> inner[k], inner[kn]
            c0, i0a, i0b = b0, b0 + 1 + k, b0 + 1 + kn
            c1, i1a, i1b = b1, b1 + 1 + k, b1 + 1 + kn
            add_prism(c0, i0a, i0b, c1, i1a, i1b)
            # Outer ring quad -> 2 triangular prisms
            o0a, o0b = b0 + 1 + n_rad + k, b0 + 1 + n_rad + kn
            o1a, o1b = b1 + 1 + n_rad + k, b1 + 1 + n_rad + kn
            add_prism(i0a, o0a, o0b, i1a, o1a, o1b)
            add_prism(i0a, o0b, i0b, i1a, o1b, i1b)

    return verts.astype(np.float32), np.asarray(tets, dtype=np.int64)


def load_scaled_bunny(scale: float = 0.42, y0: float = 0.003):
    data = np.load(ROOT / "assets" / "bunny_tet.npz")
    v = data["vertices"].astype(np.float32) * float(scale)
    t = data["tets"].astype(np.int64)
    # Center X/Z at 0, place bottom at y0
    v[:, 0] -= 0.5 * (v[:, 0].min() + v[:, 0].max())
    v[:, 2] -= 0.5 * (v[:, 2].min() + v[:, 2].max())
    v[:, 1] -= v[:, 1].min() - y0
    return v, t


def power_grasp_joints(c: float) -> dict[str, float]:
    """Smooth 12-DOF top-down opposing 5-finger grasp for 3D objects: c=0 (~180mm open) -> c=1 (~12mm closed)."""
    c = float(np.clip(c, 0.0, 1.0))
    j_idx1 = 0.50 + 0.85 * c
    j_idx2 = 0.25 + 0.55 * c
    return {
        "right_hand_thumb_bend_joint":  1.30 + 0.14 * c,
        "right_hand_thumb_rota_joint1": -0.15 + 0.72 * c,
        "right_hand_thumb_rota_joint2": 0.15 + 0.62 * c,
        "right_hand_index_bend_joint1": 0.0,
        "right_hand_index_rota_joint1": j_idx1,
        "right_hand_index_rota_joint2": j_idx2,
        "right_hand_mid_joint1":        j_idx1,
        "right_hand_mid_joint2":        j_idx2,
        "right_hand_ring_joint1":       j_idx1 - 0.02,
        "right_hand_ring_joint2":       j_idx2 - 0.01,
        "right_hand_pinky_joint1":      j_idx1 - 0.04,
        "right_hand_pinky_joint2":      j_idx2 - 0.02,
    }


def build_topdown_wrist_tf(xhand: XHandModel, target_center: np.ndarray, pitch_deg: float = 78.0, yaw: float = 0.0):
    rad = math.radians(pitch_deg)
    cp, sp = math.cos(rad), math.sin(rad)
    R_base = np.array([
        [0.0, 1.0, 0.0],
        [sp,  0.0, -cp],
        [-cp, 0.0, -sp],
    ], dtype=np.float64)
    cy, sy = math.cos(yaw), math.sin(yaw)
    R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    R = R_yaw @ R_base
    if not hasattr(xhand, "_topdown_ref"):
        tips_ref = xhand.fingertip_positions(make_tf(R_base, np.zeros(3)), power_grasp_joints(0.55))
        xhand._topdown_ref = 0.5 * (tips_ref["thumb"] + tips_ref["mid"])
    ref_world = R_yaw @ xhand._topdown_ref
    t = np.asarray(target_center, dtype=np.float64) - ref_world
    return make_tf(R, t)


def compute_exact_xhand_forces(
    x_curr: torch.Tensor,
    x_prev: torch.Tensor,
    body_contact,
    phys: PhysicsConfig,
    mu: float,
    thumb_slots: list[int],
    finger_slots: list[int],
    col_margin: float,
):
    """Exact NeDO quadratic contact force + Coulomb friction audit (100% matching nedo/energy/contact.py:11-31)."""
    pts = body_contact.collision_points         # (N, C, 3)
    nrms = body_contact.collision_normals       # (N, C, 3)
    disp = body_contact.collision_displacement  # (N, C, 3)
    r = float(phys.body_contact_radius)
    k = float(phys.body_contact_stiffness)
    eps = max(float(phys.friction_eps * phys.dt), 1e-12)

    gap = ((x_curr.unsqueeze(1) - pts) * nrms).sum(dim=-1)  # (N, C)
    valid = (nrms.norm(dim=-1) > 0.5) & (gap < r)
    pen = (r - gap).clamp_min(0.0)
    # Exact NeDO quadratic normal load (N) per (vertex, link)
    load = k * (pen / max(r, 1e-6)) * pen * valid.float()

    # Exact NeDO smoothed Coulomb friction (N) acting ON object from body
    rel = (x_curr - x_prev).unsqueeze(1) - disp
    tang = rel - (rel * nrms).sum(dim=-1, keepdim=True) * nrms
    dist = tang.norm(dim=-1, keepdim=True)
    ratio = (dist / eps).clamp_max(1.0)
    deriv = torch.where(dist < eps, ratio * (2.0 - ratio), torch.ones_like(ratio))
    tang_dir = torch.where(dist > 1e-12, tang / dist.clamp_min(1e-12), torch.zeros_like(tang))
    f_fric = -(mu * load.unsqueeze(-1) * deriv) * tang_dir     # force on object
    f_norm_vec = load.unsqueeze(-1) * nrms                      # force on object

    # Per-vertex deduplicated opposing-jaw normal forces (eliminates multi-link double counting)
    f_thumb = float(load[:, thumb_slots].max(dim=1).values.sum().item())
    f_fingers = float(load[:, finger_slots].max(dim=1).values.sum().item())
    f_pinch = min(f_thumb, f_fingers)
    f_hand_tot = f_thumb + f_fingers

    # Exact net vertical lift force exerted by hand links on object (matches Newton's 2nd law in hover: F_lift_y == m*g!)
    hand_slots = thumb_slots + finger_slots
    f_lift_y = float((f_norm_vec[:, hand_slots, 1] + f_fric[:, hand_slots, 1]).sum().item())
    f_table_y = float(f_norm_vec[:, 0, 1].sum().item())

    # True visual-surface penetration against hand (col_mesh is inflated by +col_margin)
    gap_vis = gap[:, hand_slots] + col_margin
    pen_vis_mask = valid[:, hand_slots] & (gap_vis < -0.0005)
    pen_vcount = int(pen_vis_mask.any(dim=1).sum().item())
    max_pen_mm = float((-gap_vis[pen_vis_mask]).max().item() * 1000.0) if pen_vis_mask.any() else 0.0

    return {
        "f_thumb": f_thumb,
        "f_fingers": f_fingers,
        "f_pinch": f_pinch,
        "f_hand_tot": f_hand_tot,
        "f_lift_y": f_lift_y,
        "f_table_y": f_table_y,
        "pen_vcount": pen_vcount,
        "max_pen_mm": max_pen_mm,
    }


def compute_tet_health(pos: torch.Tensor, tets: torch.Tensor, dm_inv: torch.Tensor) -> tuple[float, float, float, float]:
    corners = pos[tets]
    ds = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
    f = ds @ dm_inv
    dets = torch.linalg.det(f)
    vol_dev = (dets - 1.0).abs().mean().item()
    p001 = float(torch.quantile(dets, 0.001).item())
    inv_frac = float((dets <= 0.0).float().mean().item())
    return float(dets.min().item()), p001, inv_frac, float(vol_dev)


def build_scenario_specs():
    return {
        "towel_plush": {
            "label": "2-Ply Folded Cotton Towel (Cloth)",
            "kind": "cloth",
            "grasp_mode": "pinch",
            "fn_target": 2.0,
            "fn_safe": 10.0,
            "mu": 2.2,
            "k_body": 220.0,
            "body_radius": 0.0038,
            "col_margin": 0.0020,
            "hz": 200,
            "iters": 20,
            "grasp_y": 0.0220,
            "lift_dy": 0.24,
            "move_dx": 0.12,
            "color": (0.20, 0.62, 0.56),
            "c_init": 0.35,
            "c_max": 1.00,
        },
        "soft_sponge": {
            "label": "Soft Foam Sponge Cube (Elastic Tet, E=18 kPa)",
            "kind": "tet",
            "mesh": "box",
            "grasp_mode": "power",
            "density": 260.0,
            "young_modulus": 18000.0,
            "poisson_ratio": 0.30,
            "fn_target": 1.8,
            "fn_safe": 6.0,
            "mu": 1.4,
            "k_body": 260.0,
            "body_radius": 0.0040,
            "col_margin": 0.0018,
            "hz": 200,
            "iters": 24,
            "grasp_y": 0.036,
            "lift_dy": 0.14,
            "move_dx": 0.12,
            "color": (0.92, 0.78, 0.26),
            "c_init": 0.20,
            "c_max": 0.90,
        },
        "elastic_bunny": {
            "label": "Soft Silicone Bunny (Elastic Tet, E=45 kPa)",
            "kind": "tet",
            "mesh": "bunny",
            "grasp_mode": "power",
            "density": 860.0,
            "young_modulus": 45000.0,
            "poisson_ratio": 0.38,
            "fn_target": 3.2,
            "fn_safe": 10.0,
            "mu": 1.4,
            "k_body": 320.0,
            "body_radius": 0.0040,
            "col_margin": 0.0018,
            "hz": 200,
            "iters": 24,
            "grasp_y": 0.044,
            "lift_dy": 0.14,
            "move_dx": 0.12,
            "color": (0.86, 0.45, 0.34),
            "c_init": 0.18,
            "c_max": 0.90,
        },
        "rigid_box": {
            "label": "Rigid Wooden Cube (Hard Tet, E=500 kPa)",
            "kind": "tet",
            "mesh": "box",
            "grasp_mode": "power",
            "density": 1050.0,
            "young_modulus": 500000.0,
            "poisson_ratio": 0.35,
            "fn_target": 5.5,
            "fn_safe": 16.0,
            "mu": 1.2,
            "k_body": 450.0,
            "body_radius": 0.0040,
            "col_margin": 0.0018,
            "hz": 200,
            "iters": 26,
            "grasp_y": 0.036,
            "lift_dy": 0.14,
            "move_dx": 0.12,
            "color": (0.76, 0.56, 0.32),
            "c_init": 0.20,
            "c_max": 0.85,
        },
        "heavy_can": {
            "label": "Heavy Metal Can (Hard Tet, E=600 kPa)",
            "kind": "tet",
            "mesh": "can",
            "grasp_mode": "power",
            "density": 1280.0,
            "young_modulus": 600000.0,
            "poisson_ratio": 0.35,
            "fn_target": 8.5,
            "fn_safe": 24.0,
            "mu": 1.2,
            "k_body": 600.0,
            "body_radius": 0.0040,
            "col_margin": 0.0018,
            "hz": 200,
            "iters": 26,
            "grasp_y": 0.056,
            "lift_dy": 0.14,
            "move_dx": 0.12,
            "color": (0.28, 0.46, 0.72),
            "c_init": 0.20,
            "c_max": 0.85,
        },
    }


def run_one_object(name: str, spec: dict, network: LearnedOptimizer, device: torch.device, save_rollout: bool = True) -> dict:
    hz = int(spec["hz"])
    dt = 1.0 / hz
    total_time = 4.6
    n_steps = int(round(total_time * hz))
    col_margin = float(spec["col_margin"])

    # 1. Build deformable / rigid-tet / cloth NeDO model
    if spec["kind"] == "cloth":
        verts_np, faces_np = make_folded_towel(width=0.18, depth=0.18, nx=21, nz=21, y0=0.004, gap_y=0.0030)
        mat = Material(density=0.85, tri_ke=28.0, tri_ka=50.0, edge_ke=6.0e-3, friction=spec["mu"], cloth_friction=0.65)
        phys = PhysicsConfig(
            dt=dt, gravity=9.81, damping_rate=8.0,
            body_contact_radius=spec["body_radius"], body_contact_stiffness=spec["k_body"],
            cloth_contact_radius=0.0022, cloth_contact_stiffness=200.0,
            friction_eps=0.008,
        )
        solv_cfg = SolverConfig(
            iterations=spec["iters"], cuda_graph=True, reuse_contacts=True,
            dat=True, query_radius=0.014, dat_gamma=0.85, filter_rings=2,
        )
        model = ModelBuilder(torch.as_tensor(verts_np, device=device), torch.as_tensor(faces_np, device=device)).build(
            mat, phys, filter_rings=2
        )
        inv_perm = None
        vis_faces_np = faces_np.astype(np.int32)
    else:
        if spec["mesh"] == "bunny":
            verts_np, tets_np = load_scaled_bunny(scale=0.42, y0=0.003)
        elif spec["mesh"] == "box":
            verts_np, tets_np = make_tet_box(extents=(0.062, 0.064, 0.062), divisions=(5, 5, 5), y0=0.003)
        else:
            verts_np, tets_np = make_tet_cylinder(radius=0.031, height=0.110, n_rad=12, n_h=6, y0=0.003)

        v_t = torch.as_tensor(verts_np, device=device)
        t_t = torch.as_tensor(tets_np, dtype=torch.long, device=device)
        perm, inv_perm, elem_order = morton_mesh_permutation(v_t, t_t)
        v_ord = v_t[perm].contiguous()
        t_ord = inv_perm[t_t][elem_order].contiguous()

        tet_mat = TetMaterial(
            density=spec["density"],
            young_modulus=spec["young_modulus"],
            poisson_ratio=spec["poisson_ratio"],
            friction=spec["mu"],
            lame_shift=True,
        )
        phys = PhysicsConfig(
            dt=dt, gravity=9.81, damping_rate=4.0,
            body_contact_radius=spec["body_radius"], body_contact_stiffness=spec["k_body"],
            cloth_contact_radius=0.0020, cloth_contact_stiffness=150.0,
            friction_eps=0.008,
        )
        solv_cfg = SolverConfig(
            iterations=spec["iters"], cuda_graph=True, reuse_contacts=True,
            dat=False, query_radius=0.018, dat_gamma=0.85, filter_rings=2,
        )
        model = TetModelBuilder(v_ord, t_ord).build(tet_mat, phys, filter_rings=2)
        vis_faces_np = perm[model.faces].detach().cpu().numpy().astype(np.int32)

    mass_kg = float(model.vertex_mass.sum().item())
    weight_n = mass_kg * float(phys.gravity)

    # 2. Build 14 independent watertight convex hulls: 1 static table + 13 XHand links (ZERO overlapping sign_parity!)
    xhand = XHandModel("right", col_target_faces=110, watertight_hull=True, col_margin=col_margin)
    table_rb = make_box_rigid_body("table", (1.20, 0.04, 1.20), (0.0, -0.02, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device)
    table_v = table_rb.world_vertices().detach().cpu().numpy().astype(np.float32)
    table_f = table_rb.faces.detach().cpu().numpy().astype(np.int32)
    n_tv = len(table_v)
    all_faces_np = np.vstack([table_f, xhand.col_packed_faces + n_tv]).astype(np.int32)
    body_faces_t = torch.as_tensor(all_faces_np, dtype=torch.int32, device=device)

    # Slot 0 = table; slots 1..13 = XHand col_link_order
    thumb_slots = [1 + idx for idx, lk in enumerate(xhand.col_link_order) if "thumb" in lk]
    finger_slots = [1 + idx for idx, lk in enumerate(xhand.col_link_order) if "thumb" not in lk]

    def hand_pose_and_verts(target_xyz: np.ndarray, c_val: float):
        if spec["grasp_mode"] == "pinch":
            T = xhand.wrist_tf_for_pinch(target_xyz, yaw=0.0)
            q = xhand.pinch_joints(c_val, tight=False, wide=True, five_finger=True, capstan_curl=True)
        else:
            T = build_topdown_wrist_tf(xhand, target_xyz, pitch_deg=78.0, yaw=0.0)
            q = power_grasp_joints(c_val)
        v_col = xhand.packed_vertices(T, q, collision=True)
        return T, q, np.vstack([table_v, v_col]).astype(np.float32)

    # Trajectory timeline (4.6 s total):
    #   [0.00, 0.40]: Descend open hand from y+0.14 to grasp_y
    #   [0.40, 1.05]: Close fingers under closed-loop Newton admittance force control until F_pinch == fn_target
    #   [1.05, 1.65]: Smooth lift +lift_dy
    #   [1.65, 2.55]: 0.90 s PURE STATIC HOVER in mid-air (zero hand motion -> strict Newton balance F_lift_y == m*g & slip audit!)
    #   [2.55, 3.15]: Smooth lateral transport +move_dx
    #   [3.15, 3.55]: Lower back to grasp_y + 0.004
    #   [3.55, 3.90]: Open fingers cleanly to c_init & retract +0.14 m (release sticking audit!)
    #   [3.90, 4.60]: 0.70 s pure tabletop rest & settling audit
    gy = float(spec["grasp_y"])
    ly = float(spec["lift_dy"])
    dx = float(spec["move_dx"])
    c_init = float(spec["c_init"])
    c_max = float(spec["c_max"])

    def traj_target(t: float) -> tuple[np.ndarray, float, int]:
        if t < 0.40:
            u = smoothstep(t / 0.40)
            return np.array([0.0, gy + 0.14 * (1.0 - u), 0.0]), c_init, 0
        elif t < 1.05:
            return np.array([0.0, gy, 0.0]), c_max, 1
        elif t < 1.65:
            u = smoothstep((t - 1.05) / 0.60)
            return np.array([0.0, gy + ly * u, 0.0]), c_max, 2
        elif t < 2.55:
            return np.array([0.0, gy + ly, 0.0]), c_max, 3
        elif t < 3.15:
            u = smoothstep((t - 2.55) / 0.60)
            return np.array([dx * u, gy + ly, 0.0]), c_max, 4
        elif t < 3.55:
            u = smoothstep((t - 3.15) / 0.40)
            y_set = (gy + 0.040) if spec["kind"] == "cloth" else (gy + 0.004)
            return np.array([dx, gy + ly * (1.0 - u) + y_set * u, 0.0]), c_max, 5
        elif t < 3.75:
            # Open fingers FIRST while stationary so cloth/objects drop cleanly without snagging!
            y_set = (gy + 0.040) if spec["kind"] == "cloth" else (gy + 0.004)
            return np.array([dx, y_set, 0.0]), c_init, 6
        elif t < 4.02:
            u = smoothstep((t - 3.75) / 0.27)
            y_set = (gy + 0.040) if spec["kind"] == "cloth" else (gy + 0.004)
            return np.array([dx, y_set + 0.16 * u, 0.0]), c_init, 6
        else:
            y_set = (gy + 0.040) if spec["kind"] == "cloth" else (gy + 0.004)
            return np.array([dx, y_set + 0.16, 0.0]), c_init, 7

    p0, c0, _ = traj_target(0.0)
    _, _, b0_np = hand_pose_and_verts(p0, c0)
    body_pos = torch.as_tensor(b0_np, dtype=torch.float32, device=device)

    solver = Solver(model, network, body_faces_t, config=solv_cfg)
    state = State(model.rest.clone(), torch.zeros_like(model.rest))

    # Closed-loop Newton admittance state
    c_act = c_init
    f_tgt = float(spec["fn_target"])
    f_safe = float(spec["fn_safe"])
    last_pinch = 0.0
    last_tot = 0.0

    save_stride = max(1, int(round(hz / 30.0)))
    saved_obj, saved_hand, saved_t, saved_ph = [], [], [], []
    hist_t, hist_ph, hist_pinch, hist_thumb, hist_fingers, hist_lift_y, hist_com_y, hist_com_x = [], [], [], [], [], [], [], []
    max_pen_vcount, max_pen_mm = 0, 0.0
    min_det_f = 1.0
    hover_p001_dets, hover_inv_fracs, hover_vol_devs = [], [], []

    torch.cuda.synchronize()
    t_wall0 = time.perf_counter()

    for s in range(n_steps):
        t = s * dt
        tgt_xyz, c_cmd, ph = traj_target(t)

        # Bidirectional true-Newton closed-loop admittance controller
        if ph in (0, 6, 7) or c_cmd <= c_init + 1e-3:
            c_act = max(c_init, c_act - 0.055) if ph >= 6 else c_init
        else:
            if last_tot > f_safe:
                backoff = min(0.012, max(0.002, 0.008 * (last_tot - f_safe) / max(f_safe, 0.5)))
                c_act = max(c_init + 0.05, c_act - backoff)
            else:
                err = f_tgt - last_pinch
                # Fast free-space approach until near contact, then gentle precision admittance (zero closing spike!)
                if last_pinch < 0.15 and err > 0.0:
                    if spec["grasp_mode"] == "pinch" and c_act > 0.55:
                        dc = 0.0035
                    else:
                        dc = 0.012 if ph == 1 else 0.006
                else:
                    dc = float(np.clip(0.007 * err / max(f_tgt, 0.5), -0.004, 0.005))
                c_act = float(np.clip(c_act + dc, c_init, c_max))

        T_hand, q_hand, bn_np = hand_pose_and_verts(tgt_xyz, c_act)
        body_next = torch.as_tensor(bn_np, dtype=torch.float32, device=device)
        x_prev = state.positions.clone()

        solver.step(state, Control(body_current=body_pos, body_next=body_next))

        # Evaluate exact NeDO quadratic contact force + friction at step end
        bc = solver.body_query.query(state.positions, body_next, body_pos)
        fm = compute_exact_xhand_forces(
            state.positions, x_prev, bc, phys, float(spec["mu"]), thumb_slots, finger_slots, col_margin
        )
        body_pos = body_next

        last_pinch = fm["f_pinch"]
        last_tot = fm["f_hand_tot"]
        max_pen_vcount = max(max_pen_vcount, fm["pen_vcount"])
        max_pen_mm = max(max_pen_mm, fm["max_pen_mm"])

        com = (state.positions * model.vertex_mass[:, None]).sum(0) / model.vertex_mass.sum()
        com_x, com_y = float(com[0].item()), float(com[1].item())

        if spec["kind"] == "tet" and (s % 4 == 0 or ph == 3):
            det_min, p001_det, inv_fr, vol_dev = compute_tet_health(state.positions, model.tets, model.tet_dm_inverse)
            min_det_f = min(min_det_f, det_min)
            if ph == 3:
                hover_p001_dets.append(p001_det)
                hover_inv_fracs.append(inv_fr)
                hover_vol_devs.append(vol_dev)

        hist_t.append(t)
        hist_ph.append(ph)
        hist_pinch.append(fm["f_pinch"])
        hist_thumb.append(fm["f_thumb"])
        hist_fingers.append(fm["f_fingers"])
        hist_lift_y.append(fm["f_lift_y"])
        hist_com_y.append(com_y)
        hist_com_x.append(com_x)

        if save_rollout and (s % save_stride == 0 or s == n_steps - 1):
            pts_out = state.positions[inv_perm] if inv_perm is not None else state.positions
            saved_obj.append(pts_out.detach().cpu().numpy().astype(np.float32))
            saved_hand.append(xhand.packed_vertices(T_hand, q_hand, collision=False).astype(np.float32))
            saved_t.append(t)
            saved_ph.append(ph)

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_wall0
    step_fps = n_steps / max(wall_s, 1e-6)

    ht = np.asarray(hist_t)
    hph = np.asarray(hist_ph)
    hpinch = np.asarray(hist_pinch)
    hlift = np.asarray(hist_lift_y)
    hcomy = np.asarray(hist_com_y)
    hcomx = np.asarray(hist_com_x)

    hover_mask = (hph == 3)
    # Use steady mid-to-late hover window [1.85, 2.50]s for exact static equilibrium check (F_lift_y == m*g)
    steady_hover = (ht >= 1.85) & (ht <= 2.50)
    grasp_mask = (hph >= 1) & (hph <= 5)
    rel_mask = (ht >= 4.02)

    hover_pinch_med = float(np.median(hpinch[steady_hover]))
    hover_pinch_mean = float(np.mean(hpinch[steady_hover]))
    grasp_pinch_peak = float(hpinch[grasp_mask].max())
    hover_lift_y_mean = float(np.mean(hlift[steady_hover]))
    lift_weight_ratio = hover_lift_y_mean / max(weight_n, 1e-6)

    com_y_init = float(hcomy[0])
    com_y_hover_med = float(np.median(hcomy[steady_hover]))
    lift_gain_cm = (com_y_hover_med - com_y_init) * 100.0
    # Slip drift during steady 0.65 s pure static hover
    hover_slip_mm = float((hcomy[steady_hover][0] - hcomy[steady_hover][-1]) * 1000.0)
    transport_dx_cm = float((hcomx[-1] - hcomx[0]) * 100.0)
    rel_max_fn = float(np.max(np.asarray(hist_thumb)[rel_mask] + np.asarray(hist_fingers)[rel_mask]))
    final_fn = float(hist_thumb[-1] + hist_fingers[-1])

    # Settle jitter over last 0.35s
    if save_rollout and len(saved_obj) >= 12:
        arr_o = np.stack(saved_obj, axis=0)
        settle_acc = np.linalg.norm(arr_o[-8:] - 2.0 * arr_o[-9:-1] + arr_o[-10:-2], axis=-1) * 1000.0
        jitter_mm = float(settle_acc.mean())
    else:
        jitter_mm = 0.0

    # Deformation / strain metric
    if spec["kind"] == "cloth":
        er = model.edge_ratios(state.positions)
        strain_info = f"ClothMaxStr={float(er.max().item()):.3f}x"
        max_strain = float(er.max().item())
        mean_vol_dev_pct = 0.0
        hover_p001_det = 1.0
        hover_inv_pct = 0.0
    else:
        mean_vol_dev_pct = float(np.mean(hover_vol_devs) * 100.0) if hover_vol_devs else 0.0
        hover_p001_det = float(np.min(hover_p001_dets)) if hover_p001_dets else 1.0
        hover_inv_pct = float(np.mean(hover_inv_fracs) * 100.0) if hover_inv_fracs else 0.0
        strain_info = f"HoverDetP001={hover_p001_det:.3f} Inv={hover_inv_pct:.2f}% VolDev={mean_vol_dev_pct:.2f}%"
        max_strain = 1.0

    passed = (
        lift_gain_cm >= 8.0
        and abs(hover_slip_mm) < 12.0
        and transport_dx_cm >= 7.0
        and rel_max_fn < 0.05
        and (spec["kind"] == "cloth" or (hover_p001_det > 0.30 and hover_inv_pct < 0.20))
        and (0.85 <= lift_weight_ratio <= 1.15)
    )

    rec = {
        "name": name,
        "label": spec["label"],
        "kind": spec["kind"],
        "n_verts": int(len(model.rest)),
        "n_elems": int(len(model.faces) if spec["kind"] == "cloth" else len(model.tets)),
        "mass_g": round(mass_kg * 1000.0, 1),
        "weight_n": round(weight_n, 2),
        "mu": float(spec["mu"]),
        "k_body": float(spec["k_body"]),
        "fn_target_n": round(f_tgt, 2),
        "hover_pinch_med_n": round(hover_pinch_med, 2),
        "hover_pinch_mean_n": round(hover_pinch_mean, 2),
        "grasp_pinch_peak_n": round(grasp_pinch_peak, 2),
        "hover_lift_y_n": round(hover_lift_y_mean, 2),
        "newton_balance_ratio": round(lift_weight_ratio, 3),
        "coulomb_min_fn_n": round(weight_n / (2.0 * float(spec["mu"])), 2),
        "lift_gain_cm": round(lift_gain_cm, 1),
        "hover_slip_mm": round(hover_slip_mm, 2),
        "transport_dx_cm": round(transport_dx_cm, 1),
        "rel_max_fn_n": round(rel_max_fn, 3),
        "final_fn_n": round(final_fn, 3),
        "vis_pen_verts": max_pen_vcount,
        "vis_pen_max_mm": round(max_pen_mm, 2),
        "min_det_f": round(hover_p001_det, 3),
        "hover_inv_pct": round(hover_inv_pct, 3),
        "hover_vol_dev_pct": round(mean_vol_dev_pct, 2),
        "max_cloth_strain": round(max_strain, 3),
        "settle_jitter_mm": round(jitter_mm, 3),
        "step_fps": round(step_fps, 1),
        "wall_s": round(wall_s, 2),
        "passed": bool(passed),
    }

    print(
        f"[{name:14s}] PASS={str(passed):5s} | Mass={rec['mass_g']:5.1f}g (mg={rec['weight_n']:.2f}N) | "
        f"F_pinch(med/peak)={rec['hover_pinch_med_n']:.2f}/{rec['grasp_pinch_peak_n']:.2f}N (tgt={f_tgt:.1f}N) | "
        f"Hover F_lift_y={rec['hover_lift_y_n']:.2f}N (F_y/mg={rec['newton_balance_ratio']:.3f}) | "
        f"Lift=+{rec['lift_gain_cm']:.1f}cm Slip={rec['hover_slip_mm']:+.2f}mm Move=+{rec['transport_dx_cm']:.1f}cm | "
        f"RelFn={rec['rel_max_fn_n']:.2f}N | {strain_info} | VisPen={max_pen_vcount}v/{max_pen_mm:.2f}mm | {step_fps:.1f} FPS",
        flush=True,
    )

    if save_rollout:
        np.savez_compressed(
            OUT_DIR / f"rollout_{name}.npz",
            obj_verts=np.stack(saved_obj, axis=0),
            obj_faces=vis_faces_np,
            hand_verts=np.stack(saved_hand, axis=0),
            hand_faces=xhand.vis_packed_faces.astype(np.int32),
            t_vid=np.asarray(saved_t, dtype=np.float32),
            ph_vid=np.asarray(saved_ph, dtype=np.int32),
            hist_t=ht.astype(np.float32),
            hist_ph=hph.astype(np.int32),
            hist_pinch=hpinch.astype(np.float32),
            hist_thumb=np.asarray(hist_thumb, dtype=np.float32),
            hist_fingers=np.asarray(hist_fingers, dtype=np.float32),
            hist_lift_y=hlift.astype(np.float32),
            hist_com_y=hcomy.astype(np.float32),
            hist_com_x=hcomx.astype(np.float32),
            weight_n=np.float32(weight_n),
            fn_target=np.float32(f_tgt),
            color=np.asarray(spec["color"], dtype=np.float32),
            label=np.asarray(spec["label"]),
        )
    return rec


def main():
    parser = argparse.ArgumentParser(description="XHand Multi-Object True-Newton Force Feedback Benchmark (100% Pure NeDO)")
    parser.add_argument("--objects", nargs="*", default=["towel_plush", "soft_sponge", "elastic_bunny", "rigid_box", "heavy_can"])
    parser.add_argument("--merge-json", action="store_true", help="Merge updated objects into existing results JSON")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = resolve_device()
    weights = inference_weights(load_checkpoint(NEDO_GITHUB_DIR / "checkpoints" / "2026-12-05.pt"))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    specs = build_scenario_specs()
    new_results = {}
    for name in args.objects:
        if name not in specs:
            raise ValueError(f"Unknown object {name}; choices: {list(specs.keys())}")
        new_results[name] = run_one_object(name, specs[name], network, device, save_rollout=not args.no_save)

    out_json = OUT_DIR / "results_multi_object_force.json"
    if args.merge_json and out_json.exists():
        old_list = json.loads(out_json.read_text())
        merged = {r["name"]: r for r in old_list}
        merged.update(new_results)
        order = ["towel_plush", "soft_sponge", "elastic_bunny", "rigid_box", "heavy_can"]
        results = [merged[k] for k in order if k in merged]
    else:
        results = [new_results[k] for k in args.objects]
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
