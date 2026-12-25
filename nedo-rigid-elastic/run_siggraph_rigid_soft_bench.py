"""SIGGRAPH-Class Large-Scale Rigid-Soft Coupling Stress-Test & Diagnostic Suite for Unified NeDO.

Runs 4 iconic SIGGRAPH rigid-soft coupling & extreme deformation benchmarks and audits failure modes:
  1. hydraulic_press   : 4 elastic Bunnies (6,008V/20,652T) + 2 dynamic spheres crushed to ~70% compression
  2. roller_wringer    : 3 elastic Bunnies (4,506V/15,489T) squeezed through counter-rotating twin rollers (55% gap)
  3. hopper_avalanche  : 24-body mix (12 elastic bodies ~7.2kV/24kT + 12 dynamic 6-DOF rigid cubes/spheres) in funnel/bin
  4. cannonball_impact : Heavy rigid cannonball (v=9.0 m/s, 2.5 kg) impacting 12-block elastic tower (tunneling & impact test)

Saves:
  outputs/siggraph_bench/<case>_rollout.npz
  outputs/siggraph_bench/bench_summary.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import tetgen
import torch
import trimesh

ROOT = Path(__file__).resolve().parent
from paths import NEDO_ROOT as NEDO_GITHUB_DIR
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NEDO_GITHUB_DIR))

from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial, resolve_device
from rigid_body import RigidBody, RigidBodySystem, make_box_rigid_body, quat_from_axis_angle
from unified_nedo import UnifiedModelBuilder, UnifiedNeDOSolver

OUT_DIR = ROOT / "outputs" / "siggraph_bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_sphere_rigid_body(
    name: str, radius: float, position: tuple[float, float, float], *,
    mass: float = 1.0, mode: str = "dynamic", subdivisions: int = 2,
    device: torch.device = torch.device("cuda"), **kwargs,
) -> RigidBody:
    sph = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    verts = torch.as_tensor(np.ascontiguousarray(sph.vertices), dtype=torch.float32, device=device)
    faces = torch.as_tensor(np.ascontiguousarray(sph.faces), dtype=torch.long, device=device)
    I_val = 0.4 * mass * radius * radius
    inertia = torch.diag(torch.tensor([I_val, I_val, I_val], dtype=torch.float32, device=device))
    return RigidBody(
        name=name, local_vertices=verts, faces=faces, mass=mass, inertia_body=inertia,
        position=torch.tensor(position, dtype=torch.float32, device=device),
        quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device),
        linear_velocity=torch.zeros(3, dtype=torch.float32, device=device),
        angular_velocity=torch.zeros(3, dtype=torch.float32, device=device),
        mode=mode, **kwargs,
    )


def make_cylinder_rigid_body(
    name: str, radius: float, height: float, position: tuple[float, float, float], *,
    mass: float = 5.0, mode: str = "pd_actuated", sections: int = 28,
    device: torch.device = torch.device("cuda"), **kwargs,
) -> RigidBody:
    """Cylinder aligned with Z-axis (perfect for horizontal rollers)."""
    cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    verts = torch.as_tensor(np.ascontiguousarray(cyl.vertices), dtype=torch.float32, device=device)
    faces = torch.as_tensor(np.ascontiguousarray(cyl.faces), dtype=torch.long, device=device)
    iz = 0.5 * mass * radius * radius
    ix = mass * (3 * radius * radius + height * height) / 12.0
    inertia = torch.diag(torch.tensor([ix, ix, iz], dtype=torch.float32, device=device))
    return RigidBody(
        name=name, local_vertices=verts, faces=faces, mass=mass, inertia_body=inertia,
        position=torch.tensor(position, dtype=torch.float32, device=device),
        quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device),
        linear_velocity=torch.zeros(3, dtype=torch.float32, device=device),
        angular_velocity=torch.zeros(3, dtype=torch.float32, device=device),
        mode=mode, **kwargs,
    )


def build_cube_tet(size: float = 0.095):
    m = trimesh.creation.box(extents=(size, size, size)).subdivide()
    tet = tetgen.TetGen(m.vertices.astype(np.float64), m.faces.astype(np.int32))
    res = tet.tetrahedralize(order=1, mindihedral=20, minratio=1.5, maxvolume=1.2e-5)
    return res[0].astype(np.float32), res[1].astype(np.int64)


def extract_surface_faces(tets: np.ndarray) -> np.ndarray:
    """Extract oriented boundary triangles of a tet mesh for fast visualization."""
    f0 = tets[:, [0, 2, 1]]
    f1 = tets[:, [0, 1, 3]]
    f2 = tets[:, [1, 2, 3]]
    f3 = tets[:, [2, 0, 3]]
    all_f = np.vstack([f0, f1, f2, f3])
    sorted_f = np.sort(all_f, axis=1)
    _, idx, counts = np.unique(sorted_f, axis=0, return_index=True, return_counts=True)
    return all_f[idx[counts == 1]].astype(np.int32)


def compute_tet_inversion_stats(pos: torch.Tensor, tets: torch.Tensor, rest_inv_dm: torch.Tensor):
    """Compute exact det(F) for all tetrahedra on GPU."""
    p0 = pos[tets[:, 0]]
    p1 = pos[tets[:, 1]]
    p2 = pos[tets[:, 2]]
    p3 = pos[tets[:, 3]]
    Ds = torch.stack([p1 - p0, p2 - p0, p3 - p0], dim=-1)  # (T, 3, 3)
    F = torch.bmm(Ds, rest_inv_dm)
    detF = torch.linalg.det(F)
    inv_pct = float((detF <= 0.0).float().mean().item()) * 100.0
    squash_pct = float((detF < 0.25).float().mean().item()) * 100.0
    min_det = float(detF.min().item())
    return inv_pct, squash_pct, min_det, detF


def precompute_rest_inv_dm(rest_pos: torch.Tensor, tets: torch.Tensor) -> torch.Tensor:
    p0 = rest_pos[tets[:, 0]]
    p1 = rest_pos[tets[:, 1]]
    p2 = rest_pos[tets[:, 2]]
    p3 = rest_pos[tets[:, 3]]
    Dm = torch.stack([p1 - p0, p2 - p0, p3 - p0], dim=-1)
    return torch.linalg.inv(Dm)


def compute_body_penetration_mm(pos: torch.Tensor, body_contact) -> tuple[float, float, np.ndarray]:
    """Extract per-vertex max penetration depth (mm) from NeDO body_contact planes (N, C, 3)."""
    if body_contact is None:
        return 0.0, 0.0, np.zeros(len(pos), dtype=np.float32)
    pts = body_contact.collision_points      # (N, C, 3)
    nrms = body_contact.collision_normals    # (N, C, 3)
    valid = nrms.norm(dim=-1) > 0.5          # (N, C)
    if not torch.any(valid):
        return 0.0, 0.0, np.zeros(len(pos), dtype=np.float32)
    diff = pos.unsqueeze(1) - pts            # (N, C, 3)
    sd = (diff * nrms).sum(dim=-1)           # (N, C)
    pen_c = torch.where(valid & (sd < 0.0), -sd * 1000.0, torch.zeros_like(sd))
    pen = pen_c.max(dim=-1).values           # (N,)
    max_pen = float(pen.max().item())
    p99_pen = float(torch.quantile(pen, 0.99).item())
    return max_pen, p99_pen, pen.detach().cpu().numpy().astype(np.float32)


def run_case(
    case_name: str,
    title: str,
    builder: UnifiedModelBuilder,
    bodies: list[RigidBody],
    tet_mat: TetMaterial,
    physics_cfg: PhysicsConfig,
    solver_cfg: SolverConfig,
    total_time: float,
    target_fn,
    dynamic_spheres_info: list[tuple[int, float]] | None = None,
    device: torch.device = torch.device("cuda"),
):
    print(f"\n================ {case_name}: {title} ================", flush=True)
    cloth_mat = Material(density=0.2, friction=0.85, cloth_friction=0.6)
    model = builder.build(cloth_mat, tet_mat, physics_cfg, filter_rings=solver_cfg.filter_rings)

    rs = RigidBodySystem(bodies)
    body_pos = rs.world_vertices()
    solver = UnifiedNeDOSolver(model, body_pos, rs.faces, solver_config=solver_cfg)
    rs.build_component_map(solver.body_query)

    rest_pos = solver.state.positions.clone()
    tets_t = model.tets
    rest_inv_dm = model.tet_dm_inverse
    surf_faces = extract_surface_faces(tets_t.detach().cpu().numpy())

    n_verts = len(rest_pos)
    n_tets = len(tets_t)
    nb = len(bodies)
    print(f"Scale: {n_verts} elastic verts, {n_tets} tets, {nb} rigid bodies ({sum(b.mode=='dynamic' for b in bodies)} dynamic)", flush=True)

    dt = physics_cfg.dt
    n_steps = int(round(total_time / dt))
    save_stride = max(1, int(round((1.0 / 30.0) / dt)))  # 30 fps

    tgt_pos_np = np.zeros((nb, 3), dtype=np.float32)
    tgt_vel_np = np.zeros((nb, 3), dtype=np.float32)
    tgt_quat_np = np.zeros((nb, 4), dtype=np.float32)
    tgt_quat_np[:, 0] = 1.0
    has_pos_t = torch.zeros(nb, dtype=torch.int32, device=device)
    has_quat_t = torch.zeros(nb, dtype=torch.int32, device=device)
    for i, b in enumerate(bodies):
        if b.mode == "pd_actuated":
            has_pos_t[i] = 1
            if not b.lock_rotation:
                has_quat_t[i] = 1

    tgt_pos_g = torch.zeros((nb, 3), dtype=torch.float32, device=device)
    tgt_vel_g = torch.zeros((nb, 3), dtype=torch.float32, device=device)
    tgt_quat_g = torch.zeros((nb, 4), dtype=torch.float32, device=device)
    tgt_quat_g[:, 0] = 1.0

    last_f = torch.zeros((nb, 3), device=device)
    last_t = torch.zeros((nb, 3), device=device)

    saved_e = []
    saved_b = []
    saved_pen = []
    saved_inv_v = []
    saved_fps = []
    step_ms_list = []

    peak_inv_pct = 0.0
    min_detF_all = 1.0
    peak_pen_mm = 0.0
    peak_p99_mm = 0.0
    peak_speed = 0.0
    peak_rb_rb_pen_mm = 0.0
    nan_detected = False

    t_wall0 = time.perf_counter()
    for s in range(n_steps):
        t = s * dt
        b_curr = body_pos
        target_fn(t + dt, tgt_pos_np, tgt_vel_np, tgt_quat_np)
        tgt_pos_g.copy_(torch.from_numpy(tgt_pos_np))
        tgt_vel_g.copy_(torch.from_numpy(tgt_vel_np))
        tgt_quat_g.copy_(torch.from_numpy(tgt_quat_np))

        rs.step_packed(dt, physics_cfg.gravity, tgt_pos_g, tgt_vel_g, tgt_quat_g, has_pos_t, has_quat_t, last_f, last_t)
        b_next = rs.world_vertices()
        x_prev = solver.state.positions.clone()
        info = solver.step(t, body_current=b_curr, body_next=b_next)
        body_pos = b_next

        react = rs.compute_contact_reactions(solver.state.positions, x_prev, solver.state.body_contact, physics_cfg, tet_mat.friction)
        last_f = 0.5 * react["forces"] + 0.5 * last_f
        last_t = 0.5 * react["torques"] + 0.5 * last_t

        if s >= 5:
            step_ms_list.append(float(info["step_ms"]))

        if torch.isnan(solver.state.positions).any() or torch.isinf(solver.state.positions).any():
            nan_detected = True
            print(f"  [ERROR] NaN/Inf detected at step {s} (t={t:.3f}s)!", flush=True)
            break

        if s % save_stride == 0 or s == n_steps - 1:
            inv_pct, squash_pct, min_det, detF = compute_tet_inversion_stats(solver.state.positions, tets_t, rest_inv_dm)
            max_pen, p99_pen, pen_v = compute_body_penetration_mm(solver.state.positions, solver.state.body_contact)
            spd = float(solver.state.velocity.norm(dim=-1).max().item())

            peak_inv_pct = max(peak_inv_pct, inv_pct)
            min_detF_all = min(min_detF_all, min_det)
            peak_pen_mm = max(peak_pen_mm, max_pen)
            peak_p99_mm = max(peak_p99_mm, p99_pen)
            peak_speed = max(peak_speed, spd)

            # Check dynamic rigid-rigid overlap if spheres present
            if dynamic_spheres_info:
                rb_pos_cpu = rs._pos.detach().cpu().numpy()
                for i in range(len(dynamic_spheres_info)):
                    bi, ri = dynamic_spheres_info[i]
                    for j in range(i + 1, len(dynamic_spheres_info)):
                        bj, rj = dynamic_spheres_info[j]
                        dist = float(np.linalg.norm(rb_pos_cpu[bi] - rb_pos_cpu[bj]))
                        ov = max(0.0, (ri + rj) - dist) * 1000.0
                        peak_rb_rb_pen_mm = max(peak_rb_rb_pen_mm, ov)

            # Per-vertex inversion indicator (for red heatmap!)
            inv_mask = (detF <= 0.0).float()
            v_inv = torch.zeros(n_verts, device=device)
            if inv_mask.sum() > 0:
                v_inv.index_add_(0, tets_t[:, 0], inv_mask)
                v_inv.index_add_(0, tets_t[:, 1], inv_mask)
                v_inv.index_add_(0, tets_t[:, 2], inv_mask)
                v_inv.index_add_(0, tets_t[:, 3], inv_mask)

            saved_e.append(solver.state.positions.detach().cpu().numpy().astype(np.float32))
            saved_b.append(body_pos.detach().cpu().numpy().astype(np.float32))
            saved_pen.append(pen_v)
            saved_inv_v.append((v_inv > 0).float().detach().cpu().numpy().astype(np.float32))
            rec_ms = float(np.mean(step_ms_list[-save_stride:])) if step_ms_list else float(info["step_ms"])
            saved_fps.append(1000.0 / max(rec_ms, 1e-3))

        if s % 240 == 0 or s == n_steps - 1:
            inv_pct, _, min_det, _ = compute_tet_inversion_stats(solver.state.positions, tets_t, rest_inv_dm)
            max_pen, _, _ = compute_body_penetration_mm(solver.state.positions, solver.state.body_contact)
            print(f"  t={t:4.2f}s | inv={inv_pct:5.2f}% (minJ={min_det:+.3f}) | maxPen={max_pen:5.2f}mm | {info['step_ms']:.2f}ms", flush=True)

    wall_s = time.perf_counter() - t_wall0
    mean_ms = float(np.mean(step_ms_list)) if step_ms_list else 0.0
    mean_fps = 1000.0 / max(mean_ms, 1e-3)

    summary = {
        "case": case_name,
        "title": title,
        "n_verts": n_verts,
        "n_tets": n_tets,
        "n_rigid": nb,
        "n_dynamic_rigid": int(sum(b.mode == "dynamic" for b in bodies)),
        "steps": n_steps,
        "wall_s": round(wall_s, 2),
        "mean_ms": round(mean_ms, 2),
        "mean_fps": round(mean_fps, 1),
        "peak_inverted_tet_pct": round(peak_inv_pct, 2),
        "min_det_F": round(min_detF_all, 4),
        "peak_rigid_soft_pen_mm": round(peak_pen_mm, 2),
        "peak_p99_pen_mm": round(peak_p99_mm, 2),
        "peak_rigid_rigid_pen_mm": round(peak_rb_rb_pen_mm, 2),
        "peak_vertex_speed_mps": round(peak_speed, 2),
        "nan_detected": nan_detected,
    }
    print(f"SUMMARY [{case_name}]: {mean_fps:.1f} FPS ({mean_ms:.2f}ms) | inv={peak_inv_pct:.2f}% (minJ={min_detF_all:+.3f}) | pen={peak_pen_mm:.2f}mm (p99={peak_p99_mm:.2f}mm) | rb-rb={peak_rb_rb_pen_mm:.1f}mm", flush=True)

    np.savez(
        OUT_DIR / f"{case_name}_rollout.npz",
        fps=30.0,
        title=title,
        surf_faces=surf_faces,
        rigid_faces=rs.faces.detach().cpu().numpy().astype(np.int32),
        elastic_pos=np.stack(saved_e, axis=0),
        rigid_pos=np.stack(saved_b, axis=0),
        pen_mm=np.stack(saved_pen, axis=0),
        inv_v=np.stack(saved_inv_v, axis=0),
        solver_fps=np.array(saved_fps, dtype=np.float32),
        summary_json=json.dumps(summary),
    )
    return summary


def main():
    device = resolve_device()
    bunny = np.load(ROOT / "assets" / "bunny_tet.npz")
    bv = bunny["vertices"].astype(np.float32)
    bt = bunny["tets"].astype(np.int64)
    # Normalize bunny height to 0.16 m
    scale_b = 0.16 / float(bv[:, 1].max() - bv[:, 1].min())
    bv = (bv - np.array([bv[:, 0].mean(), bv[:, 1].min(), bv[:, 2].mean()], dtype=np.float32)) * scale_b
    cv, ct = build_cube_tet(0.090)

    all_summaries = []

    # =========================================================================
    # CASE 1: HYDRAULIC PRESS EXTREME SQUEEZE (4 Bunnies + 2 Dynamic Steel Balls)
    # =========================================================================
    dt1 = 1.0 / 240.0
    tet_mat1 = TetMaterial(density=550.0, young_modulus=45000.0, poisson_ratio=0.40, friction=0.75, lame_shift=True)
    phys1 = PhysicsConfig(dt=dt1, gravity=9.81, damping_rate=1.2, body_contact_radius=0.004, body_contact_stiffness=4200.0, cloth_contact_radius=0.002, cloth_contact_stiffness=1000.0, friction_eps=0.01)
    solv1 = SolverConfig(iterations=18, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.012, dat_gamma=0.85, filter_rings=2)
    b1 = UnifiedModelBuilder(device)
    offsets1 = [(-0.11, 0.02, -0.05), (0.11, 0.02, 0.05), (-0.09, 0.19, 0.05), (0.09, 0.19, -0.05)]
    for i, (ox, oy, oz) in enumerate(offsets1):
        v_i = bv + np.array([ox, oy, oz], dtype=np.float32)
        b1.add_soft_tet(f"bunny_{i}", torch.as_tensor(v_i, device=device), torch.as_tensor(bt, device=device), tet_mat1)
    bodies1 = [
        make_box_rigid_body("floor", (0.60, 0.04, 0.44), (0.0, -0.02, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_box_rigid_body("wall_l", (0.04, 0.56, 0.44), (-0.28, 0.26, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_box_rigid_body("wall_r", (0.04, 0.56, 0.44), (0.28, 0.26, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_box_rigid_body("wall_b", (0.60, 0.56, 0.04), (0.0, 0.26, -0.20), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_box_rigid_body("press_ram", (0.50, 0.04, 0.36), (0.0, 0.50, 0.0), mass=12.0, mode="pd_actuated", subdivisions=2, device=device, gravity_scale=0.0, kp_pos=45000.0, kd_pos=1200.0, lock_rotation=True),
        make_sphere_rigid_body("ball_0", 0.050, (-0.02, 0.37, 0.0), mass=0.8, mode="dynamic", subdivisions=2, device=device),
        make_sphere_rigid_body("ball_1", 0.050, (0.05, 0.38, 0.02), mass=0.8, mode="dynamic", subdivisions=2, device=device),
    ]
    def tgt1(t, tp, tv, tq):
        # Descend 0.50 -> 0.13 (70% squeeze!) over 0.4..2.0s, hold 2.0..2.8s, lift back 2.8..4.0s
        if t < 0.4:
            y, vy = 0.50, 0.0
        elif t < 2.0:
            u = (t - 0.4) / 1.6
            y = 0.50 - 0.37 * (3*u*u - 2*u*u*u)
            vy = -0.37 * (6*u - 6*u*u) / 1.6
        elif t < 2.8:
            y, vy = 0.13, 0.0
        else:
            u = min(1.0, (t - 2.8) / 1.2)
            y = 0.13 + 0.37 * (3*u*u - 2*u*u*u)
            vy = 0.37 * (6*u - 6*u*u) / 1.2
        tp[4] = [0.0, y, 0.0]; tv[4] = [0.0, vy, 0.0]

    all_summaries.append(run_case(
        "hydraulic_press", "Case 1: Hydraulic Press Extreme Squeeze (70% Compression)",
        b1, bodies1, tet_mat1, phys1, solv1, 4.0, tgt1, dynamic_spheres_info=[(5, 0.050), (6, 0.050)], device=device,
    ))

    # =========================================================================
    # CASE 2: COUNTER-ROTATING TWIN ROLLER WRINGER (3 Bunnies through 55% Gap)
    # =========================================================================
    tet_mat2 = TetMaterial(density=500.0, young_modulus=35000.0, poisson_ratio=0.38, friction=1.15, lame_shift=True)
    phys2 = PhysicsConfig(dt=dt1, gravity=9.81, damping_rate=1.0, body_contact_radius=0.004, body_contact_stiffness=4000.0, cloth_contact_radius=0.002, cloth_contact_stiffness=1000.0, friction_eps=0.01)
    solv2 = SolverConfig(iterations=18, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.012, dat_gamma=0.85, filter_rings=2)
    b2 = UnifiedModelBuilder(device)
    for i in range(3):
        v_i = bv + np.array([0.0, 0.48 + i * 0.19, (i - 1) * 0.04], dtype=np.float32)
        b2.add_soft_tet(f"bunny_w_{i}", torch.as_tensor(v_i, device=device), torch.as_tensor(bt, device=device), tet_mat2)
    R_roll = 0.095
    gap_half = 0.045  # total gap = 90 mm vs 160 mm bunny!
    bodies2 = [
        make_box_rigid_body("floor", (0.80, 0.04, 0.60), (0.0, -0.02, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_cylinder_rigid_body("roller_L", R_roll, 0.42, (-(R_roll + gap_half), 0.30, 0.0), mass=8.0, mode="pd_actuated", device=device, gravity_scale=0.0, kp_pos=35000.0, kd_pos=800.0, kp_rot=600.0, kd_rot=25.0),
        make_cylinder_rigid_body("roller_R", R_roll, 0.42, (+(R_roll + gap_half), 0.30, 0.0), mass=8.0, mode="pd_actuated", device=device, gravity_scale=0.0, kp_pos=35000.0, kd_pos=800.0, kp_rot=600.0, kd_rot=25.0),
    ]
    def tgt2(t, tp, tv, tq):
        omega = 2.6  # rad/s pulling downward through the center gap
        ang = omega * t
        tp[1] = [-(R_roll + gap_half), 0.30, 0.0]; tq[1] = [math.cos(-0.5*ang), 0.0, 0.0, math.sin(-0.5*ang)]
        tp[2] = [+(R_roll + gap_half), 0.30, 0.0]; tq[2] = [math.cos(+0.5*ang), 0.0, 0.0, math.sin(+0.5*ang)]

    all_summaries.append(run_case(
        "roller_wringer", "Case 2: Counter-Rotating Twin Roller Extruder (55% Gap)",
        b2, bodies2, tet_mat2, phys2, solv2, 4.0, tgt2, device=device,
    ))

    # =========================================================================
    # CASE 3: LARGE-SCALE 24-BODY RIGID-SOFT HOPPER AVALANCHE
    # =========================================================================
    tet_mat3 = TetMaterial(density=500.0, young_modulus=55000.0, poisson_ratio=0.38, friction=0.80, lame_shift=True)
    phys3 = PhysicsConfig(dt=dt1, gravity=9.81, damping_rate=1.2, body_contact_radius=0.004, body_contact_stiffness=3800.0, cloth_contact_radius=0.002, cloth_contact_stiffness=1000.0, friction_eps=0.01)
    solv3 = SolverConfig(iterations=15, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.014, dat_gamma=0.85, filter_rings=2)
    b3 = UnifiedModelBuilder(device)
    # 4 Bunnies + 8 Elastic Cubes = 12 elastic bodies (~7,200V / ~24,000T)
    for i in range(4):
        ox = -0.10 if i % 2 == 0 else 0.10
        oz = -0.06 if i < 2 else 0.06
        v_i = bv * 0.85 + np.array([ox, 0.25 + (i // 2) * 0.18, oz], dtype=np.float32)
        b3.add_soft_tet(f"hop_bunny_{i}", torch.as_tensor(v_i, device=device), torch.as_tensor(bt, device=device), tet_mat3)
    for i in range(8):
        ox = ((i % 4) - 1.5) * 0.11
        oz = -0.07 if i < 4 else 0.07
        v_i = cv + np.array([ox, 0.08 + (i // 4) * 0.12, oz], dtype=np.float32)
        b3.add_soft_tet(f"hop_cube_{i}", torch.as_tensor(v_i, device=device), torch.as_tensor(ct, device=device), tet_mat3)
    bodies3 = [
        make_box_rigid_body("floor", (0.76, 0.04, 0.56), (0.0, -0.02, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_box_rigid_body("wall_l", (0.04, 0.60, 0.56), (-0.34, 0.28, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_box_rigid_body("wall_r", (0.04, 0.60, 0.56), (0.34, 0.28, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_box_rigid_body("wall_b", (0.76, 0.60, 0.04), (0.0, 0.28, -0.26), mass=1000.0, mode="static", subdivisions=2, device=device),
        make_box_rigid_body("wall_f", (0.76, 0.24, 0.04), (0.0, 0.10, 0.26), mass=1000.0, mode="static", subdivisions=2, device=device),
    ]
    dyn_sph3 = []
    # 12 dynamic 6-DOF rigid spheres & cubes raining down cleanly from above the elastic pile!
    for i in range(12):
        ox = ((i % 4) - 1.5) * 0.12
        oy = 0.62 + (i // 4) * 0.14
        oz = (((i // 2) % 2) - 0.5) * 0.12
        if i % 2 == 0:
            dyn_sph3.append((len(bodies3), 0.048))
            bodies3.append(make_sphere_rigid_body(f"dyn_ball_{i}", 0.048, (ox, oy, oz), mass=0.7, mode="dynamic", subdivisions=2, device=device))
        else:
            bodies3.append(make_box_rigid_body(f"dyn_cube_{i}", (0.085, 0.085, 0.085), (ox, oy, oz), mass=0.9, mode="dynamic", subdivisions=1, device=device))
    def tgt3(t, tp, tv, tq):
        pass

    all_summaries.append(run_case(
        "hopper_avalanche", "Case 3: 24-Body Rigid-Soft Avalanche (12 Soft + 12 Dynamic Rigid)",
        b3, bodies3, tet_mat3, phys3, solv3, 3.5, tgt3, dynamic_spheres_info=dyn_sph3, device=device,
    ))

    # =========================================================================
    # CASE 4: HIGH-SPEED RIGID CANNONBALL IMPACT (v=9.0 m/s -> 12-Cube Soft Tower)
    # =========================================================================
    tet_mat4 = TetMaterial(density=450.0, young_modulus=65000.0, poisson_ratio=0.36, friction=0.70, lame_shift=True)
    phys4 = PhysicsConfig(dt=dt1, gravity=9.81, damping_rate=0.6, body_contact_radius=0.004, body_contact_stiffness=5000.0, cloth_contact_radius=0.002, cloth_contact_stiffness=1000.0, friction_eps=0.01)
    solv4 = SolverConfig(iterations=18, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.012, dat_gamma=0.85, filter_rings=2)
    b4 = UnifiedModelBuilder(device)
    for layer in range(3):
        for ix in range(2):
            for iz in range(2):
                ox = 0.05 + ix * 0.098
                oy = 0.050 + layer * 0.095
                oz = (iz - 0.5) * 0.098
                v_i = cv + np.array([ox, oy, oz], dtype=np.float32)
                b4.add_soft_tet(f"tower_{layer}_{ix}_{iz}", torch.as_tensor(v_i, device=device), torch.as_tensor(ct, device=device), tet_mat4)
    ball4 = make_sphere_rigid_body("cannonball", 0.075, (-0.45, 0.16, 0.0), mass=2.5, mode="dynamic", subdivisions=2, device=device, gravity_scale=0.15)
    ball4.linear_velocity = torch.tensor([9.0, 0.0, 0.0], dtype=torch.float32, device=device)
    bodies4 = [
        make_box_rigid_body("floor", (1.60, 0.04, 0.80), (0.0, -0.02, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device),
        ball4,
    ]
    def tgt4(t, tp, tv, tq):
        pass

    all_summaries.append(run_case(
        "cannonball_impact", "Case 4: High-Speed Rigid Cannonball Impact (v=9.0 m/s)",
        b4, bodies4, tet_mat4, phys4, solv4, 2.5, tgt4, device=device,
    ))

    with open(OUT_DIR / "bench_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    print("\n=== ALL 4 SIGGRAPH BENCHMARKS COMPLETE ===", flush=True)
    for s in all_summaries:
        print(f"  {s['case']:18s} | {s['n_verts']:5d}V/{s['n_tets']:5d}T | {s['mean_fps']:6.1f} FPS | inv={s['peak_inverted_tet_pct']:5.2f}% (minJ={s['min_det_F']:+.3f}) | pen={s['peak_rigid_soft_pen_mm']:6.2f}mm | rb-rb={s['peak_rigid_rigid_pen_mm']:5.1f}mm")


if __name__ == "__main__":
    main()
