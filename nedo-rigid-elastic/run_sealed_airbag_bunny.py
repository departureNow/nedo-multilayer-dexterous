"""Sealed Air-Filled Transparent Retail Packaging Bag + Elastic Stanford Bunny + 5-Finger Dexterous Hand.
Features:
- Watertight sealed pillow-style transparent packaging bag with trapped ideal-gas internal air pressure P(V).
- Elastic Bunny + Sealed Air Bag solved together inside ONE CUDA-Graphed NeDO GNN + ONE DAT.
- 5-Finger Articulated Dexterous Hand (11 rigid links) as exact 6-DOF implicit PD rigid bodies.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image
import pyvista as pv
import torch
import trimesh

ROOT = Path(__file__).resolve().parent
from paths import NEDO_ROOT as NEDO_GITHUB_DIR
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NEDO_GITHUB_DIR))

from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial, resolve_device

from mesh_utils import build_bunny_tet_mesh
from rigid_body import (
    RigidBodySystem,
    RigidBodyTarget,
    make_box_rigid_body,
    make_capsule_rigid_body,
    quat_from_axis_angle,
)
from unified_nedo import UnifiedModelBuilder, UnifiedNeDOSolver


def smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def smoothstep5_deriv(u: float, duration: float) -> float:
    if u <= 0.0 or u >= 1.0 or duration <= 0.0:
        return 0.0
    return (30.0 * u * u * (1.0 - u) * (1.0 - u)) / duration


def make_sealed_pillow_bag(
    hx: float,
    hz: float,
    y_bot: float,
    y_top: float,
    z_center: float,
    subdivisions: int = 4,
    device: torch.device = torch.device("cuda"),
):
    """Create a watertight, outward-wound sealed retail pillow pouch mesh."""
    lx, ly, lz = 2.0 * hx, y_top - y_bot, 2.0 * hz
    box = trimesh.creation.box(extents=[lx, ly, lz])
    for _ in range(subdivisions):
        box = box.subdivide()
    v = np.asarray(box.vertices, dtype=np.float64)
    f = np.asarray(box.faces, dtype=np.int64)

    # Subtle retail pillow-pouch silhouette: slight inward pinch at the very top heat-seal seam
    y_norm = (v[:, 1] + 0.5 * ly) / ly  # 0 at bottom, 1 at top
    # Gentle pillow bulge in the middle, slight crimp near the top seal
    bulge = 1.0 + 0.04 * np.sin(math.pi * y_norm)
    taper_z = np.where(y_norm > 0.80, 1.0 - 0.18 * ((y_norm - 0.80) / 0.20) ** 2, 1.0)
    v[:, 0] *= bulge
    v[:, 2] *= bulge * taper_z
    v[:, 1] += y_bot + 0.5 * ly
    v[:, 2] += z_center

    # Verify outward winding (signed volume > 0)
    tri = v[f]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    if vol < 0.0:
        f = f[:, [0, 2, 1]]
        vol = -vol

    return (
        torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=device),
        torch.as_tensor(np.ascontiguousarray(f), dtype=torch.long, device=device),
        float(vol),
    )


def finger_link_pose(palm_y, z_center, x_f, side, z_knuckle, l1, l2, q1, q2, device):
    y_k = palm_y - 0.015
    z_k = z_center + side * z_knuckle
    a1 = side * q1
    d1_y, d1_z = -math.cos(a1), -math.sin(a1)
    p1 = torch.tensor([x_f, y_k + 0.5 * l1 * d1_y, z_k + 0.5 * l1 * d1_z], dtype=torch.float32, device=device)
    q1_q = quat_from_axis_angle((1.0, 0.0, 0.0), a1, device)
    y_j2, z_j2 = y_k + l1 * d1_y, z_k + l1 * d1_z
    a2 = side * (q1 + q2)
    d2_y, d2_z = -math.cos(a2), -math.sin(a2)
    p2 = torch.tensor([x_f, y_j2 + 0.5 * l2 * d2_y, z_j2 + 0.5 * l2 * d2_z], dtype=torch.float32, device=device)
    q2_q = quat_from_axis_angle((1.0, 0.0, 0.0), a2, device)
    return p1, q1_q, p2, q2_q


def phase_label(t: float) -> str:
    if t < 1.0:
        return "Phase 1: Air-Filled Bag Inflates & Settles"
    if t < 2.8:
        return "Phase 2: 5-Finger Grasp (Air Compresses & Bulges)"
    if t < 4.8:
        return "Phase 3: Lift Sealed Bagged Bunny"
    if t < 7.8:
        return "Phase 4: Steady Mid-Air Hold"
    if t < 8.8:
        return "Phase 5: Release"
    return "Phase 6: Air-Cushioned Drop & Bounce"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-air", action="store_true", help="Disable internal air pressure (deflated sealed bag)")
    args = parser.parse_args()
    no_air = args.no_air

    device = resolve_device()
    mesh_path = ROOT / "assets" / "bunny_tet.npz"
    if not mesh_path.exists():
        build_bunny_tet_mesh(out_path=mesh_path)

    data = np.load(mesh_path)
    bunny_v = data["vertices"].astype(np.float32)
    bunny_t = data["tets"].astype(np.int64)
    bunny_v[:, 1] += 0.015  # 11 mm above sealed bag floor y=0.004
    bunny_rest = torch.as_tensor(bunny_v, dtype=torch.float32, device=device)
    bunny_tets = torch.as_tensor(bunny_t, dtype=torch.long, device=device)
    z_center = 0.016

    # Bunny rest volume (~0.002177 m^3)
    e1 = bunny_v[bunny_t[:, 1]] - bunny_v[bunny_t[:, 0]]
    e2 = bunny_v[bunny_t[:, 2]] - bunny_v[bunny_t[:, 0]]
    e3 = bunny_v[bunny_t[:, 3]] - bunny_v[bunny_t[:, 0]]
    bunny_vol = float(np.einsum("ij,ij->i", e1, np.cross(e2, e3)).sum() / 6.0)

    # Ultra-soft thin PE film (collapses limply without air, puffs cleanly when air-filled!)
    bag_mat = Material(
        density=0.18,
        tri_ke=18.0,
        tri_ka=32.0,
        edge_ke=2e-5,
        friction=0.92,
        cloth_friction=0.60,
    )
    tet_mat = TetMaterial(
        density=500.0,
        young_modulus=240000.0,
        poisson_ratio=0.40,
        friction=0.90,
        lame_shift=True,
    )

    builder = UnifiedModelBuilder(device)
    sl_bunny = builder.add_soft_tet("elastic_bunny", bunny_rest, bunny_tets, tet_mat, color="#e07a5f")

    bag_v, bag_f, bag_init_vol = make_sealed_pillow_bag(
        hx=0.132, hz=0.095, y_bot=0.004, y_top=0.252, z_center=z_center, subdivisions=4, device=device
    )
    sl_bag = builder.add_cloth("sealed_air_bag", bag_v, bag_f, bag_mat, color="#bae6fd")

    physics_cfg = PhysicsConfig(
        dt=1.0 / 300.0,
        gravity=9.81,
        damping_rate=1.6,
        body_contact_radius=0.003,
        body_contact_stiffness=2500.0,
        cloth_contact_radius=0.003,
        cloth_contact_stiffness=1600.0,
        friction_eps=0.01,
    )
    solver_cfg = SolverConfig(
        iterations=15,
        cuda_graph=True,
        reuse_contacts=True,
        dat=True,
        query_radius=0.008,
        dat_gamma=0.85,
        filter_rings=2,
    )
    model = builder.build(bag_mat, tet_mat, physics_cfg, filter_rings=solver_cfg.filter_rings)

    # Exact 6-DOF Implicit-PD Rigid 5-Finger Dexterous Hand + Static Ground
    palm_y_init = 0.282
    z_knuckle = 0.106
    q1_open, q2_open = -0.35, -0.18
    q1_close, q2_close = 0.15, 0.48

    fingers_spec = [
        ("index",  -0.056, +1.0, 0.106, 0.090, 0.0155, 1.0, "#475569", "#64748b"),
        ("middle", -0.019, +1.0, 0.108, 0.092, 0.0155, 1.0, "#475569", "#64748b"),
        ("ring",   +0.019, +1.0, 0.108, 0.092, 0.0155, 1.0, "#475569", "#64748b"),
        ("pinky",  +0.056, +1.0, 0.104, 0.088, 0.0150, 1.0, "#475569", "#64748b"),
        ("thumb",   0.000, -1.0, 0.108, 0.092, 0.0175, 2.5, "#334155", "#475569"),
    ]

    ground = make_box_rigid_body(
        "ground", (2.4, 0.20, 2.4), (0.0, -0.10, 0.0),
        mass=1000.0, mode="static", subdivisions=3, device=device, color="#d8dde4",
    )
    palm = make_box_rigid_body(
        "palm", (0.165, 0.030, 0.222), (0.0, palm_y_init, z_center),
        mass=0.80, mode="pd_actuated", subdivisions=2, device=device,
        gravity_scale=0.0, kp_pos=6000.0, kd_pos=120.0, lock_rotation=True, color="#334155",
    )
    bodies = [ground, palm]
    for name, x_f, side, l1, l2, rad, sx, c1, c2 in fingers_spec:
        p1, q1_q, p2, q2_q = finger_link_pose(palm_y_init, z_center, x_f, side, z_knuckle, l1, l2, q1_open, q2_open, device)
        prox = make_capsule_rigid_body(
            f"{name}_prox", l1 - 0.012, rad, tuple(p1.tolist()), scale_xyz=(sx, 1.0, 1.0),
            mass=0.20, mode="pd_actuated", device=device, gravity_scale=0.0,
            kp_pos=4200.0, kd_pos=85.0, kp_rot=55.0, kd_rot=2.5, color=c1,
        )
        prox.quaternion = q1_q
        dist = make_capsule_rigid_body(
            f"{name}_dist", l2 - 0.012, rad * 0.96, tuple(p2.tolist()), scale_xyz=(sx, 1.0, 1.0),
            mass=0.18, mode="pd_actuated", device=device, gravity_scale=0.0,
            kp_pos=4200.0, kd_pos=85.0, kp_rot=55.0, kd_rot=2.5, color=c2,
        )
        dist.quaternion = q2_q
        bodies.extend([prox, dist])

    rigid_system = RigidBodySystem(bodies)
    init_body_verts = rigid_system.world_vertices()
    solver = UnifiedNeDOSolver(model, init_body_verts, rigid_system.faces, solver_config=solver_cfg)
    rigid_system.build_component_map(solver.body_query)

    # Enable trapped ideal-gas air pressure inside the sealed bag (or 0 Pa if --no-air)!
    bag_faces_global = bag_f + sl_bag.start
    v_bag0 = solver.enable_sealed_air_bag(
        bag_faces_global,
        solid_volume=bunny_vol,
        fill_ratio=1.00 if no_air else 1.12,
        air_stiffness=0.0 if no_air else 260.0,
    )
    print(
        f"Sealed Bag ({'NO AIR' if no_air else 'AIR-FILLED'}) | Bunny: {len(bunny_v)}V/{len(bunny_t)}T | "
        f"Sealed Bag: {len(bag_v)}V/{len(bag_f)}F (V_total={v_bag0*1000:.2f}L)",
        flush=True,
    )

    t_settle, t_grasp_end, t_lift_end, t_hold_end, t_release_end, t_total = 1.0, 2.8, 4.8, 7.8, 8.8, 10.0
    lift_h = 0.24

    # Pre-allocated packed target staging buffers (zero per-step Python tensor allocations!)
    nb = len(bodies)
    tgt_pos_np = np.zeros((nb, 3), dtype=np.float32)
    tgt_vel_np = np.zeros((nb, 3), dtype=np.float32)
    tgt_quat_np = np.zeros((nb, 4), dtype=np.float32)
    tgt_quat_np[:, 0] = 1.0
    has_pos_t = torch.zeros(nb, dtype=torch.int32, device=device)
    has_pos_t[1:] = 1
    has_quat_t = torch.zeros(nb, dtype=torch.int32, device=device)
    has_quat_t[2:] = 1
    tgt_pos_g = torch.zeros((nb, 3), dtype=torch.float32, device=device)
    tgt_vel_g = torch.zeros((nb, 3), dtype=torch.float32, device=device)
    tgt_quat_g = torch.zeros((nb, 4), dtype=torch.float32, device=device)
    tgt_quat_g[:, 0] = 1.0

    def fill_packed_targets(t: float):
        if t < t_settle:
            alpha = 0.0
        elif t < t_grasp_end:
            alpha = smoothstep5((t - t_settle) / (t_grasp_end - t_settle))
        elif t < t_hold_end:
            alpha = 1.0
        elif t < t_release_end:
            alpha = 1.0 - smoothstep5((t - t_hold_end) / (t_release_end - t_hold_end))
        else:
            alpha = 0.0

        if t < t_grasp_end:
            dy, vy = 0.0, 0.0
        elif t < t_lift_end:
            u = (t - t_grasp_end) / (t_lift_end - t_grasp_end)
            dy = lift_h * smoothstep5(u)
            vy = lift_h * smoothstep5_deriv(u, t_lift_end - t_grasp_end)
        else:
            dy, vy = lift_h, 0.0

        palm_y = palm_y_init + dy
        q1 = q1_open + alpha * (q1_close - q1_open)
        q2 = q2_open + alpha * (q2_close - q2_open)

        tgt_pos_np[1] = (0.0, palm_y, z_center)
        tgt_vel_np[1:] = (0.0, vy, 0.0)
        y_k = palm_y - 0.015
        for f_idx, (_name, x_f, side, l1, l2, *_) in enumerate(fingers_spec):
            z_k = z_center + side * z_knuckle
            a1 = side * q1
            d1_y, d1_z = -math.cos(a1), -math.sin(a1)
            b1 = 2 + 2 * f_idx
            tgt_pos_np[b1] = (x_f, y_k + 0.5 * l1 * d1_y, z_k + 0.5 * l1 * d1_z)
            tgt_quat_np[b1] = (math.cos(0.5 * a1), math.sin(0.5 * a1), 0.0, 0.0)
            y_j2, z_j2 = y_k + l1 * d1_y, z_k + l1 * d1_z
            a2 = side * (q1 + q2)
            d2_y, d2_z = -math.cos(a2), -math.sin(a2)
            b2 = b1 + 1
            tgt_pos_np[b2] = (x_f, y_j2 + 0.5 * l2 * d2_y, z_j2 + 0.5 * l2 * d2_z)
            tgt_quat_np[b2] = (math.cos(0.5 * a2), math.sin(0.5 * a2), 0.0, 0.0)

        tgt_pos_g.copy_(torch.from_numpy(tgt_pos_np), non_blocking=True)
        tgt_vel_g.copy_(torch.from_numpy(tgt_vel_np), non_blocking=True)
        tgt_quat_g.copy_(torch.from_numpy(tgt_quat_np), non_blocking=True)

    dt = physics_cfg.dt
    total_steps = int(round(t_total / dt))
    save_stride = 10  # 30 fps -> 301 frames

    out_dir = ROOT / "outputs" / ("sealed_deflated_bunny" if no_air else "sealed_airbag_bunny")
    out_dir.mkdir(parents=True, exist_ok=True)

    hand_verts = sum(len(b.local_vertices) for b in rigid_system.bodies[1:])
    hand_faces = sum(len(b.faces) for b in rigid_system.bodies[1:])

    last_forces = torch.zeros((len(bodies), 3), dtype=torch.float32, device=device)
    last_torques = torch.zeros((len(bodies), 3), dtype=torch.float32, device=device)
    body_pos = init_body_verts

    saved_def = [solver.state.positions.cpu().numpy()]
    saved_body = [body_pos.cpu().numpy()]
    saved_times = [0.0]
    saved_pressures = [0.0]
    history = []

    t_wall0 = time.perf_counter()
    for step_idx in range(1, total_steps + 1):
        t = (step_idx - 1) * dt
        body_curr = body_pos
        fill_packed_targets(t + dt)
        rigid_system.step_packed(
            dt, physics_cfg.gravity, tgt_pos_g, tgt_vel_g, tgt_quat_g, has_pos_t, has_quat_t, last_forces, last_torques
        )
        body_next = rigid_system.world_vertices()

        x_prev = solver.state.positions.clone()
        info = solver.step(t, body_current=body_curr, body_next=body_next)
        body_pos = body_next

        react = rigid_system.compute_contact_reactions(
            solver.state.positions, x_prev, solver.state.body_contact, physics_cfg, bag_mat.friction
        )
        last_forces = 0.5 * react["forces"] + 0.5 * last_forces
        last_torques = 0.5 * react["torques"] + 0.5 * last_torques

        do_save = (step_idx % save_stride == 0 or step_idx == total_steps)
        do_diag = (step_idx % 60 == 0 or step_idx == total_steps)
        if do_save or do_diag:
            if no_air:
                v_air = max(v_bag0 - bunny_vol, 1e-6)
                p_air_pa = 0.0
            else:
                v_cur = float(solver._air_vol_buf[0].item())
                v_air = max(v_cur - bunny_vol, 1e-6)
                p_air_pa = -solver._air_stiffness * (v_air - solver._air_rest_vol) / solver._air_rest_vol

        if do_save:
            saved_def.append(solver.state.positions.cpu().numpy())
            saved_body.append(body_pos.cpu().numpy())
            saved_times.append(step_idx * dt)
            saved_pressures.append(p_air_pa)

        if do_diag:
            pos = solver.state.positions
            fn_hand = float(react["normal_force_mag"][2:].sum().item())
            row = {
                "step": step_idx,
                "time": round(step_idx * dt, 3),
                "step_ms": round(info["step_ms"], 2),
                "bunny_com_y": round(float(pos[sl_bunny, 1].mean().item()), 4),
                "bunny_y_min": round(float(pos[sl_bunny, 1].min().item()), 4),
                "bag_y_min": round(float(pos[sl_bag, 1].min().item()), 4),
                "air_vol_L": round(v_air * 1000.0, 3),
                "air_pressure_Pa": round(p_air_pa, 1),
                "fn_hand_N": round(fn_hand, 1),
            }
            history.append(row)
            if step_idx % 300 == 0 or step_idx == total_steps:
                print(
                    f"t={row['time']:4.2f}s | bunny_y={row['bunny_com_y']:.3f}m (min={row['bunny_y_min']:.3f}) | "
                    f"bag_min={row['bag_y_min']:.3f}m | V_air={row['air_vol_L']:.2f}L P_air={row['air_pressure_Pa']:+5.1f}Pa | "
                    f"Fn={row['fn_hand_N']:5.1f}N | {row['step_ms']:.2f}ms",
                    flush=True,
                )

    wall_s = time.perf_counter() - t_wall0
    ms_per_step = wall_s * 1000.0 / total_steps
    sim_hz = 1000.0 / ms_per_step
    hold_rows = [r for r in history if t_lift_end <= r["time"] <= t_hold_end]
    hold_drift_mm = (max(r["bunny_com_y"] for r in hold_rows) - min(r["bunny_com_y"] for r in hold_rows)) * 1000.0
    print(f"Done {total_steps} steps (10.0s) in {wall_s:.2f}s ({ms_per_step:.2f} ms/step, {sim_hz:.1f} Hz) | hold drift={hold_drift_mm:.2f}mm", flush=True)

    def_arr = np.stack(saved_def, axis=0)
    body_arr = np.stack(saved_body, axis=0)
    times_arr = np.asarray(saved_times, dtype=np.float32)
    press_arr = np.asarray(saved_pressures, dtype=np.float32)
    fps = 1.0 / (dt * save_stride)
    body_face_comp = np.concatenate([np.full(len(b.faces), i, dtype=np.int64) for i, b in enumerate(bodies)])

    np.savez(
        out_dir / "rollout.npz",
        positions=def_arr,
        body_positions=body_arr,
        faces=model.faces.cpu().numpy(),
        face_component_id=model.face_component_id,
        body_faces=rigid_system.faces.cpu().numpy(),
        body_face_component_id=body_face_comp,
        times=times_arr,
        air_pressures=press_arr,
        dt=np.float32(dt * save_stride),
    )

    summary = {
        "scene": "Sealed Air-Filled Retail Bag + Elastic Bunny + 5-Finger Hand (10s)",
        "total_steps": total_steps,
        "dt": dt,
        "sim_duration_s": t_total,
        "wall_seconds": round(wall_s, 3),
        "ms_per_step": round(ms_per_step, 3),
        "sim_hz": round(sim_hz, 1),
        "render_fps": round(fps, 1),
        "mesh_scale": {
            "nedo_gnn_verts": len(model.rest),
            "bunny_verts": len(bunny_v),
            "bunny_tets": len(bunny_t),
            "sealed_bag_verts": len(bag_v),
            "sealed_bag_faces": len(bag_f),
            "hand_links": 11,
            "hand_verts": hand_verts,
            "hand_faces": hand_faces,
        },
        "hold_drift_mm": round(hold_drift_mm, 2),
        "peak_air_pressure_Pa": max(r["air_pressure_Pa"] for r in history),
        "peak_bunny_com_y": max(r["bunny_com_y"] for r in history),
        "peak_bunny_y_min": max(r["bunny_y_min"] for r in history),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # Render 1280x720 @ 30fps with transparent glossy air-filled pouch!
    width, height = 1280, 720
    plotter = pv.Plotter(window_size=(width, height), off_screen=True)
    plotter.set_background("#f8fafc", top="#e2e8f0")
    plotter.enable_anti_aliasing("ssaa")
    plotter.enable_depth_peeling(number_of_peels=6)

    body_faces_np = rigid_system.faces.cpu().numpy()
    b_items = []
    for cid in np.unique(body_face_comp):
        cf = body_faces_np[body_face_comp == cid]
        ids, loc = np.unique(cf, return_inverse=True)
        cells = np.column_stack([np.full(len(cf), 3), loc.reshape(-1, 3)]).ravel()
        m = pv.PolyData(body_arr[0, ids], cells)
        m.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        is_g = int(cid) == 0
        actor = plotter.add_mesh(
            m, color=bodies[int(cid)].color, smooth_shading=(not is_g),
            ambient=0.45 if is_g else 0.30, specular=0.05 if is_g else 0.35,
        )
        actor.prop.interpolation = "phong"
        b_items.append((m, ids))

    faces_np = model.faces.cpu().numpy()
    bf_0 = faces_np[model.face_component_id == 0]
    b0_ids, b0_loc = np.unique(bf_0, return_inverse=True)
    b0_cells = np.column_stack([np.full(len(bf_0), 3), b0_loc.reshape(-1, 3)]).ravel()
    bunny_m = pv.PolyData(def_arr[0, b0_ids], b0_cells)
    bunny_m.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
    ba = plotter.add_mesh(bunny_m, color="#e07a5f", smooth_shading=True, ambient=0.32, diffuse=0.72, specular=0.22)
    ba.prop.interpolation = "phong"

    bf_1 = faces_np[model.face_component_id == 1]
    b1_ids, b1_loc = np.unique(bf_1, return_inverse=True)
    b1_cells = np.column_stack([np.full(len(bf_1), 3), b1_loc.reshape(-1, 3)]).ravel()
    bag_m = pv.PolyData(def_arr[0, b1_ids], b1_cells)
    bag_m.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
    bag_a = plotter.add_mesh(
        bag_m, color="#bae6fd", opacity=0.34, smooth_shading=True,
        ambient=0.25, diffuse=0.45, specular=0.90, specular_power=70.0,
        show_edges=True, edge_color="#7dd3fc", line_width=0.35,
    )
    bag_a.prop.interpolation = "phong"

    center = np.array([0.0, 0.24, 0.016])
    plotter.camera_position = [center + np.array([0.86, 0.28, 0.58]), center, (0.0, 1.0, 0.0)]
    plotter.camera.view_angle = 36.0

    key_times = [0.6, 2.6, 4.8, 7.4, 9.6]
    key_indices = [int(np.argmin(np.abs(times_arr - kt))) for kt in key_times]
    key_frames = {}

    tag = "NO AIR (Deflated)" if no_air else "AIR-FILLED"
    meta_line = (
        f"NeDO GNN ({len(model.rest):,}V): Bunny {len(bunny_v):,}V/{len(bunny_t):,}T + "
        f"Sealed Bag {len(bag_v):,}V/{len(bag_f):,}F + 6-DOF Hand 11 links | "
        f"Sim: {sim_hz:.1f} Hz ({ms_per_step:.1f} ms/step) | Video: {fps:.0f} fps"
    )
    video_path = out_dir / ("sealed_deflated_bunny.mp4" if no_air else "sealed_airbag_bunny.mp4")
    proc = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.2f}",
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(video_path),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for idx in range(len(def_arr)):
            for m, ids in b_items:
                m.points = body_arr[idx, ids]
                m.clear_point_data()
                m.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            bunny_m.points = def_arr[idx, b0_ids]
            bunny_m.clear_point_data()
            bunny_m.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            bag_m.points = def_arr[idx, b1_ids]
            bag_m.clear_point_data()
            bag_m.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            t = float(times_arr[idx])
            p_pa = float(press_arr[idx])
            plotter.add_text(
                f"Sealed Bag [{tag}] | t = {t:4.2f} s | P_air = {p_pa:+5.1f} Pa | {phase_label(t)}\n{meta_line}",
                position="upper_left", font_size=10, color="#0f172a", name="hud",
            )
            plotter.render()
            frame = np.ascontiguousarray(plotter.screenshot(return_img=True)[:, :, :3])
            proc.stdin.write(frame.tobytes())
            if idx in key_indices:
                key_frames[idx] = frame.copy()
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        plotter.close()

    tw, th = 512, 288
    thumbs = [Image.fromarray(key_frames[idx]).resize((tw, th), Image.Resampling.LANCZOS) for idx in key_indices]
    strip = Image.new("RGB", (tw * len(thumbs), th), (255, 255, 255))
    for i, im in enumerate(thumbs):
        strip.paste(im, (i * tw, 0))
    strip.save(out_dir / "keyframes.png")
    print(f"Rendered {video_path} ({len(def_arr)} frames @ {fps:.1f} fps) & keyframes.png", flush=True)


if __name__ == "__main__":
    main()
