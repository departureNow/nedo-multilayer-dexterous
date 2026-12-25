"""20-second 5-Finger Articulated Dexterous Hand grasping an Elastic Stanford Bunny with NeDO."""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
from paths import NEDO_ROOT as NEDO_GITHUB_DIR
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NEDO_GITHUB_DIR))

from nedo.config import PhysicsConfig, SolverConfig, TetMaterial, resolve_device

from coupled_solver import RigidElasticSolver
from mesh_utils import build_bunny_tet_mesh
from rigid_body import (
    RigidBodySystem,
    RigidBodyTarget,
    make_box_rigid_body,
    make_capsule_rigid_body,
    quat_from_axis_angle,
)


def smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def smoothstep5_deriv(u: float, duration: float) -> float:
    if u <= 0.0 or u >= 1.0 or duration <= 0.0:
        return 0.0
    return (30.0 * u * u * (1.0 - u) * (1.0 - u)) / duration


def finger_link_pose(
    palm_y: float,
    z_center: float,
    x_f: float,
    side: float,
    z_knuckle: float,
    l1: float,
    l2: float,
    q1: float,
    q2: float,
    device: torch.device,
):
    """Forward kinematics for a 2-phalanx finger hanging from the palm."""
    # Knuckle at bottom of palm
    y_k = palm_y - 0.015
    z_k = z_center + side * z_knuckle

    # Proximal phalanx angle around +X: side * q1 curls inward toward z=0
    a1 = side * q1
    # Local -Y axis rotated by a1 around +X is (0, -cos(a1), -sin(a1))
    d1_y = -math.cos(a1)
    d1_z = -math.sin(a1)
    p1 = torch.tensor([x_f, y_k + 0.5 * l1 * d1_y, z_k + 0.5 * l1 * d1_z], dtype=torch.float32, device=device)
    q1_quat = quat_from_axis_angle((1.0, 0.0, 0.0), a1, device)

    # Distal phalanx starts at end of proximal phalanx
    y_j2 = y_k + l1 * d1_y
    z_j2 = z_k + l1 * d1_z
    a2 = side * (q1 + q2)
    d2_y = -math.cos(a2)
    d2_z = -math.sin(a2)
    p2 = torch.tensor([x_f, y_j2 + 0.5 * l2 * d2_y, z_j2 + 0.5 * l2 * d2_z], dtype=torch.float32, device=device)
    q2_quat = quat_from_axis_angle((1.0, 0.0, 0.0), a2, device)
    return p1, q1_quat, p2, q2_quat


def main():
    device = resolve_device()
    mesh_path = ROOT / "assets" / "bunny_tet.npz"
    if not mesh_path.exists():
        build_bunny_tet_mesh(out_path=mesh_path)

    data = np.load(mesh_path)
    verts_np = data["vertices"].astype(np.float32)
    tets_np = data["tets"].astype(np.int64)
    verts_np[:, 1] += 0.002

    rest = torch.as_tensor(verts_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)

    # 5-Finger Dexterous Hand layout centered over the bunny's torso (z_center = +0.016 m):
    # 4 fingers on +Z side (index, middle, ring, pinky) + 1 wide opposable thumb on -Z side
    palm_y_init = 0.232
    z_center = 0.016
    z_knuckle = 0.085
    fingers_spec = [
        # (name, x_offset, side, l1, l2, radius, scale_x, color_prox, color_dist)
        ("index",  -0.054, +1.0, 0.086, 0.078, 0.015, 1.0, "#475569", "#64748b"),
        ("middle", -0.018, +1.0, 0.088, 0.080, 0.015, 1.0, "#475569", "#64748b"),
        ("ring",   +0.018, +1.0, 0.088, 0.080, 0.015, 1.0, "#475569", "#64748b"),
        ("pinky",  +0.054, +1.0, 0.084, 0.076, 0.0145, 1.0, "#475569", "#64748b"),
        ("thumb",   0.000, -1.0, 0.088, 0.082, 0.017, 2.4, "#334155", "#475569"),
    ]

    q1_open, q2_open = -0.45, -0.22
    q1_close, q2_close = 0.08, 0.38

    ground = make_box_rigid_body(
        "ground",
        extents=(2.4, 0.20, 2.4),
        position=(0.0, -0.10, 0.0),
        mass=1000.0,
        mode="static",
        subdivisions=3,
        device=device,
        color="#d8dde4",
    )
    palm = make_box_rigid_body(
        "palm",
        extents=(0.155, 0.030, 0.180),
        position=(0.0, palm_y_init, z_center),
        mass=0.80,
        mode="pd_actuated",
        subdivisions=2,
        device=device,
        gravity_scale=0.0,
        kp_pos=6000.0,
        kd_pos=120.0,
        lock_rotation=True,
        color="#334155",
    )

    bodies = [ground, palm]
    for name, x_f, side, l1, l2, rad, sx, c1, c2 in fingers_spec:
        p1, q1_q, p2, q2_q = finger_link_pose(palm_y_init, z_center, x_f, side, z_knuckle, l1, l2, q1_open, q2_open, device)
        prox = make_capsule_rigid_body(
            f"{name}_prox",
            length=l1 - 0.012,
            radius=rad,
            position=tuple(p1.tolist()),
            scale_xyz=(sx, 1.0, 1.0),
            mass=0.18,
            mode="pd_actuated",
            device=device,
            gravity_scale=0.0,
            kp_pos=3800.0,
            kd_pos=80.0,
            kp_rot=50.0,
            kd_rot=2.2,
            angular_damping=2.0,
            color=c1,
        )
        prox.quaternion = q1_q
        dist = make_capsule_rigid_body(
            f"{name}_dist",
            length=l2 - 0.012,
            radius=rad * 0.96,
            position=tuple(p2.tolist()),
            scale_xyz=(sx, 1.0, 1.0),
            mass=0.16,
            mode="pd_actuated",
            device=device,
            gravity_scale=0.0,
            kp_pos=3800.0,
            kd_pos=80.0,
            kp_rot=50.0,
            kd_rot=2.2,
            angular_damping=2.0,
            color=c2,
        )
        dist.quaternion = q2_q
        bodies.extend([prox, dist])

    rigid_system = RigidBodySystem(bodies)

    # 20.0-second schedule with a full 10-second static mid-air hold
    t_settle = 1.2
    t_grasp_end = 3.2
    t_lift_end = 5.5
    t_hold_end = 15.5   # 10.0 seconds of pure static hold!
    t_release_end = 17.0
    t_total = 20.0
    lift_height = 0.24

    def target_fn(t: float) -> dict[str, RigidBodyTarget]:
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
            dy = lift_height * smoothstep5(u)
            vy = lift_height * smoothstep5_deriv(u, t_lift_end - t_grasp_end)
        else:
            dy, vy = lift_height, 0.0

        palm_y = palm_y_init + dy
        q1 = q1_open + alpha * (q1_close - q1_open)
        q2 = q2_open + alpha * (q2_close - q2_open)

        tgts = {
            "palm": RigidBodyTarget(
                position=torch.tensor([0.0, palm_y, z_center], device=device),
                linear_velocity=torch.tensor([0.0, vy, 0.0], device=device),
            )
        }
        for name, x_f, side, l1, l2, *_ in fingers_spec:
            p1, q1_q, p2, q2_q = finger_link_pose(palm_y, z_center, x_f, side, z_knuckle, l1, l2, q1, q2, device)
            tgts[f"{name}_prox"] = RigidBodyTarget(
                position=p1,
                linear_velocity=torch.tensor([0.0, vy, 0.0], device=device),
                quaternion=q1_q,
            )
            tgts[f"{name}_dist"] = RigidBodyTarget(
                position=p2,
                linear_velocity=torch.tensor([0.0, vy, 0.0], device=device),
                quaternion=q2_q,
            )
        return tgts

    tet_material = TetMaterial(
        density=500.0,
        young_modulus=240000.0,
        poisson_ratio=0.40,
        friction=0.95,
        lame_shift=True,
    )
    physics_config = PhysicsConfig(
        dt=1.0 / 300.0,
        gravity=9.81,
        damping_rate=1.2,
        body_contact_radius=0.003,
        body_contact_stiffness=2600.0,
        cloth_contact_radius=0.002,
        cloth_contact_stiffness=1000.0,
        friction_eps=0.01,
    )
    solver_config = SolverConfig(
        iterations=15,
        cuda_graph=True,
        reuse_contacts=True,
        dat=True,
        query_radius=0.006,
        dat_gamma=0.85,
        rest_exclusion_radius=0.0025,
        filter_rings=2,
    )

    coupled = RigidElasticSolver(
        rest,
        tets,
        rigid_system,
        tet_material=tet_material,
        physics_config=physics_config,
        solver_config=solver_config,
    )

    dt = physics_config.dt
    total_steps = int(round(t_total / dt))  # 6000 steps
    save_stride = 10  # 30 fps output -> 601 frames for 20s
    diag_stride = 30  # 10 Hz diagnostics

    out_dir = ROOT / "outputs" / "dexterous_hand_20s"
    out_dir.mkdir(parents=True, exist_ok=True)

    hand_verts = sum(len(b.local_vertices) for b in rigid_system.bodies[1:])
    hand_faces = sum(len(b.faces) for b in rigid_system.bodies[1:])
    print(
        f"Dexterous Hand 20s | Bunny: {len(verts_np)} verts, {len(tets_np)} tets, {len(coupled.orig_surface_faces)} surf faces | "
        f"Hand: {len(rigid_system.bodies)-1} rigid links, {hand_verts} verts, {hand_faces} faces",
        flush=True,
    )

    saved_elastic = [coupled.ordered_elastic_positions().cpu().numpy()]
    saved_body = [coupled.body_positions.cpu().numpy()]
    saved_times = [0.0]
    history = []

    t_wall_start = time.perf_counter()
    for step_idx in range(1, total_steps + 1):
        t = (step_idx - 1) * dt
        do_diag = (step_idx % diag_stride == 0) or (step_idx == total_steps)
        info = coupled.step(t, target_fn, compute_diagnostics=do_diag)

        if step_idx % save_stride == 0 or step_idx == total_steps:
            saved_elastic.append(coupled.ordered_elastic_positions().cpu().numpy())
            saved_body.append(coupled.body_positions.cpu().numpy())
            saved_times.append(step_idx * dt)

        if do_diag:
            # Sum normal forces on 4 fingers (indices 2..9) and thumb (indices 10..11)
            fn_fingers = sum(info["normal_forces"][2:10])
            fn_thumb = sum(info["normal_forces"][10:12])
            fy_fric_total = -sum(info["friction_forces"][i][1] for i in range(2, 12))
            row = {
                "step": step_idx,
                "time": round(step_idx * dt, 3),
                "step_ms": round(info["step_ms"], 2),
                "min_det_F": round(info["min_det_F"], 4),
                "max_pen_mm": round(info["max_pen_mm"], 3),
                "bunny_com_y": round(info["bunny_com"][1], 4),
                "bunny_y_min": round(info["bunny_y_min"], 4),
                "palm_y": round(info["body_centers"][1][1], 4),
                "fn_fingers_N": round(fn_fingers, 2),
                "fn_thumb_N": round(fn_thumb, 2),
                "fy_fric_total_N": round(fy_fric_total, 2),
            }
            history.append(row)
            if step_idx % 300 == 0 or step_idx == total_steps:
                print(
                    f"t={row['time']:5.2f}s | com_y={row['bunny_com_y']:.3f}m y_min={row['bunny_y_min']:.3f}m | "
                    f"Fn(4f={row['fn_fingers_N']:5.1f}, thumb={row['fn_thumb_N']:5.1f})N "
                    f"Fy_up={row['fy_fric_total_N']:+5.1f}N | minDet={row['min_det_F']:.3f} | "
                    f"pen={row['max_pen_mm']:.2f}mm | {row['step_ms']:.1f}ms",
                    flush=True,
                )

    wall_s = time.perf_counter() - t_wall_start
    ms_per_step = wall_s * 1000.0 / total_steps
    sim_hz = 1000.0 / ms_per_step
    print(f"Done {total_steps} steps (20.0s) in {wall_s:.2f}s ({ms_per_step:.2f} ms/step, {sim_hz:.1f} Hz)", flush=True)

    body_face_comp = np.concatenate([
        np.full(len(b.faces), idx, dtype=np.int64) for idx, b in enumerate(rigid_system.bodies)
    ])
    np.savez(
        out_dir / "rollout.npz",
        positions=np.stack(saved_elastic, axis=0),
        body_positions=np.stack(saved_body, axis=0),
        faces=coupled.orig_surface_faces.cpu().numpy(),
        body_faces=rigid_system.faces.cpu().numpy(),
        body_face_component_id=body_face_comp,
        times=np.asarray(saved_times, dtype=np.float32),
        dt=np.float32(dt * save_stride),
    )

    hold_rows = [r for r in history if t_lift_end <= r["time"] <= t_hold_end]
    hold_drift_mm = (max(r["bunny_com_y"] for r in hold_rows) - min(r["bunny_com_y"] for r in hold_rows)) * 1000.0

    summary = {
        "scene": "5-Finger Dexterous Hand Grasp (20s)",
        "total_steps": total_steps,
        "dt": dt,
        "sim_duration_s": t_total,
        "wall_seconds": round(wall_s, 3),
        "ms_per_step": round(ms_per_step, 3),
        "sim_hz": round(sim_hz, 1),
        "render_fps": round(1.0 / (dt * save_stride), 1),
        "mesh_scale": {
            "elastic_verts": len(verts_np),
            "elastic_tets": len(tets_np),
            "elastic_surface_faces": int(len(coupled.orig_surface_faces)),
            "rigid_bodies_count": len(rigid_system.bodies),
            "hand_links_count": len(rigid_system.bodies) - 1,
            "hand_verts": hand_verts,
            "hand_faces": hand_faces,
            "total_rigid_verts": rigid_system.total_vertices,
            "total_rigid_faces": int(len(rigid_system.faces)),
        },
        "bunny_mass_kg": round(float(coupled.model.vertex_mass.sum().item()), 4),
        "body_names": [b.name for b in rigid_system.bodies],
        "body_colors": [b.color for b in rigid_system.bodies],
        "phases": {
            "settle_end": t_settle,
            "grasp_end": t_grasp_end,
            "lift_end": t_lift_end,
            "hold_end": t_hold_end,
            "release_end": t_release_end,
            "total": t_total,
        },
        "hold_10s_drift_mm": round(hold_drift_mm, 2),
        "peak_bunny_com_y": max(r["bunny_com_y"] for r in history),
        "peak_bunny_y_min": max(r["bunny_y_min"] for r in history),
        "min_det_F_grasp_hold": min(r["min_det_F"] for r in history if r["time"] <= t_hold_end),
        "min_det_F_overall": min(r["min_det_F"] for r in history),
        "max_pen_mm_overall": max(r["max_pen_mm"] for r in history),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved dexterous_hand_20s rollout & summary (10s hold drift = {hold_drift_mm:.2f} mm)", flush=True)


if __name__ == "__main__":
    main()
