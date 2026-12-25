"""Run a two-way coupled Rigid-Gripper + NeDO Elastic-Bunny grasping simulation."""
import json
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
from rigid_body import RigidBodySystem, RigidBodyTarget, make_box_rigid_body


def smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def smoothstep5_deriv(u: float, duration: float) -> float:
    if u <= 0.0 or u >= 1.0 or duration <= 0.0:
        return 0.0
    return (30.0 * u * u * (1.0 - u) * (1.0 - u)) / duration


def main():
    device = resolve_device()
    mesh_path = ROOT / "assets" / "bunny_tet.npz"
    if not mesh_path.exists():
        build_bunny_tet_mesh(out_path=mesh_path)

    data = np.load(mesh_path)
    verts_np = data["vertices"].astype(np.float32)
    tets_np = data["tets"].astype(np.int64)
    # Place bunny slightly above floor y = 0
    verts_np[:, 1] += 0.002

    bx_min, bx_max = float(verts_np[:, 0].min()), float(verts_np[:, 0].max())
    by_min, by_max = float(verts_np[:, 1].min()), float(verts_np[:, 1].max())
    bz_min, bz_max = float(verts_np[:, 2].min()), float(verts_np[:, 2].max())
    print(
        f"Bunny tet mesh: {len(verts_np)} verts, {len(tets_np)} tets | "
        f"x=[{bx_min:.3f},{bx_max:.3f}] y=[{by_min:.3f},{by_max:.3f}] z=[{bz_min:.3f},{bz_max:.3f}]",
        flush=True,
    )

    rest = torch.as_tensor(verts_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)

    # Rigid body system: static ground + PD-actuated palm + left/right finger jaws
    pad_lx, pad_ly, pad_lz = 0.145, 0.095, 0.028
    y_jaw_init = 0.088
    init_gap = 0.014
    z_left_open = bz_min - 0.5 * pad_lz - init_gap
    z_right_open = bz_max + 0.5 * pad_lz + init_gap
    squeeze_depth = 0.024  # inward squeeze per side beyond initial surface contact
    lift_height = 0.22
    palm_y_offset = 0.185

    ground = make_box_rigid_body(
        "ground",
        extents=(2.2, 0.20, 2.2),
        position=(0.0, -0.10, 0.0),
        mass=1000.0,
        mode="static",
        subdivisions=3,
        device=device,
        color="#d8dde4",
    )
    palm = make_box_rigid_body(
        "palm",
        extents=(0.11, 0.032, 0.29),
        position=(0.0, y_jaw_init + palm_y_offset, 0.0),
        mass=0.80,
        mode="pd_actuated",
        subdivisions=2,
        device=device,
        gravity_scale=0.0,
        kp_pos=6000.0,
        kd_pos=120.0,
        lock_rotation=True,
        color="#475569",
    )
    left_jaw = make_box_rigid_body(
        "left_jaw",
        extents=(pad_lx, pad_ly, pad_lz),
        position=(0.0, y_jaw_init, z_left_open),
        mass=0.35,
        mode="pd_actuated",
        subdivisions=2,
        device=device,
        gravity_scale=0.0,
        kp_pos=4500.0,
        kd_pos=90.0,
        lock_rotation=True,
        color="#64748b",
    )
    right_jaw = make_box_rigid_body(
        "right_jaw",
        extents=(pad_lx, pad_ly, pad_lz),
        position=(0.0, y_jaw_init, z_right_open),
        mass=0.35,
        mode="pd_actuated",
        subdivisions=2,
        device=device,
        gravity_scale=0.0,
        kp_pos=4500.0,
        kd_pos=90.0,
        lock_rotation=True,
        color="#64748b",
    )
    rigid_system = RigidBodySystem([ground, palm, left_jaw, right_jaw])

    # Phase timing (seconds)
    t_settle = 0.25
    t_clamp_end = 0.85
    t_lift_end = 1.75
    t_hold_end = 2.35
    t_release_end = 2.60
    t_total = 3.20

    clamp_travel = init_gap + squeeze_depth
    release_travel = 0.032

    def target_fn(t: float) -> dict[str, RigidBodyTarget]:
        # Clamp/release Z profile
        if t < t_settle:
            dz, vz = 0.0, 0.0
        elif t < t_clamp_end:
            u = (t - t_settle) / (t_clamp_end - t_settle)
            dz = clamp_travel * smoothstep5(u)
            vz = clamp_travel * smoothstep5_deriv(u, t_clamp_end - t_settle)
        elif t < t_hold_end:
            dz, vz = clamp_travel, 0.0
        elif t < t_release_end:
            u = (t - t_hold_end) / (t_release_end - t_hold_end)
            dz = clamp_travel - release_travel * smoothstep5(u)
            vz = -release_travel * smoothstep5_deriv(u, t_release_end - t_hold_end)
        else:
            dz, vz = clamp_travel - release_travel, 0.0

        # Lift Y profile
        if t < t_clamp_end:
            dy, vy = 0.0, 0.0
        elif t < t_lift_end:
            u = (t - t_clamp_end) / (t_lift_end - t_clamp_end)
            dy = lift_height * smoothstep5(u)
            vy = lift_height * smoothstep5_deriv(u, t_lift_end - t_clamp_end)
        else:
            dy, vy = lift_height, 0.0

        y_jaw = y_jaw_init + dy
        return {
            "palm": RigidBodyTarget(
                position=torch.tensor([0.0, y_jaw + palm_y_offset, 0.0], device=device),
                linear_velocity=torch.tensor([0.0, vy, 0.0], device=device),
            ),
            "left_jaw": RigidBodyTarget(
                position=torch.tensor([0.0, y_jaw, z_left_open + dz], device=device),
                linear_velocity=torch.tensor([0.0, vy, vz], device=device),
            ),
            "right_jaw": RigidBodyTarget(
                position=torch.tensor([0.0, y_jaw, z_right_open - dz], device=device),
                linear_velocity=torch.tensor([0.0, vy, -vz], device=device),
            ),
        }

    tet_material = TetMaterial(
        density=500.0,
        young_modulus=240000.0,
        poisson_ratio=0.40,
        friction=0.90,
        lame_shift=True,
    )
    physics_config = PhysicsConfig(
        dt=1.0 / 300.0,
        gravity=9.81,
        damping_rate=1.2,
        body_contact_radius=0.003,
        body_contact_stiffness=2500.0,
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
    total_steps = int(round(t_total / dt))
    save_stride = 5  # 60 fps output
    diag_stride = 15  # 20 Hz diagnostics

    out_dir = ROOT / "outputs" / "gripper_bunny"
    out_dir.mkdir(parents=True, exist_ok=True)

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
            tgt = target_fn(step_idx * dt)
            left_deflect_mm = float((rigid_system.bodies[2].position[2] - tgt["left_jaw"].position[2]).abs().item() * 1000.0)
            right_deflect_mm = float((rigid_system.bodies[3].position[2] - tgt["right_jaw"].position[2]).abs().item() * 1000.0)
            row = {
                "step": step_idx,
                "time": round(step_idx * dt, 4),
                "step_ms": round(info["step_ms"], 2),
                "min_det_F": round(info["min_det_F"], 4),
                "max_pen_mm": round(info["max_pen_mm"], 3),
                "bunny_com_y": round(info["bunny_com"][1], 4),
                "bunny_y_min": round(info["bunny_y_min"], 4),
                "left_jaw_normal_N": round(info["normal_forces"][2], 2),
                "right_jaw_normal_N": round(info["normal_forces"][3], 2),
                "left_jaw_fric_y_N": round(info["friction_forces"][2][1], 2),
                "right_jaw_fric_y_N": round(info["friction_forces"][3][1], 2),
                "jaw_deflect_mm": round(0.5 * (left_deflect_mm + right_deflect_mm), 3),
                "jaw_y": round(info["body_centers"][2][1], 4),
            }
            history.append(row)
            if step_idx % 60 == 0 or step_idx == total_steps:
                print(
                    f"t={row['time']:4.2f}s | com_y={row['bunny_com_y']:.3f}m y_min={row['bunny_y_min']:.3f}m | "
                    f"Fn=({row['left_jaw_normal_N']:5.1f},{row['right_jaw_normal_N']:5.1f})N "
                    f"Fy_fric=({row['left_jaw_fric_y_N']:+5.1f},{row['right_jaw_fric_y_N']:+5.1f})N | "
                    f"deflect={row['jaw_deflect_mm']:.2f}mm | minDet={row['min_det_F']:.3f} | "
                    f"pen={row['max_pen_mm']:.2f}mm | {row['step_ms']:.1f}ms",
                    flush=True,
                )

    wall_s = time.perf_counter() - t_wall_start
    print(f"Done {total_steps} steps in {wall_s:.2f}s ({wall_s * 1000 / total_steps:.2f} ms/step)", flush=True)

    # Build body face component IDs so renderer can color ground, palm, and jaws distinctly
    body_face_comp = np.concatenate([
        np.full(len(b.faces), idx, dtype=np.int64) for idx, b in enumerate(rigid_system.bodies)
    ])
    body_colors = [b.color for b in rigid_system.bodies]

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

    summary = {
        "total_steps": total_steps,
        "dt": dt,
        "wall_seconds": round(wall_s, 3),
        "ms_per_step": round(wall_s * 1000.0 / total_steps, 3),
        "bunny_verts": len(verts_np),
        "bunny_tets": len(tets_np),
        "bunny_mass_kg": round(float(coupled.model.vertex_mass.sum().item()), 4),
        "body_names": [b.name for b in rigid_system.bodies],
        "body_colors": body_colors,
        "phases": {
            "settle_end": t_settle,
            "clamp_end": t_clamp_end,
            "lift_end": t_lift_end,
            "hold_end": t_hold_end,
            "release_end": t_release_end,
            "total": t_total,
        },
        "peak_bunny_com_y": max(r["bunny_com_y"] for r in history),
        "peak_bunny_y_min": max(r["bunny_y_min"] for r in history),
        "min_det_F_overall": min(r["min_det_F"] for r in history),
        "max_pen_mm_overall": max(r["max_pen_mm"] for r in history),
        "peak_jaw_normal_N": max(max(r["left_jaw_normal_N"], r["right_jaw_normal_N"]) for r in history),
        "peak_jaw_deflect_mm": max(r["jaw_deflect_mm"] for r in history),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved rollout and summary to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
