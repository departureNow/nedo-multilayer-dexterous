"""Large-Deformation Elastic Squeezing Demo: Rigid Press Plate + NeDO Elastic Stanford Bunny."""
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
    verts_np[:, 1] += 0.002

    rest_height = float(verts_np[:, 1].max() - verts_np[:, 1].min())
    rest = torch.as_tensor(verts_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)

    plate_thickness = 0.036
    y_plate_top_open = 0.275 + 0.5 * plate_thickness
    # Compress down to 48% of bunny height (~52% vertical strain!)
    y_plate_bottom_min = 0.105
    y_plate_center_min = y_plate_bottom_min + 0.5 * plate_thickness

    anvil = make_box_rigid_body(
        "anvil",
        extents=(2.2, 0.20, 2.2),
        position=(0.0, -0.10, 0.0),
        mass=1000.0,
        mode="static",
        subdivisions=3,
        device=device,
        color="#d8dde4",
    )
    press_plate = make_box_rigid_body(
        "press_plate",
        extents=(0.34, plate_thickness, 0.34),
        position=(0.0, y_plate_top_open, 0.0),
        mass=1.20,
        mode="pd_actuated",
        subdivisions=3,
        device=device,
        gravity_scale=0.0,
        kp_pos=9000.0,
        kd_pos=180.0,
        lock_rotation=True,
        color="#475569",
    )
    rigid_system = RigidBodySystem([anvil, press_plate])

    # Two compression cycles over 8.0 seconds:
    # Cycle 1 (deep slow squeeze): 0.4-1.8s press, 1.8-3.0s hold squished, 3.0-4.2s release & recover
    # Cycle 2 (deep squash & rebound): 4.6-5.6s press, 5.6-6.2s hold, 6.2-7.0s fast release, 7.0-8.0s elastic wobble settle
    t_total = 8.0
    travel = y_plate_top_open - y_plate_center_min

    def target_fn(t: float) -> dict[str, RigidBodyTarget]:
        if t < 0.4:
            s, ds = 0.0, 0.0
        elif t < 1.8:
            u = (t - 0.4) / 1.4
            s, ds = smoothstep5(u), smoothstep5_deriv(u, 1.4)
        elif t < 3.0:
            s, ds = 1.0, 0.0
        elif t < 4.2:
            u = (t - 3.0) / 1.2
            s, ds = 1.0 - smoothstep5(u), -smoothstep5_deriv(u, 1.2)
        elif t < 4.6:
            s, ds = 0.0, 0.0
        elif t < 5.6:
            u = (t - 4.6) / 1.0
            s, ds = 1.08 * smoothstep5(u), 1.08 * smoothstep5_deriv(u, 1.0)
        elif t < 6.2:
            s, ds = 1.08, 0.0
        elif t < 7.0:
            u = (t - 6.2) / 0.8
            s, ds = 1.08 * (1.0 - smoothstep5(u)), -1.08 * smoothstep5_deriv(u, 0.8)
        else:
            s, ds = 0.0, 0.0

        y_tgt = y_plate_top_open - travel * s
        vy_tgt = -travel * ds
        return {
            "press_plate": RigidBodyTarget(
                position=torch.tensor([0.0, y_tgt, 0.0], device=device),
                linear_velocity=torch.tensor([0.0, vy_tgt, 0.0], device=device),
            )
        }

    # Soft silicone-like bunny for dramatic elastic squishing and full recovery
    tet_material = TetMaterial(
        density=500.0,
        young_modulus=120000.0,
        poisson_ratio=0.42,
        friction=0.65,
        lame_shift=True,
    )
    physics_config = PhysicsConfig(
        dt=1.0 / 300.0,
        gravity=9.81,
        damping_rate=1.0,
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
    total_steps = int(round(t_total / dt))  # 2400 steps
    save_stride = 5  # 60 fps -> 481 frames
    diag_stride = 15  # 20 Hz diagnostics

    out_dir = ROOT / "outputs" / "bunny_squeeze"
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
            pos = coupled.state.positions
            curr_h = float((pos[:, 1].max() - pos[:, 1].min()).item())
            curr_w = float((pos[:, 0].max() - pos[:, 0].min()).item())
            compression_pct = (1.0 - curr_h / rest_height) * 100.0
            row = {
                "step": step_idx,
                "time": round(step_idx * dt, 3),
                "step_ms": round(info["step_ms"], 2),
                "min_det_F": round(info["min_det_F"], 4),
                "max_pen_mm": round(info["max_pen_mm"], 3),
                "bunny_height_m": round(curr_h, 4),
                "bunny_width_x_m": round(curr_w, 4),
                "compression_pct": round(compression_pct, 1),
                "plate_normal_N": round(info["normal_forces"][1], 2),
                "plate_y": round(info["body_centers"][1][1], 4),
            }
            history.append(row)
            if step_idx % 150 == 0 or step_idx == total_steps:
                print(
                    f"t={row['time']:4.2f}s | H={row['bunny_height_m']:.3f}m (comp={row['compression_pct']:+5.1f}%) "
                    f"W_x={row['bunny_width_x_m']:.3f}m | F_press={row['plate_normal_N']:6.1f}N | "
                    f"minDet={row['min_det_F']:.3f} | pen={row['max_pen_mm']:.2f}mm | {row['step_ms']:.1f}ms",
                    flush=True,
                )

    wall_s = time.perf_counter() - t_wall_start
    ms_per_step = wall_s * 1000.0 / total_steps
    sim_hz = 1000.0 / ms_per_step
    print(f"Done {total_steps} steps (8.0s) in {wall_s:.2f}s ({ms_per_step:.2f} ms/step, {sim_hz:.1f} Hz)", flush=True)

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

    summary = {
        "scene": "Elastic Bunny Large-Deformation Squeeze Demo (8s)",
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
            "total_rigid_verts": rigid_system.total_vertices,
            "total_rigid_faces": int(len(rigid_system.faces)),
        },
        "bunny_mass_kg": round(float(coupled.model.vertex_mass.sum().item()), 4),
        "rest_height_m": round(rest_height, 4),
        "body_names": [b.name for b in rigid_system.bodies],
        "body_colors": [b.color for b in rigid_system.bodies],
        "max_compression_pct": max(r["compression_pct"] for r in history),
        "final_recovery_height_m": history[-1]["bunny_height_m"],
        "peak_press_force_N": max(r["plate_normal_N"] for r in history),
        "min_det_F_overall": min(r["min_det_F"] for r in history),
        "max_pen_mm_overall": max(r["max_pen_mm"] for r in history),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved bunny_squeeze rollout & summary (max compression = {summary['max_compression_pct']:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
