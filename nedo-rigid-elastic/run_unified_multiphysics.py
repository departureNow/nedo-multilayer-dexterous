"""All-in-One Unified NeDO Multi-Physics Demo:
Rigid Bodies (Free Tumbling Cube + 2 Actuated Gripper Jaws) + Cloth Sheet + Soft Elastic Bunny
ALL solved simultaneously by ONE pretrained NeDO LearnedOptimizer network + ONE DAT!
"""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parent
from paths import NEDO_ROOT as NEDO_GITHUB_DIR
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NEDO_GITHUB_DIR))

from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial, resolve_device

from mesh_utils import build_bunny_tet_mesh
from unified_nedo import UnifiedModelBuilder, UnifiedNeDOSolver


def smoothstep5(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def make_cloth_grid(n: int, side_x: float, side_z: float, y_height: float, z_center: float, device: torch.device):
    xs = np.linspace(-0.5 * side_x, 0.5 * side_x, n)
    zs = np.linspace(-0.5 * side_z, 0.5 * side_z, n) + z_center
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    verts = np.stack((gx, np.full_like(gx, y_height), gz), axis=-1).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    faces = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    return (
        torch.as_tensor(np.ascontiguousarray(verts), dtype=torch.float32, device=device),
        torch.as_tensor(np.ascontiguousarray(faces), dtype=torch.long, device=device),
    )


def make_box_mesh(extents, center, *, euler_deg=(0.0, 0.0, 0.0), subdivisions=2, device=torch.device("cuda")):
    box = trimesh.creation.box(extents=list(extents))
    for _ in range(subdivisions):
        box = box.subdivide()
    v = np.asarray(box.vertices, dtype=np.float64)
    for axis, deg in enumerate(euler_deg):
        if deg != 0.0:
            rot = trimesh.transformations.rotation_matrix(math.radians(deg), np.eye(3)[axis])[:3, :3]
            v = v @ rot.T
    v += np.asarray(center, dtype=np.float64)[None, :]
    return (
        torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=device),
        torch.as_tensor(np.ascontiguousarray(box.faces), dtype=torch.long, device=device),
    )


def main():
    device = resolve_device()
    mesh_path = ROOT / "assets" / "bunny_tet.npz"
    if not mesh_path.exists():
        build_bunny_tet_mesh(out_path=mesh_path)

    data = np.load(mesh_path)
    bunny_v = data["vertices"].astype(np.float32)
    bunny_t = data["tets"].astype(np.int64)
    bunny_v[:, 1] += 0.004
    bunny_rest = torch.as_tensor(bunny_v, dtype=torch.float32, device=device)
    bunny_tets = torch.as_tensor(bunny_t, dtype=torch.long, device=device)

    bz_min, bz_max = float(bunny_v[:, 2].min()), float(bunny_v[:, 2].max())
    z_torso = 0.016

    # Materials
    cloth_mat = Material(density=0.35, tri_ke=20.0, tri_ka=35.0, edge_ke=1.5e-3, friction=0.80, cloth_friction=0.75)
    tet_mat = TetMaterial(density=500.0, young_modulus=220000.0, poisson_ratio=0.40, friction=0.85, lame_shift=True)

    builder = UnifiedModelBuilder(device)

    # 1. Soft Elastic Body: Stanford Bunny
    sl_bunny = builder.add_soft_tet("elastic_bunny", bunny_rest, bunny_tets, tet_mat, color="#e07a5f")

    # 2. Cloth: Woven sheet draped over the Bunny
    cloth_v, cloth_f = make_cloth_grid(24, 0.28, 0.26, y_height=0.255, z_center=z_torso, device=device)
    sl_cloth = builder.add_cloth("cloth_sheet", cloth_v, cloth_f, cloth_mat, color="#2a9d8f")

    # 3. Free Dynamic Rigid Cube: falls onto the cloth-draped Bunny, squishes it, tumbles onto floor!
    cube_v, cube_f = make_box_mesh(
        extents=(0.085, 0.085, 0.085),
        center=(0.045, 0.42, z_torso - 0.01),
        euler_deg=(24.0, 15.0, 18.0),
        subdivisions=1,
        device=device,
    )
    sl_cube = builder.add_rigid(
        "free_rigid_cube",
        cube_v,
        cube_f,
        total_mass=0.45,
        stiffness=90000.0,
        actuator_stiffness=0.0,
        gravity_scale=1.0,
        color="#eab308",
    )

    # 4. Two Actuated Rigid Gripper Jaws (ALSO solved inside NeDO's GNN!)
    pad_lx, pad_ly, pad_lz = 0.145, 0.095, 0.028
    y_jaw_init = 0.092
    z_left_open = bz_min - 0.5 * pad_lz - 0.045
    z_right_open = bz_max + 0.5 * pad_lz + 0.045

    lj_v, lj_f = make_box_mesh((pad_lx, pad_ly, pad_lz), (0.0, y_jaw_init, z_left_open), subdivisions=1, device=device)
    rj_v, rj_f = make_box_mesh((pad_lx, pad_ly, pad_lz), (0.0, y_jaw_init, z_right_open), subdivisions=1, device=device)
    sl_lj = builder.add_rigid(
        "rigid_left_jaw",
        lj_v,
        lj_f,
        total_mass=0.60,
        stiffness=220000.0,
        actuator_stiffness=28000.0,
        gravity_scale=0.0,
        color="#475569",
    )
    sl_rj = builder.add_rigid(
        "rigid_right_jaw",
        rj_v,
        rj_f,
        total_mass=0.60,
        stiffness=220000.0,
        actuator_stiffness=28000.0,
        gravity_scale=0.0,
        color="#475569",
    )

    physics_cfg = PhysicsConfig(
        dt=1.0 / 300.0,
        gravity=9.81,
        damping_rate=1.2,
        body_contact_radius=0.003,
        body_contact_stiffness=2500.0,
        cloth_contact_radius=0.003,
        cloth_contact_stiffness=2000.0,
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

    model = builder.build(cloth_mat, tet_mat, physics_cfg, filter_rings=solver_cfg.filter_rings)

    # Static ground plane
    g_v, g_f = make_box_mesh((2.4, 0.20, 2.4), (0.0, -0.10, 0.0), subdivisions=3, device=device)
    solver = UnifiedNeDOSolver(model, g_v, g_f, solver_config=solver_cfg)

    # Timeline (6.0 seconds, 1800 steps):
    # 0.0-1.4s: Cloth drapes over Bunny + Free Rigid Cube drops onto cloth-draped Bunny & tumbles off!
    # 1.4-2.6s: NeDO-solved Rigid Jaws clamp cloth-draped Bunny
    # 2.6-4.0s: Lift Bunny + Cloth +20cm into mid-air
    # 4.0-5.0s: Steady hold in mid-air
    # 5.0-6.0s: Open jaws -> Bunny + Cloth drop & bounce
    t_clamp_start = 1.4
    t_clamp_end = 2.6
    t_lift_end = 4.0
    t_hold_end = 5.0
    t_release_end = 5.4
    t_total = 6.0

    # Clamp inward to squeeze bunny torso (with cloth in between)
    z_left_target = -0.052 - 0.5 * pad_lz + 0.022
    z_right_target = +0.084 + 0.5 * pad_lz - 0.022
    dz_left_total = z_left_target - z_left_open
    dz_right_total = z_right_target - z_right_open
    lift_h = 0.20

    def rigid_target_fn(t: float) -> dict[str, torch.Tensor]:
        if t < t_clamp_start:
            c = 0.0
        elif t < t_clamp_end:
            c = smoothstep5((t - t_clamp_start) / (t_clamp_end - t_clamp_start))
        elif t < t_hold_end:
            c = 1.0
        elif t < t_release_end:
            c = 1.0 - smoothstep5((t - t_hold_end) / (t_release_end - t_hold_end))
        else:
            c = 0.0

        if t < t_clamp_end:
            dy = 0.0
        elif t < t_lift_end:
            dy = lift_h * smoothstep5((t - t_clamp_end) / (t_lift_end - t_clamp_end))
        else:
            dy = lift_h

        off_l = torch.tensor([0.0, dy, c * dz_left_total], device=device)
        off_r = torch.tensor([0.0, dy, c * dz_right_total], device=device)
        return {
            "rigid_left_jaw": lj_v + off_l[None, :],
            "rigid_right_jaw": rj_v + off_r[None, :],
        }

    dt = physics_cfg.dt
    total_steps = int(round(t_total / dt))
    save_stride = 5  # 60 fps -> 361 frames

    out_dir = ROOT / "outputs" / "unified_multiphysics"
    out_dir.mkdir(parents=True, exist_ok=True)

    rigid_verts = sum(len(s.masses) for s in model.rigid_specs)
    rigid_faces = int(np.isin(model.face_component_id, [2, 3, 4]).sum())
    print(
        f"Unified NeDO | Soft Bunny: {len(bunny_v)}V/{len(bunny_t)}T | "
        f"Cloth: {len(cloth_v)}V/{len(cloth_f)}F | "
        f"Rigid (3 bodies in GNN): {rigid_verts}V/{rigid_faces}F | "
        f"Total GNN nodes: {len(model.rest)}V, {len(model.faces)} surf faces",
        flush=True,
    )

    saved_pos = [solver.state.positions.cpu().numpy()]
    saved_times = [0.0]
    history = []

    t_wall0 = time.perf_counter()
    for step_idx in range(1, total_steps + 1):
        t = (step_idx - 1) * dt
        info = solver.step(t, rigid_target_fn)

        if step_idx % save_stride == 0 or step_idx == total_steps:
            saved_pos.append(solver.state.positions.cpu().numpy())
            saved_times.append(step_idx * dt)

        if step_idx % 30 == 0 or step_idx == total_steps:
            pos = solver.state.positions
            errs = solver.rigid_shape_errors_mm()
            row = {
                "step": step_idx,
                "time": round(step_idx * dt, 3),
                "step_ms": round(info["step_ms"], 2),
                "bunny_com_y": round(float(pos[sl_bunny, 1].mean().item()), 4),
                "bunny_y_min": round(float(pos[sl_bunny, 1].min().item()), 4),
                "cloth_com_y": round(float(pos[sl_cloth, 1].mean().item()), 4),
                "cube_com_y": round(float(pos[sl_cube, 1].mean().item()), 4),
                "cube_rigid_err_mm": round(errs["free_rigid_cube"], 3),
                "jaw_rigid_err_mm": round(max(errs["rigid_left_jaw"], errs["rigid_right_jaw"]), 3),
            }
            history.append(row)
            if step_idx % 120 == 0 or step_idx == total_steps:
                print(
                    f"t={row['time']:4.2f}s | bunny_y={row['bunny_com_y']:.3f}m (min={row['bunny_y_min']:.3f}) | "
                    f"cloth_y={row['cloth_com_y']:.3f}m | cube_y={row['cube_com_y']:.3f}m | "
                    f"rigid_err(cube={row['cube_rigid_err_mm']:.2f}mm, jaw={row['jaw_rigid_err_mm']:.2f}mm) | "
                    f"{row['step_ms']:.1f}ms",
                    flush=True,
                )

    wall_s = time.perf_counter() - t_wall0
    ms_per_step = wall_s * 1000.0 / total_steps
    sim_hz = 1000.0 / ms_per_step
    print(f"Done {total_steps} steps (6.0s) in {wall_s:.2f}s ({ms_per_step:.2f} ms/step, {sim_hz:.1f} Hz)", flush=True)

    np.savez(
        out_dir / "rollout.npz",
        positions=np.stack(saved_pos, axis=0),
        faces=model.faces.cpu().numpy(),
        face_component_id=model.face_component_id,
        ground_vertices=g_v.cpu().numpy(),
        ground_faces=g_f.cpu().numpy(),
        times=np.asarray(saved_times, dtype=np.float32),
        dt=np.float32(dt * save_stride),
    )

    summary = {
        "scene": "Unified NeDO Multi-Physics (Rigid + Soft + Cloth in ONE GNN)",
        "total_steps": total_steps,
        "dt": dt,
        "sim_duration_s": t_total,
        "wall_seconds": round(wall_s, 3),
        "ms_per_step": round(ms_per_step, 3),
        "sim_hz": round(sim_hz, 1),
        "render_fps": round(1.0 / (dt * save_stride), 1),
        "mesh_scale": {
            "total_gnn_verts": len(model.rest),
            "total_surface_faces": len(model.faces),
            "soft_verts": len(bunny_v),
            "soft_tets": len(bunny_t),
            "cloth_verts": len(cloth_v),
            "cloth_faces": len(cloth_f),
            "rigid_bodies_count": len(model.rigid_specs),
            "rigid_verts": rigid_verts,
            "rigid_faces": rigid_faces,
        },
        "component_names": model.component_names,
        "component_colors": model.component_colors,
        "peak_bunny_com_y": max(r["bunny_com_y"] for r in history),
        "peak_bunny_y_min": max(r["bunny_y_min"] for r in history),
        "max_cube_rigid_err_mm": max(r["cube_rigid_err_mm"] for r in history),
        "max_jaw_rigid_err_mm": max(r["jaw_rigid_err_mm"] for r in history),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved unified_multiphysics to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
