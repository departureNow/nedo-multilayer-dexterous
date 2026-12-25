#!/usr/bin/env python3
"""Multi-Cone Sharp-Tip Cloth Drop Stress Test & Overshoot Diagnostics (100% Pure NeDO).

Drops a high-resolution cloth sheet (57x57 = 3,249V / 6,272F) onto a 3x3 array of
9 sharp watertight cones of varying heights & apex half-angles (8.3 deg to 19.1 deg),
and quantitatively audits ALL forms of impact/contact overshoot:
  1. Exact Analytic Cone SDF vertex penetration (mm & vertex count)
  2. Exact Cone-Axis vs Cloth-Triangle poke-through (apex piercing triangle interior!)
  3. Kinematic / rebound overshoot (bounce height delta, peak upward velocity, popping)
  4. NeDO internal log_scale & per-step max displacement spikes
  5. Mesh stretch overshoot (max l/l0 & distorted edge count)
  6. Post-settle residual jitter RMS (mm)

Also renders multi-case diagnostic plots & PyVista 3D visual snapshots (overview + apex zoom).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh

from paths import WORK_ROOT as SCRIPT_DIR, NEDO_ROOT
for p in (SCRIPT_DIR, NEDO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder
from contact_aware_nedo import DEFAULT_PRETRAINED, PureContactAwareNeDOSolver
from rigid_body import make_box_rigid_body

OUT_DIR = SCRIPT_DIR / "outputs" / "cone_tips_overshoot"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ConeSpec:
    cx: float
    cz: float
    radius: float
    height: float
    n_seg: int = 36

    @property
    def half_angle_deg(self) -> float:
        return math.degrees(math.atan2(self.radius, self.height))


def build_cone_array() -> list[ConeSpec]:
    """3x3 array of 9 sharp cones with 3 sharpness / height tiers."""
    cones = []
    coords = [-0.14, 0.0, +0.14]
    for cx in coords:
        for cz in coords:
            if cx == 0.0 and cz == 0.0:
                # Center: ultra-sharp needle-like cone (half-angle 8.3 deg)
                cones.append(ConeSpec(cx=cx, cz=cz, radius=0.032, height=0.22))
            elif cx == 0.0 or cz == 0.0:
                # 4 cross positions: sharp medium cones (half-angle 13.1 deg)
                cones.append(ConeSpec(cx=cx, cz=cz, radius=0.042, height=0.18))
            else:
                # 4 corners: wider cones (half-angle 19.1 deg)
                cones.append(ConeSpec(cx=cx, cz=cz, radius=0.052, height=0.15))
    return cones


def make_watertight_cone_mesh(spec: ConeSpec) -> tuple[np.ndarray, np.ndarray]:
    """Build an outward-wound watertight closed cone mesh sitting on y=0."""
    n = spec.n_seg
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    # Vertices: 0..n-1 base ring, n = apex, n+1 = base center
    verts = np.zeros((n + 2, 3), dtype=np.float32)
    verts[:n, 0] = spec.cx + spec.radius * np.cos(angles)
    verts[:n, 1] = 0.0
    verts[:n, 2] = spec.cz + spec.radius * np.sin(angles)
    verts[n] = [spec.cx, spec.height, spec.cz]
    verts[n + 1] = [spec.cx, 0.0, spec.cz]

    faces = []
    for i in range(n):
        j = (i + 1) % n
        # Side triangle: outward normal (verified with trimesh below)
        faces.append([i, n, j])
        # Base triangle: downward normal (0, -1, 0)
        faces.append([i, j, n + 1])
    faces = np.asarray(faces, dtype=np.int32)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    trimesh.repair.fix_normals(mesh)
    assert mesh.is_watertight, f"Cone at ({spec.cx}, {spec.cz}) is not watertight!"
    assert mesh.volume > 0.0, f"Cone volume must be positive, got {mesh.volume}"
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)


def make_cloth_grid(size: float = 0.56, nx: int = 57, nz: int = 57, y0: float = 0.34) -> tuple[np.ndarray, np.ndarray]:
    """Square cloth mesh centered at (0, y0, 0) in XZ plane."""
    xs = np.linspace(-0.5 * size, 0.5 * size, nx, dtype=np.float32)
    zs = np.linspace(-0.5 * size, 0.5 * size, nz, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    verts = np.stack([gx.ravel(), np.full(nx * nz, y0, dtype=np.float32), gz.ravel()], axis=-1)
    faces = []
    for i in range(nx - 1):
        for j in range(nz - 1):
            v00 = i * nz + j
            v10 = (i + 1) * nz + j
            v01 = i * nz + (j + 1)
            v11 = (i + 1) * nz + (j + 1)
            if (i + j) % 2 == 0:
                faces.append([v00, v01, v11])
                faces.append([v00, v11, v10])
            else:
                faces.append([v00, v01, v10])
                faces.append([v10, v01, v11])
    return verts, np.asarray(faces, dtype=np.int32)


def exact_cones_sdf(points: np.ndarray, cones: list[ConeSpec]) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytic signed distance (meters, negative = inside cone) from each vertex to all cones.
    Returns (min_sdf_per_vertex, nearest_cone_idx).
    """
    n = len(points)
    min_sdf = np.full(n, 1e9, dtype=np.float64)
    nearest = np.zeros(n, dtype=np.int32)
    px = points[:, 0].astype(np.float64)
    py = points[:, 1].astype(np.float64)
    pz = points[:, 2].astype(np.float64)

    for idx, c in enumerate(cones):
        # Coordinates in 2D radial plane (r, h) with apex at (0, 0) and base at (R, -H)
        r = np.hypot(px - c.cx, pz - c.cz)
        q_x = r
        q_y = py - c.height  # 0 at apex, -H at base
        b_x = c.radius
        b_y = -c.height
        b_dot_b = b_x * b_x + b_y * b_y

        # Closest point on slant edge (0,0) -> (R, -H)
        t_edge = np.clip((q_x * b_x + q_y * b_y) / b_dot_b, 0.0, 1.0)
        ax = q_x - b_x * t_edge
        ay = q_y - b_y * t_edge
        d_edge2 = ax * ax + ay * ay

        # Closest point on base segment (0, -H) -> (R, -H)
        t_base = np.clip(q_x / b_x, 0.0, 1.0)
        bx = q_x - b_x * t_base
        by = q_y - b_y
        d_base2 = bx * bx + by * by

        # Inside test: 0 <= y <= H and r <= R * (1 - y/H)
        inside = (py >= 0.0) & (py <= c.height) & (r <= c.radius * (1.0 - py / c.height))
        sdf = np.sqrt(np.minimum(d_edge2, d_base2))
        sdf = np.where(inside, -sdf, sdf)

        better = sdf < min_sdf
        min_sdf = np.where(better, sdf, min_sdf)
        nearest = np.where(better, idx, nearest)

    return min_sdf, nearest


def exact_apex_poke_through(verts: np.ndarray, faces: np.ndarray, cones: list[ConeSpec]) -> tuple[int, float, list[float]]:
    """Exact vertical ray (cone axis x=cx, z=cz) vs cloth triangle intersection test.
    If any cloth triangle intersects cone axis at y_hit < cone.height, the cone apex has
    physically poked through the triangle interior by (cone.height - y_hit)!
    Returns (n_pierced_cones, max_poke_mm, per_cone_poke_mm).
    """
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    x0, z0 = v0[:, 0], v0[:, 2]
    x1, z1 = v1[:, 0], v1[:, 2]
    x2, z2 = v2[:, 0], v2[:, 2]
    y0, y1, y2 = v0[:, 1], v1[:, 1], v2[:, 1]

    # Precompute 2D barycentric denominator in XZ plane
    det = (z1 - z2) * (x0 - x2) + (x2 - x1) * (z0 - z2)
    valid_tri = np.abs(det) > 1e-12
    inv_det = np.where(valid_tri, 1.0 / np.where(valid_tri, det, 1.0), 0.0)

    n_pierced = 0
    max_poke_mm = 0.0
    per_cone = []
    for c in cones:
        w0 = ((z1 - z2) * (c.cx - x2) + (x2 - x1) * (c.cz - z2)) * inv_det
        w1 = ((z2 - z0) * (c.cx - x2) + (x0 - x2) * (c.cz - z2)) * inv_det
        w2 = 1.0 - w0 - w1
        hit = valid_tri & (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if np.any(hit):
            y_hits = w0[hit] * y0[hit] + w1[hit] * y1[hit] + w2[hit] * y2[hit]
            y_min = float(np.min(y_hits))
            poke_mm = max(0.0, (c.height - y_min) * 1000.0)
        else:
            poke_mm = 0.0
        per_cone.append(poke_mm)
        if poke_mm > 0.2:  # > 0.2 mm counts as geometric poke-through
            n_pierced += 1
        if poke_mm > max_poke_mm:
            max_poke_mm = poke_mm
    return n_pierced, max_poke_mm, per_cone


def run_case(
    name: str,
    cones: list[ConeSpec],
    *,
    y0: float = 0.34,
    hz: int = 200,
    iters: int = 16,
    refresh_every: int = 8,
    body_ccd: bool = False,
    lagged_load: bool = True,
    k_body: float = 900.0,
    r_body: float = 0.0045,
    mu_cone: float = 0.80,
    damping_rate: float = 10.0,
    reverse_body_vt: bool = False,
    reverse_vt_stiffness_scale: float = 1.0,
    duration_s: float = 2.0,
    save_snapshots: bool = False,
) -> dict:
    device = torch.device("cuda:0")
    dt = 1.0 / float(hz)
    n_steps = int(round(duration_s * hz))

    # Build cloth mesh
    c_verts, c_faces = make_cloth_grid(size=0.56, nx=57, nz=57, y0=y0)
    # Build static body mesh: Table (comp 0) + 9 independent watertight cones (comps 1..9)
    tbl_box = trimesh.creation.box(extents=[1.6, 0.04, 1.6])
    tbl_verts = np.asarray(tbl_box.vertices, dtype=np.float32) + np.array([0.0, -0.02, 0.0], dtype=np.float32)
    tbl_faces = np.asarray(tbl_box.faces, dtype=np.int32)
    body_v_list = [tbl_verts]
    body_f_groups = [torch.as_tensor(tbl_faces, dtype=torch.int32, device=device)]
    cone_sub_faces = []
    v_off = len(body_v_list[0])
    for c in cones:
        cv, cf = make_watertight_cone_mesh(c)
        body_v_list.append(cv)
        cone_sub_faces.append(torch.as_tensor(cf + v_off, dtype=torch.int32, device=device))
        v_off += len(cv)

    body_verts_np = np.concatenate(body_v_list, axis=0)
    body_verts_t = torch.as_tensor(body_verts_np, dtype=torch.float32, device=device)
    all_body_faces = torch.cat([body_f_groups[0], *cone_sub_faces], dim=0).contiguous()

    # 2 coarse groups: [Table (analytic, 1 slot), 9 Cones (Top-2 slots, independent watertight BVHs)]
    component_groups = [body_f_groups[0], cone_sub_faces]
    group_slots = [1, 2]
    body_mu = [0.60, mu_cone, mu_cone]

    # Build NeDO Model
    phys_cfg = PhysicsConfig(
        dt=dt,
        gravity=9.81,
        damping_rate=damping_rate,
        body_contact_radius=r_body,
        body_contact_stiffness=k_body,
        cloth_contact_radius=0.0022,
        cloth_contact_stiffness=300.0,
        friction_eps=0.010,
    )
    mat = Material(
        density=0.28,
        tri_ke=22.0,
        tri_ka=38.0,
        edge_ke=2.0e-3,
        friction=mu_cone,
        cloth_friction=0.55,
    )
    solver_cfg = SolverConfig(
        iterations=iters,
        cuda_graph=True,
        reuse_contacts=True,
        dat=True,
        query_radius=0.015,
        dat_gamma=0.80,
    )
    model = ModelBuilder(
        torch.as_tensor(c_verts, dtype=torch.float32, device=device),
        torch.as_tensor(c_faces, dtype=torch.int32, device=device),
    ).build(mat, phys_cfg, filter_rings=2)

    solver = PureContactAwareNeDOSolver(
        model,
        all_body_faces,
        weights_path=DEFAULT_PRETRAINED,
        solver_config=solver_cfg,
        body_mu=body_mu,
        refresh_every=refresh_every,
        body_ccd=body_ccd,
        lagged_load=lagged_load,
        ccd_gamma=0.85,
        component_groups=component_groups,
        group_slots=group_slots,
        static_components={0, 1},
        analytic_ground_y=0.0,
        iterations_low=0,
        pinch_cloth_boost=False,
        reverse_body_vt=reverse_body_vt,
        reverse_vt_stiffness_scale=reverse_vt_stiffness_scale,
    )

    # Precompute rest edge lengths & center-apex neighborhood mask (within 2.5cm XZ of center cone)
    edges_np = model.edges.cpu().numpy()
    rest_len = np.linalg.norm(c_verts[edges_np[:, 1]] - c_verts[edges_np[:, 0]], axis=-1)
    r_center = np.hypot(c_verts[:, 0], c_verts[:, 2])
    center_mask = r_center <= 0.025
    # Exact vertex directly over center apex (0, 0)
    center_vid = int(np.argmin(r_center))

    # Telemetry arrays
    times = []
    vert_pen_mm_hist = []
    pen_vcount_hist = []
    poke_mm_hist = []
    poke_cones_hist = []
    max_vy_up_hist = []
    center_y_hist = []
    apex_hood_y_min_hist = []
    max_stretch_hist = []
    distorted_edges_hist = []
    log_scale_hist = []
    max_step_disp_mm_hist = []

    snapshots = {}
    snap_times = [0.0, 0.16, 0.28, 0.45, 0.85, duration_s] if y0 < 0.45 else [0.0, 0.28, 0.36, 0.55, 1.00, duration_s]
    snap_steps = {int(round(t * hz)): t for t in snap_times}
    snapshots[0.0] = c_verts.copy()

    prev_pos = c_verts.copy()
    settle_rms_list = []
    nan_detected = False

    t_wall0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        solver.step(body_verts_t, body_verts_t, use_low_iters=False)
        pos = solver.state.positions.detach().cpu().numpy()
        vel = solver.state.velocity.detach().cpu().numpy()
        if not np.isfinite(pos).all():
            nan_detected = True
            break

        t_now = step * dt
        step_disp = np.linalg.norm(pos - prev_pos, axis=-1)
        if t_now >= duration_s - 0.5:
            settle_rms_list.append(float(np.sqrt(np.mean(step_disp ** 2)) * 1000.0))

        # Audit every step during impact window, and every 2 steps after
        if step <= int(0.8 * hz) or (step % 2 == 0) or (step in snap_steps):
            sdf, _ = exact_cones_sdf(pos, cones)
            pen_mask = sdf < -1e-4  # > 0.1 mm inside cone
            max_pen_mm = float(max(0.0, -np.min(sdf) * 1000.0))
            pen_cnt = int(np.sum(pen_mask))

            n_pierced, max_poke_mm, _ = exact_apex_poke_through(pos, c_faces, cones)

            # Bounce / upward velocity overshoot
            max_vy_up = float(max(0.0, np.max(vel[:, 1])))
            cur_len = np.linalg.norm(pos[edges_np[:, 1]] - pos[edges_np[:, 0]], axis=-1)
            ratios = cur_len / np.maximum(rest_len, 1e-6)
            max_str = float(np.max(ratios))
            distorted = int(np.sum((ratios > 1.30) | (ratios < 0.70)))
            ls = float(solver.state.history.log_scale.mean().item())

            times.append(t_now)
            vert_pen_mm_hist.append(max_pen_mm)
            pen_vcount_hist.append(pen_cnt)
            poke_mm_hist.append(max_poke_mm)
            poke_cones_hist.append(n_pierced)
            max_vy_up_hist.append(max_vy_up)
            center_y_hist.append(float(pos[center_vid, 1]))
            apex_hood_y_min_hist.append(float(np.min(pos[center_mask, 1])))
            max_stretch_hist.append(max_str)
            distorted_edges_hist.append(distorted)
            log_scale_hist.append(ls)
            max_step_disp_mm_hist.append(float(np.max(step_disp) * 1000.0))

        if save_snapshots and (step in snap_steps):
            snapshots[snap_steps[step]] = pos.copy()

        prev_pos = pos

    wall_s = time.perf_counter() - t_wall0
    step_fps = n_steps / max(wall_s, 1e-6)

    # Compute bounce height overshoot after first impact on center apex (H=0.22m)
    cy = np.asarray(center_y_hist)
    t_arr = np.asarray(times)
    # First time center vertex comes within 1.5cm of center apex (0.22 + 0.015)
    hit_idxs = np.where(cy <= 0.235)[0]
    bounce_overshoot_mm = 0.0
    t_impact = None
    if len(hit_idxs) > 0:
        i0 = int(hit_idxs[0])
        t_impact = float(t_arr[i0])
        # Find local minimum around impact, then max rebound height in next 0.35s
        win_end = min(len(cy), i0 + int(0.35 * hz))
        i_min = i0 + int(np.argmin(cy[i0:min(len(cy), i0 + int(0.12 * hz))]))
        y_min_impact = float(cy[i_min])
        y_rebound_peak = float(np.max(cy[i_min:win_end]))
        bounce_overshoot_mm = max(0.0, (y_rebound_peak - y_min_impact) * 1000.0)

    # Final state audit
    final_sdf, _ = exact_cones_sdf(prev_pos, cones)
    final_pen_mm = float(max(0.0, -np.min(final_sdf) * 1000.0))
    final_pen_cnt = int(np.sum(final_sdf < -1e-4))
    final_pierced, final_poke_mm, final_per_cone_poke = exact_apex_poke_through(prev_pos, c_faces, cones)

    summary = {
        "name": name,
        "y0_m": y0,
        "v_impact_theory_ms": round(math.sqrt(2.0 * 9.81 * max(y0 - 0.22, 0.0)), 2),
        "hz": hz,
        "iters": iters,
        "refresh_every": refresh_every,
        "body_ccd": body_ccd,
        "reverse_body_vt": reverse_body_vt,
        "damping_rate": damping_rate,
        "lagged_load": lagged_load,
        "wall_s": round(wall_s, 2),
        "step_fps": round(step_fps, 1),
        "nan": nan_detected,
        "peak_vert_pen_mm": round(float(np.max(vert_pen_mm_hist)), 3),
        "peak_pen_verts": int(np.max(pen_vcount_hist)),
        "final_vert_pen_mm": round(final_pen_mm, 3),
        "final_pen_verts": final_pen_cnt,
        "peak_apex_poke_mm": round(float(np.max(poke_mm_hist)), 3),
        "peak_pierced_cones": int(np.max(poke_cones_hist)),
        "final_apex_poke_mm": round(final_poke_mm, 3),
        "final_pierced_cones": final_pierced,
        "final_per_cone_poke_mm": [round(x, 2) for x in final_per_cone_poke],
        "bounce_overshoot_mm": round(bounce_overshoot_mm, 2),
        "peak_upward_vy_ms": round(float(np.max(max_vy_up_hist)), 3),
        "peak_stretch_ratio": round(float(np.max(max_stretch_hist)), 3),
        "peak_distorted_edges": int(np.max(distorted_edges_hist)),
        "final_distorted_edges": int(distorted_edges_hist[-1]),
        "peak_log_scale": round(float(np.max(log_scale_hist)), 2),
        "peak_step_disp_mm": round(float(np.max(max_step_disp_mm_hist)), 2),
        "settle_jitter_rms_mm": round(float(np.mean(settle_rms_list)) if settle_rms_list else 0.0, 4),
        "t_impact_s": round(t_impact, 3) if t_impact is not None else None,
        "series": {
            "t": times,
            "vert_pen_mm": vert_pen_mm_hist,
            "poke_mm": poke_mm_hist,
            "max_vy_up": max_vy_up_hist,
            "center_y": center_y_hist,
            "max_stretch": max_stretch_hist,
            "log_scale": log_scale_hist,
        },
    }

    print(
        f"[{name:22s}] FPS={step_fps:5.1f} | NaN={nan_detected} | "
        f"VertPen peak={summary['peak_vert_pen_mm']:5.2f}mm({summary['peak_pen_verts']}v) final={summary['final_vert_pen_mm']:5.2f}mm({summary['final_pen_verts']}v) | "
        f"ApexPoke peak={summary['peak_apex_poke_mm']:5.2f}mm({summary['peak_pierced_cones']}/9) final={summary['final_apex_poke_mm']:5.2f}mm({summary['final_pierced_cones']}/9) | "
        f"Bounce={summary['bounce_overshoot_mm']:5.2f}mm Vy+={summary['peak_upward_vy_ms']:4.2f}m/s | "
        f"Stretch={summary['peak_stretch_ratio']:.2f}x({summary['peak_distorted_edges']}e) | Jitter={summary['settle_jitter_rms_mm']:.4f}mm",
        flush=True,
    )
    return summary, snapshots, c_faces, body_v_list[1:]


def plot_diagnostics(results: list[dict], out_png: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=150)
    colors = ["#ef4444", "#16a34a", "#f97316", "#2563eb", "#a855f7", "#06b6d4"]

    for r, col in zip(results, colors):
        s = r["series"]
        t = s["t"]
        ls = "--" if not r.get("reverse_body_vt", False) else "-"
        lbl = f"{r['name']} ({'2-way BV-CF' if r.get('reverse_body_vt') else '1-way OLD'})"
        axes[0, 0].plot(t, s["vert_pen_mm"], label=lbl, color=col, ls=ls, lw=1.7)
        axes[0, 1].plot(t, s["poke_mm"], label=lbl, color=col, ls=ls, lw=1.8)
        axes[1, 0].plot(t, s["max_vy_up"], label=lbl, color=col, ls=ls, lw=1.6)
        axes[1, 1].plot(t, s["max_stretch"], label=lbl, color=col, ls=ls, lw=1.6)

    axes[0, 0].set_title("1. Exact Cone SDF Vertex Penetration Overshoot (mm)")
    axes[0, 0].set_ylabel("Max Vertex Penetration (mm)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].set_title("2. Cone Apex Piercing Cloth Triangle Interior (Poke-Through mm)")
    axes[0, 1].set_ylabel("Max Apex Poke-Through (mm)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].set_title("3. Impact Rebound / Popping Velocity Overshoot (max vy+ m/s)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Peak Upward Velocity (m/s)")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_title("4. Cloth Edge Stretch Ratio Overshoot (max l / l0)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Max Edge Stretch Ratio")
    axes[1, 1].axhline(1.30, color="#f59e0b", ls="--", lw=1.0, label="1.30x threshold")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("Multi-Cone Sharp-Tip Cloth Drop — 4-Case Overshoot Quantitative Diagnostics (Pure NeDO)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def render_3d_snapshots(
    cones: list[ConeSpec],
    c_faces: np.ndarray,
    snaps_by_case: dict[str, dict[float, np.ndarray]],
    out_png: Path,
):
    import pyvista as pv

    pv.OFF_SCREEN = True
    # Build cone pyvista meshes once
    cone_meshes = []
    for idx, c in enumerate(cones):
        cv, cf = make_watertight_cone_mesh(c)
        f_pv = np.hstack([np.full((len(cf), 1), 3, dtype=np.int32), cf]).ravel()
        cone_meshes.append((idx == 4, pv.PolyData(cv, f_pv)))

    tbl = pv.Box(bounds=(-0.48, 0.48, -0.02, 0.0, -0.48, 0.48))
    f_cloth_pv = np.hstack([np.full((len(c_faces), 1), 3, dtype=np.int32), c_faces]).ravel()

    case_names = list(snaps_by_case.keys())
    # Render 2 rows (C2_200hz_ccd vs C3_highdrop_noccd) x 4 columns (impact, rebound, final overview, final apex close-up)
    fig, axes = plt.subplots(len(case_names), 4, figsize=(16, 4.2 * len(case_names)), dpi=130)
    if len(case_names) == 1:
        axes = axes[None, :]

    for r_idx, cname in enumerate(case_names):
        sdict = snaps_by_case[cname]
        ts = sorted(sdict.keys())
        # Pick 3 progression times + 1 close-up of final
        chosen = [ts[1], ts[2], ts[-1], ts[-1]]
        titles = [f"Impact t={ts[1]:.2f}s", f"Wrap/Rebound t={ts[2]:.2f}s", f"Final t={ts[-1]:.2f}s (Overview)", f"Final t={ts[-1]:.2f}s (Center Apex Zoom)"]
        for c_idx, (t_val, title) in enumerate(zip(chosen, titles)):
            verts = sdict[t_val]
            pl = pv.Plotter(off_screen=True, window_size=(520, 420))
            pl.set_background("#f8fafc")
            pl.add_mesh(tbl, color="#e2e8f0", smooth_shading=False)
            for is_center, cm in cone_meshes:
                pl.add_mesh(cm, color="#ef4444" if is_center else "#64748b", smooth_shading=True, specular=0.3)
            cloth_pd = pv.PolyData(verts, f_cloth_pv)
            pl.add_mesh(cloth_pd, color="#3b82f6", opacity=0.92, smooth_shading=True, show_edges=False, specular=0.05)

            if c_idx == 3:
                # Close-up directly on the sharpest center cone apex (0, 0.22, 0)
                pl.camera_position = [(0.13, 0.27, 0.13), (0.0, 0.20, 0.0), (0.0, 1.0, 0.0)]
            else:
                pl.camera_position = [(0.58, 0.44, 0.58), (0.0, 0.12, 0.0), (0.0, 1.0, 0.0)]
            img = pl.screenshot(return_img=True)
            pl.close()

            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            ax.set_title(f"{cname}\n{title}", fontsize=9)
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    cones = build_cone_array()
    print(f"Built 3x3 sharp cone array: {len(cones)} watertight cones (apex half-angles: 8.3 / 13.1 / 19.1 deg)")
    print("Cloth: 57x57 (3,249V / 6,272F, 56x56 cm, 1.0 cm edge length)")
    print("-" * 110)

    configs = [
        ("B1_200hz_old_1way",     dict(y0=0.34, hz=200, iters=16, refresh_every=8, body_ccd=False, reverse_body_vt=False, damping_rate=10.0, save_snapshots=True)),
        ("N1_200hz_new_2way",     dict(y0=0.34, hz=200, iters=16, refresh_every=8, body_ccd=False, reverse_body_vt=True,  damping_rate=10.0, save_snapshots=True)),
        ("B2_300hz_high_old",     dict(y0=0.62, hz=300, iters=24, refresh_every=4, body_ccd=True,  reverse_body_vt=False, damping_rate=10.0, save_snapshots=True)),
        ("N2_300hz_high_new",     dict(y0=0.62, hz=300, iters=24, refresh_every=4, body_ccd=True,  reverse_body_vt=True,  damping_rate=10.0, save_snapshots=True)),
        ("B3_lowdamp_fast_old",   dict(y0=0.62, hz=200, iters=16, refresh_every=4, body_ccd=True,  reverse_body_vt=False, damping_rate=0.5,  save_snapshots=True)),
        ("N3_lowdamp_fast_new",   dict(y0=0.62, hz=200, iters=16, refresh_every=4, body_ccd=True,  reverse_body_vt=True,  damping_rate=0.5,  save_snapshots=True)),
    ]

    results = []
    snaps_by_case = {}
    c_faces_ref = None
    for name, kwargs in configs:
        res, snaps, c_faces, _ = run_case(name, cones, **kwargs)
        results.append(res)
        c_faces_ref = c_faces
        if name in ("B2_300hz_high_old", "N2_300hz_high_new", "B3_lowdamp_fast_old", "N3_lowdamp_fast_new"):
            snaps_by_case[name] = snaps

    # Save compact JSON (without bulky time series)
    summary_only = [{k: v for k, v in r.items() if k != "series"} for r in results]
    (OUT_DIR / "cone_tips_summary.json").write_text(json.dumps(summary_only, indent=2))

    # Plot curves & 3D snapshots
    plot_diagnostics(results, OUT_DIR / "cone_tips_overshoot_curves.png")
    render_3d_snapshots(cones, c_faces_ref, snaps_by_case, OUT_DIR / "cone_tips_3d_snapshots.png")
    print(f"\nSaved diagnostics to: {OUT_DIR}")


if __name__ == "__main__":
    main()
