#!/usr/bin/env python3
"""Sharp-Edge / Razor-Blade / Square-Ridge Cloth Slicing Stress Test (Stage 27: 3-Way Complete Collision).

Tests the complete Bridson/IPC triangle-mesh collision triad in 100% Pure NeDO:
  1. CV-BF (Cloth-Vertex vs Body-Face)
  2. BV-CF (Body-Vertex vs Cloth-Face, Stage 26)
  3. BE-CE (Body-Edge vs Cloth-Edge, Stage 27)

Scene: 5 independent watertight sharp-edged obstacles sitting on y=0:
  - Center ultra-thin razor wedge blade along Z: length=0.40m, H=0.20m, base width=0.024m (ridge angle = 6.9 deg!)
  - Left & Right 45-deg tilted sharp square bars along Z: x=+-0.14m, length=0.40m, 90-deg sharp top ridge at H=0.17m
  - Front & Back cross-axis sharp blades along X: z=+-0.15m, length=0.38m, H=0.15m (ridge angle = 10.7 deg)

Note: Notice the long blades have NO interior vertices along their 38–40cm top ridges, so BV-CF alone
is blind along the ridge midsection! Only BE-CE can prevent cloth edges from slicing into the razor blades.
"""
from __future__ import annotations

import json
import math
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

OUT_DIR = SCRIPT_DIR / "outputs" / "sharp_edges_bece"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class WedgeSpec:
    """Triangular prism (razor blade) or 45-deg tilted sharp-ridge square bar."""
    name: str
    kind: str         # "blade_z", "blade_x", "bar_z"
    cx: float
    cz: float
    length: float
    height: float     # y of top sharp ridge
    half_base: float  # half-width at y=0 (for blade) or half-diagonal (for 45-deg square bar)


def build_sharp_edge_gauntlet() -> list[WedgeSpec]:
    return [
        # Center ultra-thin razor blade along Z (6.9 deg apex wedge angle!)
        WedgeSpec("center_razor_z", "blade_z", cx=0.0,   cz=0.0,   length=0.40, height=0.20, half_base=0.012),
        # Left & Right 45-deg tilted square sharp ridges along Z (90 deg ridge at y=0.17m)
        WedgeSpec("left_bar_z",     "bar_z",   cx=-0.14, cz=0.0,   length=0.40, height=0.17, half_base=0.016),
        WedgeSpec("right_bar_z",    "bar_z",   cx=+0.14, cz=0.0,   length=0.40, height=0.17, half_base=0.016),
        # Front & Back cross-axis sharp blades along X (10.7 deg wedge angle)
        WedgeSpec("front_blade_x",  "blade_x", cx=0.0,   cz=+0.15, length=0.38, height=0.15, half_base=0.014),
        WedgeSpec("back_blade_x",   "blade_x", cx=0.0,   cz=-0.15, length=0.38, height=0.15, half_base=0.014),
    ]


def make_watertight_obstacle_mesh(spec: WedgeSpec) -> tuple[np.ndarray, np.ndarray]:
    hl = 0.5 * spec.length
    if spec.kind in ("blade_z", "blade_x"):
        # Triangular prism: cross-section (-half_base, 0), (+half_base, 0), (0, height)
        if spec.kind == "blade_z":
            pts = np.array([
                [spec.cx - spec.half_base, 0.0,         spec.cz - hl],
                [spec.cx + spec.half_base, 0.0,         spec.cz - hl],
                [spec.cx,                  spec.height, spec.cz - hl],
                [spec.cx - spec.half_base, 0.0,         spec.cz + hl],
                [spec.cx + spec.half_base, 0.0,         spec.cz + hl],
                [spec.cx,                  spec.height, spec.cz + hl],
            ], dtype=np.float32)
        else:
            pts = np.array([
                [spec.cx - hl, 0.0,         spec.cz - spec.half_base],
                [spec.cx - hl, 0.0,         spec.cz + spec.half_base],
                [spec.cx - hl, spec.height, spec.cz],
                [spec.cx + hl, 0.0,         spec.cz - spec.half_base],
                [spec.cx + hl, 0.0,         spec.cz + spec.half_base],
                [spec.cx + hl, spec.height, spec.cz],
            ], dtype=np.float32)
        mesh = trimesh.convex.convex_hull(pts)
    else:
        # 45-deg tilted diamond-top sharp square bar (ridge at y=height, bottom at y=0, waist at y=height-half_base)
        y_mid = spec.height - spec.half_base
        pts = np.array([
            [spec.cx,                  spec.height, spec.cz - hl],
            [spec.cx - spec.half_base, y_mid,       spec.cz - hl],
            [spec.cx + spec.half_base, y_mid,       spec.cz - hl],
            [spec.cx - spec.half_base, 0.0,         spec.cz - hl],
            [spec.cx + spec.half_base, 0.0,         spec.cz - hl],
            [spec.cx,                  spec.height, spec.cz + hl],
            [spec.cx - spec.half_base, y_mid,       spec.cz + hl],
            [spec.cx + spec.half_base, y_mid,       spec.cz + hl],
            [spec.cx - spec.half_base, 0.0,         spec.cz + hl],
            [spec.cx + spec.half_base, 0.0,         spec.cz + hl],
        ], dtype=np.float32)
        mesh = trimesh.convex.convex_hull(pts)

    trimesh.repair.fix_normals(mesh)
    assert mesh.is_watertight and mesh.volume > 0.0, f"{spec.name} is not watertight!"
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)


def make_cloth_grid(size: float = 0.56, nx: int = 37, nz: int = 37, y0: float = 0.34, yaw_deg: float = 22.0) -> tuple[np.ndarray, np.ndarray]:
    """Square cloth rotated by yaw_deg in XZ so mesh edges cross razor blades obliquely (no lucky grid alignment)."""
    xs = np.linspace(-0.5 * size, 0.5 * size, nx, dtype=np.float32)
    zs = np.linspace(-0.5 * size, 0.5 * size, nz, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    rx = c * gx - s * gz + 0.004
    rz = s * gx + c * gz + 0.003
    verts = np.stack([rx.ravel(), np.full(nx * nz, y0, dtype=np.float32), rz.ravel()], axis=-1)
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


def exact_gauntlet_penetration_mm(points: np.ndarray, specs: list[WedgeSpec]) -> np.ndarray:
    """Exact analytic penetration depth (mm, >0 inside obstacle, 0 outside) for each query point."""
    px = points[:, 0].astype(np.float64)
    py = points[:, 1].astype(np.float64)
    pz = points[:, 2].astype(np.float64)
    pen_max = np.zeros(len(points), dtype=np.float64)

    for s in specs:
        hl = 0.5 * s.length
        if s.kind == "blade_z":
            u = np.abs(px - s.cx)
            v = np.abs(pz - s.cz)
            # Half-spaces of triangular prism: y >= 0, v <= hl, u*H + y*hb <= H*hb
            norm_len = math.hypot(s.height, s.half_base)
            d_slant = (s.height * s.half_base - (s.height * u + s.half_base * py)) / norm_len
            d_end = hl - v
            d_base = py
            pen = np.minimum(np.minimum(d_slant, d_end), d_base)
        elif s.kind == "blade_x":
            u = np.abs(pz - s.cz)
            v = np.abs(px - s.cx)
            norm_len = math.hypot(s.height, s.half_base)
            d_slant = (s.height * s.half_base - (s.height * u + s.half_base * py)) / norm_len
            d_end = hl - v
            d_base = py
            pen = np.minimum(np.minimum(d_slant, d_end), d_base)
        else:
            # 45-deg diamond-top bar along Z: y>=0, v<=hl, u<=hb, u + (y - (H-hb)) <= hb => u + y <= H
            u = np.abs(px - s.cx)
            v = np.abs(pz - s.cz)
            d_top = (s.height - (u + py)) / math.sqrt(2.0)
            d_side = s.half_base - u
            d_end = hl - v
            d_base = py
            pen = np.minimum(np.minimum(d_top, d_side), np.minimum(d_end, d_base))
        pen_max = np.maximum(pen_max, pen)

    return np.maximum(pen_max, 0.0) * 1000.0


def exact_ridge_slice_audit(verts: np.ndarray, faces: np.ndarray, specs: list[WedgeSpec], n_samples: int = 41) -> tuple[int, float, list[float]]:
    """Cast n_samples vertical rays along every obstacle's sharp top ridge line against all cloth triangles.
    If any cloth triangle intersects the ridge vertical plane at y_hit < ridge_height, the sharp blade has
    sliced through the cloth by (ridge_height - y_hit) mm!
    """
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    x0, z0 = v0[:, 0], v0[:, 2]
    x1, z1 = v1[:, 0], v1[:, 2]
    x2, z2 = v2[:, 0], v2[:, 2]
    y0, y1, y2 = v0[:, 1], v1[:, 1], v2[:, 1]
    det = (z1 - z2) * (x0 - x2) + (x2 - x1) * (z0 - z2)
    valid_tri = np.abs(det) > 1e-12
    inv_det = np.where(valid_tri, 1.0 / np.where(valid_tri, det, 1.0), 0.0)

    n_sliced_obstacles = 0
    max_slice_mm = 0.0
    per_obs = []
    ts = np.linspace(-0.46, 0.46, n_samples)
    for s in specs:
        obs_max = 0.0
        for frac in ts:
            if s.kind == "blade_x":
                qx, qz = s.cx + frac * s.length, s.cz
            else:
                qx, qz = s.cx, s.cz + frac * s.length
            w0 = ((z1 - z2) * (qx - x2) + (x2 - x1) * (qz - z2)) * inv_det
            w1 = ((z2 - z0) * (qx - x2) + (x0 - x2) * (qz - z2)) * inv_det
            w2 = 1.0 - w0 - w1
            hit = valid_tri & (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if np.any(hit):
                y_min = float(np.min(w0[hit] * y0[hit] + w1[hit] * y1[hit] + w2[hit] * y2[hit]))
                sl = max(0.0, (s.height - y_min) * 1000.0)
                if sl > obs_max:
                    obs_max = sl
        per_obs.append(obs_max)
        if obs_max > 0.2:
            n_sliced_obstacles += 1
        if obs_max > max_slice_mm:
            max_slice_mm = obs_max
    return n_sliced_obstacles, max_slice_mm, per_obs


def run_case(
    name: str,
    specs: list[WedgeSpec],
    *,
    y0: float = 0.34,
    hz: int = 200,
    iters: int = 16,
    refresh_every: int = 8,
    body_ccd: bool = False,
    reverse_body_vt: bool = False,
    reverse_body_ee: bool = False,
    damping_rate: float = 10.0,
    duration_s: float = 1.8,
) -> tuple[dict, dict[float, np.ndarray], np.ndarray]:
    device = torch.device("cuda:0")
    dt = 1.0 / float(hz)
    n_steps = int(round(duration_s * hz))

    c_verts, c_faces = make_cloth_grid(size=0.56, nx=37, nz=37, y0=y0, yaw_deg=22.0)
    tbl_box = trimesh.creation.box(extents=[1.6, 0.04, 1.6])
    tbl_verts = np.asarray(tbl_box.vertices, dtype=np.float32) + np.array([0.0, -0.02, 0.0], dtype=np.float32)
    tbl_faces = np.asarray(tbl_box.faces, dtype=np.int32)

    body_v_list = [tbl_verts]
    tbl_f_t = torch.as_tensor(tbl_faces, dtype=torch.int32, device=device)
    obs_sub_faces = []
    v_off = len(tbl_verts)
    for s in specs:
        ov, of = make_watertight_obstacle_mesh(s)
        body_v_list.append(ov)
        obs_sub_faces.append(torch.as_tensor(of + v_off, dtype=torch.int32, device=device))
        v_off += len(ov)

    body_verts_t = torch.as_tensor(np.concatenate(body_v_list, axis=0), dtype=torch.float32, device=device)
    all_body_faces = torch.cat([tbl_f_t, *obs_sub_faces], dim=0).contiguous()

    phys_cfg = PhysicsConfig(
        dt=dt,
        gravity=9.81,
        damping_rate=damping_rate,
        body_contact_radius=0.0045,
        body_contact_stiffness=900.0,
        cloth_contact_radius=0.0022,
        cloth_contact_stiffness=300.0,
        friction_eps=0.010,
    )
    mat = Material(density=0.28, tri_ke=22.0, tri_ka=38.0, edge_ke=2.0e-3, friction=0.80, cloth_friction=0.55)
    solver_cfg = SolverConfig(iterations=iters, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.015, dat_gamma=0.80)
    model = ModelBuilder(
        torch.as_tensor(c_verts, dtype=torch.float32, device=device),
        torch.as_tensor(c_faces, dtype=torch.int32, device=device),
    ).build(mat, phys_cfg, filter_rings=2)

    solver = PureContactAwareNeDOSolver(
        model,
        all_body_faces,
        weights_path=DEFAULT_PRETRAINED,
        solver_config=solver_cfg,
        body_mu=[0.60, 0.80, 0.80],
        refresh_every=refresh_every,
        body_ccd=body_ccd,
        lagged_load=True,
        ccd_gamma=0.85,
        component_groups=[tbl_f_t, obs_sub_faces],
        group_slots=[1, 2],
        static_components={0, 1},
        analytic_ground_y=0.0,
        iterations_low=0,
        pinch_cloth_boost=False,
        reverse_body_vt=reverse_body_vt,
        reverse_body_ee=reverse_body_ee,
        reverse_ee_sharp_deg=15.0,
    )

    edges_np = model.edges.cpu().numpy()
    rest_len = np.linalg.norm(c_verts[edges_np[:, 1]] - c_verts[edges_np[:, 0]], axis=-1)

    times = []
    vert_pen_hist = []
    edge_cut_hist = []
    ridge_slice_hist = []
    max_stretch_hist = []

    snap_times = [0.0, 0.25, 0.55, duration_s] if y0 < 0.45 else [0.0, 0.34, 0.65, duration_s]
    snap_steps = {int(round(t * hz)): t for t in snap_times}
    snapshots = {0.0: c_verts.copy()}

    prev_pos = c_verts.copy()
    settle_rms = []
    nan_flag = False
    peak_cut_edges = 0
    peak_sliced_obs = 0

    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        solver.step(body_verts_t, body_verts_t)
        pos = solver.state.positions.detach().cpu().numpy()
        if not np.isfinite(pos).all():
            nan_flag = True
            break
        t_now = step * dt
        sdisp = np.linalg.norm(pos - prev_pos, axis=-1)
        if t_now >= duration_s - 0.4:
            settle_rms.append(float(np.sqrt(np.mean(sdisp ** 2)) * 1000.0))

        if step <= int(0.8 * hz) or (step % 4 == 0) or (step in snap_steps):
            vpen = exact_gauntlet_penetration_mm(pos, specs)
            max_vpen = float(np.max(vpen))

            # Dense 5-point interior edge sampling for cloth-edge cut-through
            e0 = pos[edges_np[:, 0]]
            e1 = pos[edges_np[:, 1]]
            e_pen_max = np.zeros(len(edges_np), dtype=np.float64)
            for frac in (0.2, 0.35, 0.5, 0.65, 0.8):
                pts_m = e0 + frac * (e1 - e0)
                e_pen_max = np.maximum(e_pen_max, exact_gauntlet_penetration_mm(pts_m, specs))
            max_ecut = float(np.max(e_pen_max))
            n_cut_e = int(np.sum(e_pen_max > 0.2))
            if n_cut_e > peak_cut_edges:
                peak_cut_edges = n_cut_e

            n_sobs, max_rslice, _ = exact_ridge_slice_audit(pos, c_faces, specs)
            if n_sobs > peak_sliced_obs:
                peak_sliced_obs = n_sobs

            rat = np.linalg.norm(e1 - e0, axis=-1) / np.maximum(rest_len, 1e-6)
            times.append(t_now)
            vert_pen_hist.append(max_vpen)
            edge_cut_hist.append(max_ecut)
            ridge_slice_hist.append(max_rslice)
            max_stretch_hist.append(float(np.max(rat)))

        if step in snap_steps:
            snapshots[snap_steps[step]] = pos.copy()
        prev_pos = pos

    wall_s = time.perf_counter() - t0
    fps = n_steps / max(wall_s, 1e-6)
    f_sobs, f_rslice, f_per_obs = exact_ridge_slice_audit(prev_pos, c_faces, specs)

    summary = {
        "name": name,
        "reverse_body_vt": reverse_body_vt,
        "reverse_body_ee": reverse_body_ee,
        "damping_rate": damping_rate,
        "y0_m": y0,
        "step_fps": round(fps, 1),
        "nan": nan_flag,
        "peak_vert_pen_mm": round(float(np.max(vert_pen_hist)), 3),
        "peak_edge_cut_mm": round(float(np.max(edge_cut_hist)), 3),
        "peak_cut_edges": peak_cut_edges,
        "peak_ridge_slice_mm": round(float(np.max(ridge_slice_hist)), 3),
        "final_ridge_slice_mm": round(f_rslice, 3),
        "final_sliced_obstacles": f_sobs,
        "final_per_obstacle_mm": [round(x, 2) for x in f_per_obs],
        "peak_stretch_ratio": round(float(np.max(max_stretch_hist)), 3),
        "settle_jitter_rms_mm": round(float(np.mean(settle_rms)) if settle_rms else 0.0, 4),
        "series": {
            "t": times,
            "vert_pen_mm": vert_pen_hist,
            "edge_cut_mm": edge_cut_hist,
            "ridge_slice_mm": ridge_slice_hist,
            "max_stretch": max_stretch_hist,
        },
    }
    print(
        f"[{name:24s}] FPS={fps:5.1f} | VertPen={summary['peak_vert_pen_mm']:5.2f}mm | "
        f"EdgeCut={summary['peak_edge_cut_mm']:5.2f}mm({peak_cut_edges:3d}e) | "
        f"RidgeSlice peak={summary['peak_ridge_slice_mm']:5.2f}mm final={summary['final_ridge_slice_mm']:5.2f}mm({f_sobs}/5) | "
        f"Stretch={summary['peak_stretch_ratio']:.2f}x | Jitter={summary['settle_jitter_rms_mm']:.4f}mm",
        flush=True,
    )
    return summary, snapshots, c_faces


def plot_results(results: list[dict], out_png: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=150)
    colors = ["#ef4444", "#f97316", "#16a34a", "#a855f7", "#2563eb"]
    for r, col in zip(results, colors):
        s = r["series"]
        ls = "-" if r["reverse_body_ee"] else "--"
        lbl = f"{r['name']}"
        axes[0].plot(s["t"], s["ridge_slice_mm"], label=lbl, color=col, ls=ls, lw=1.9)
        axes[1].plot(s["t"], s["edge_cut_mm"], label=lbl, color=col, ls=ls, lw=1.9)
        axes[2].plot(s["t"], s["max_stretch"], label=lbl, color=col, ls=ls, lw=1.7)

    axes[0].set_title("1. Sharp Blade / Ridge Slicing Depth (mm)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Max Ridge Slice-Through (mm)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("2. Cloth-Edge Interior Penetration Depth (mm)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Max Edge-Cut SDF Penetration (mm)")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("3. Max Cloth Edge Stretch Ratio (l / l0)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Stretch Ratio")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Stage 27: 3-Way Complete Collision (CV-BF + BV-CF + BE-CE) on Razor Blades & Sharp Ridges", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def render_3d_compare(specs: list[WedgeSpec], c_faces: np.ndarray, snaps_map: dict[str, dict[float, np.ndarray]], out_png: Path):
    import pyvista as pv

    pv.OFF_SCREEN = True
    obs_meshes = []
    for idx, s in enumerate(specs):
        ov, of = make_watertight_obstacle_mesh(s)
        fpv = np.hstack([np.full((len(of), 1), 3, dtype=np.int32), of]).ravel()
        obs_meshes.append((idx == 0, pv.PolyData(ov, fpv)))
    tbl = pv.Box(bounds=(-0.48, 0.48, -0.02, 0.0, -0.48, 0.48))
    f_cloth_pv = np.hstack([np.full((len(c_faces), 1), 3, dtype=np.int32), c_faces]).ravel()

    names = list(snaps_map.keys())
    fig, axes = plt.subplots(len(names), 3, figsize=(13.5, 4.0 * len(names)), dpi=130)
    if len(names) == 1:
        axes = axes[None, :]
    for r_idx, cname in enumerate(names):
        sdict = snaps_map[cname]
        ts = sorted(sdict.keys())
        views = [
            (ts[1], f"Impact t={ts[1]:.2f}s",       [(0.58, 0.42, 0.56), (0.0, 0.11, 0.0), (0.0, 1.0, 0.0)]),
            (ts[-1], f"Final t={ts[-1]:.2f}s (Overview)", [(0.58, 0.42, 0.56), (0.0, 0.11, 0.0), (0.0, 1.0, 0.0)]),
            (ts[-1], f"Final t={ts[-1]:.2f}s (Razor Ridge Zoom)", [(0.16, 0.25, 0.34), (0.0, 0.18, 0.0), (0.0, 1.0, 0.0)]),
        ]
        for c_idx, (tv, title, cam) in enumerate(views):
            pl = pv.Plotter(off_screen=True, window_size=(520, 400))
            pl.set_background("#f8fafc")
            pl.add_mesh(tbl, color="#e2e8f0", smooth_shading=False)
            for is_razor, om in obs_meshes:
                pl.add_mesh(om, color="#ef4444" if is_razor else "#64748b", smooth_shading=False, specular=0.35)
            pl.add_mesh(pv.PolyData(sdict[tv], f_cloth_pv), color="#3b82f6", opacity=0.93, smooth_shading=True, specular=0.05)
            pl.camera_position = cam
            img = pl.screenshot(return_img=True)
            pl.close()
            axes[r_idx, c_idx].imshow(img)
            axes[r_idx, c_idx].set_title(f"{cname}\n{title}", fontsize=9)
            axes[r_idx, c_idx].axis("off")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    specs = build_sharp_edge_gauntlet()
    print("Built 5-obstacle Sharp-Edge Gauntlet: center 6.9-deg razor blade + 2x 90-deg square bars + 2x cross blades")
    print("-" * 118)
    configs = [
        ("E1_1way_CVBF",          dict(y0=0.34, hz=200, iters=16, refresh_every=8, body_ccd=False, reverse_body_vt=False, reverse_body_ee=False, damping_rate=10.0)),
        ("E2_2way_BVCF_only",     dict(y0=0.34, hz=200, iters=16, refresh_every=8, body_ccd=False, reverse_body_vt=True,  reverse_body_ee=False, damping_rate=10.0)),
        ("E3_3way_FULL_200hz",    dict(y0=0.34, hz=200, iters=16, refresh_every=8, body_ccd=False, reverse_body_vt=True,  reverse_body_ee=True,  damping_rate=10.0)),
        ("E4_2way_lowdamp_fast",  dict(y0=0.62, hz=200, iters=16, refresh_every=4, body_ccd=True,  reverse_body_vt=True,  reverse_body_ee=False, damping_rate=0.5)),
        ("E5_3way_lowdamp_fast",  dict(y0=0.62, hz=200, iters=16, refresh_every=4, body_ccd=True,  reverse_body_vt=True,  reverse_body_ee=True,  damping_rate=0.5)),
    ]

    results = []
    snaps_map = {}
    c_faces_ref = None
    for name, kw in configs:
        res, snaps, cf = run_case(name, specs, **kw)
        results.append(res)
        c_faces_ref = cf
        if name in ("E2_2way_BVCF_only", "E3_3way_FULL_200hz", "E4_2way_lowdamp_fast", "E5_3way_lowdamp_fast"):
            snaps_map[name] = snaps

    summary_only = [{k: v for k, v in r.items() if k != "series"} for r in results]
    (OUT_DIR / "sharp_edges_summary.json").write_text(json.dumps(summary_only, indent=2))
    plot_results(results, OUT_DIR / "sharp_edges_curves.png")
    render_3d_compare(specs, c_faces_ref, snaps_map, OUT_DIR / "sharp_edges_3d_compare.png")
    print(f"\nSaved Stage 27 diagnostics to: {OUT_DIR}")


if __name__ == "__main__":
    main()
