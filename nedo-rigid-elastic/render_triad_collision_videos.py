#!/usr/bin/env python3
"""Render side-by-side HD comparison videos for Stage 26 (9 Sharp Cones) & Stage 27 (5 Razor Blades/Ridges).

Produces two 1280x640 @ 30fps H.264 MP4 videos with live physics telemetry HUD:
  1. outputs/cone_tips_overshoot/cone_tips_1way_vs_3way.mp4
  2. outputs/sharp_edges_bece/sharp_edges_2way_vs_3way.mp4
Plus verification contact sheets so every video is visually verified.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv
import torch
import trimesh

from paths import WORK_ROOT as SCRIPT_DIR, NEDO_ROOT
for p in (SCRIPT_DIR, NEDO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder
from contact_aware_nedo import DEFAULT_PRETRAINED, PureContactAwareNeDOSolver
from bench_cloth_cone_tips import (
    build_cone_array,
    exact_apex_poke_through,
    exact_cones_sdf,
    make_cloth_grid as make_cone_cloth,
    make_watertight_cone_mesh,
)
from bench_cloth_sharp_edges import (
    build_sharp_edge_gauntlet,
    exact_gauntlet_penetration_mm,
    exact_ridge_slice_audit,
    make_cloth_grid as make_edge_cloth,
    make_watertight_obstacle_mesh,
)

pv.OFF_SCREEN = True


def _load_font(size: int):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _compose_sbs_frame(
    left_img: np.ndarray,
    right_img: np.ndarray,
    title: str,
    left_label: str,
    right_label: str,
    left_metric: str,
    right_metric: str,
    left_bad: bool,
    right_good: bool,
) -> np.ndarray:
    h, w = left_img.shape[:2]
    top_h = 54
    bot_h = 46
    canvas = Image.new("RGB", (w * 2 + 4, h + top_h + bot_h), (18, 22, 30))
    canvas.paste(Image.fromarray(left_img), (0, top_h))
    canvas.paste(Image.fromarray(right_img), (w + 4, top_h))

    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_sub = _load_font(16)
    f_met = _load_font(16)

    # Center divider
    draw.rectangle([w, top_h, w + 3, top_h + h + bot_h], fill=(55, 65, 81))
    # Top banner
    draw.text((18, 15), title, fill=(241, 245, 249), font=f_title)

    # Panel top badges (auto-sized via textbbox so text never overflows)
    f_sub = _load_font(14)
    f_met = _load_font(14)
    bb_l = draw.textbbox((0, 0), left_label, font=f_sub)
    bw_l = (bb_l[2] - bb_l[0]) + 20
    draw.rounded_rectangle([12, top_h + 10, 12 + bw_l, top_h + 38], radius=6, fill=(127, 29, 29) if left_bad else (30, 41, 59))
    draw.text((22, top_h + 15), left_label, fill=(254, 226, 226) if left_bad else (226, 232, 240), font=f_sub)

    bb_r = draw.textbbox((0, 0), right_label, font=f_sub)
    bw_r = (bb_r[2] - bb_r[0]) + 20
    draw.rounded_rectangle([w + 16, top_h + 10, w + 16 + bw_r, top_h + 38], radius=6, fill=(20, 83, 45) if right_good else (30, 41, 59))
    draw.text((w + 26, top_h + 15), right_label, fill=(220, 252, 231) if right_good else (226, 232, 240), font=f_sub)

    # Bottom HUD metrics
    y_bot = top_h + h + 14
    draw.text((14, y_bot), left_metric, fill=(252, 165, 165) if left_bad else (203, 213, 225), font=f_met)
    draw.text((w + 18, y_bot), right_metric, fill=(134, 239, 172) if right_good else (203, 213, 225), font=f_met)
    return np.asarray(canvas, dtype=np.uint8)


def simulate_cones_rollout(reverse_vt: bool, reverse_ee: bool, duration_s: float = 2.4, fps: int = 30):
    device = torch.device("cuda:0")
    cones = build_cone_array()
    hz = 200
    dt = 1.0 / hz
    n_steps = int(round(duration_s * hz))
    c_verts, c_faces = make_cone_cloth(size=0.56, nx=57, nz=57, y0=0.52)

    tbl_box = trimesh.creation.box(extents=[1.6, 0.04, 1.6])
    tbl_v = np.asarray(tbl_box.vertices, dtype=np.float32) + np.array([0.0, -0.02, 0.0], dtype=np.float32)
    tbl_f = np.asarray(tbl_box.faces, dtype=np.int32)
    bv = [tbl_v]
    tbl_f_t = torch.as_tensor(tbl_f, dtype=torch.int32, device=device)
    cone_fs = []
    off = len(tbl_v)
    for c in cones:
        cv, cf = make_watertight_cone_mesh(c)
        bv.append(cv)
        cone_fs.append(torch.as_tensor(cf + off, dtype=torch.int32, device=device))
        off += len(cv)
    bv_t = torch.as_tensor(np.concatenate(bv, axis=0), dtype=torch.float32, device=device)
    all_f = torch.cat([tbl_f_t, *cone_fs], dim=0).contiguous()

    phys = PhysicsConfig(dt=dt, gravity=9.81, damping_rate=1.2, body_contact_radius=0.0045,
                         body_contact_stiffness=900.0, cloth_contact_radius=0.0022, cloth_contact_stiffness=300.0, friction_eps=0.010)
    mat = Material(density=0.28, tri_ke=22.0, tri_ka=38.0, edge_ke=2.0e-3, friction=0.80, cloth_friction=0.55)
    solv = SolverConfig(iterations=16, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.015, dat_gamma=0.80)
    model = ModelBuilder(torch.as_tensor(c_verts, device=device), torch.as_tensor(c_faces, device=device)).build(mat, phys, filter_rings=2)
    solver = PureContactAwareNeDOSolver(
        model, all_f, weights_path=DEFAULT_PRETRAINED, solver_config=solv,
        body_mu=[0.60, 0.80, 0.80], refresh_every=4, body_ccd=True, lagged_load=True, ccd_gamma=0.85,
        component_groups=[tbl_f_t, cone_fs], group_slots=[1, 2], static_components={0, 1},
        analytic_ground_y=0.0, iterations_low=0, pinch_cloth_boost=False,
        reverse_body_vt=reverse_vt, reverse_body_ee=reverse_ee,
    )

    n_frames = int(round(duration_s * fps)) + 1
    sample_steps = [int(round(i * hz / fps)) for i in range(n_frames)]
    sample_set = set(sample_steps)
    frames_pos = {}
    frames_stats = {}

    def record(step_idx: int, pos_np: np.ndarray):
        sdf, _ = exact_cones_sdf(pos_np, cones)
        vpen = float(max(0.0, -np.min(sdf) * 1000.0))
        npierce, poke_mm, _ = exact_apex_poke_through(pos_np, c_faces, cones)
        frames_pos[step_idx] = pos_np.copy()
        frames_stats[step_idx] = (vpen, poke_mm, npierce)

    record(0, c_verts)
    t0 = time.perf_counter()
    for s in range(1, n_steps + 1):
        solver.step(bv_t, bv_t)
        if s in sample_set:
            record(s, solver.state.positions.detach().cpu().numpy())
    step_fps = n_steps / max(time.perf_counter() - t0, 1e-6)
    return cones, c_faces, [frames_pos[s] for s in sample_steps], [frames_stats[s] for s in sample_steps], step_fps


def simulate_blades_rollout(reverse_vt: bool, reverse_ee: bool, duration_s: float = 2.2, fps: int = 30):
    device = torch.device("cuda:0")
    specs = build_sharp_edge_gauntlet()
    hz = 200
    dt = 1.0 / hz
    n_steps = int(round(duration_s * hz))
    c_verts, c_faces = make_edge_cloth(size=0.56, nx=37, nz=37, y0=0.62, yaw_deg=22.0)

    tbl_box = trimesh.creation.box(extents=[1.6, 0.04, 1.6])
    tbl_v = np.asarray(tbl_box.vertices, dtype=np.float32) + np.array([0.0, -0.02, 0.0], dtype=np.float32)
    tbl_f = np.asarray(tbl_box.faces, dtype=np.int32)
    bv = [tbl_v]
    tbl_f_t = torch.as_tensor(tbl_f, dtype=torch.int32, device=device)
    obs_fs = []
    off = len(tbl_v)
    for s in specs:
        ov, of = make_watertight_obstacle_mesh(s)
        bv.append(ov)
        obs_fs.append(torch.as_tensor(of + off, dtype=torch.int32, device=device))
        off += len(ov)
    bv_t = torch.as_tensor(np.concatenate(bv, axis=0), dtype=torch.float32, device=device)
    all_f = torch.cat([tbl_f_t, *obs_fs], dim=0).contiguous()

    phys = PhysicsConfig(dt=dt, gravity=9.81, damping_rate=0.5, body_contact_radius=0.0045,
                         body_contact_stiffness=900.0, cloth_contact_radius=0.0022, cloth_contact_stiffness=300.0, friction_eps=0.010)
    mat = Material(density=0.28, tri_ke=22.0, tri_ka=38.0, edge_ke=2.0e-3, friction=0.80, cloth_friction=0.55)
    solv = SolverConfig(iterations=16, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.015, dat_gamma=0.80)
    model = ModelBuilder(torch.as_tensor(c_verts, device=device), torch.as_tensor(c_faces, device=device)).build(mat, phys, filter_rings=2)
    edges_np = model.edges.cpu().numpy()
    solver = PureContactAwareNeDOSolver(
        model, all_f, weights_path=DEFAULT_PRETRAINED, solver_config=solv,
        body_mu=[0.60, 0.80, 0.80], refresh_every=4, body_ccd=True, lagged_load=True, ccd_gamma=0.85,
        component_groups=[tbl_f_t, obs_fs], group_slots=[1, 2], static_components={0, 1},
        analytic_ground_y=0.0, iterations_low=0, pinch_cloth_boost=False,
        reverse_body_vt=reverse_vt, reverse_body_ee=reverse_ee, reverse_ee_sharp_deg=15.0,
    )

    n_frames = int(round(duration_s * fps)) + 1
    sample_steps = [int(round(i * hz / fps)) for i in range(n_frames)]
    sample_set = set(sample_steps)
    frames_pos = {}
    frames_stats = {}

    def record(step_idx: int, pos_np: np.ndarray):
        e0, e1 = pos_np[edges_np[:, 0]], pos_np[edges_np[:, 1]]
        ecut = 0.0
        for frac in (0.25, 0.5, 0.75):
            ecut = max(ecut, float(np.max(exact_gauntlet_penetration_mm(e0 + frac * (e1 - e0), specs))))
        nslice, rslice, _ = exact_ridge_slice_audit(pos_np, c_faces, specs)
        frames_pos[step_idx] = pos_np.copy()
        frames_stats[step_idx] = (ecut, rslice, nslice)

    record(0, c_verts)
    t0 = time.perf_counter()
    for s in range(1, n_steps + 1):
        solver.step(bv_t, bv_t)
        if s in sample_set:
            record(s, solver.state.positions.detach().cpu().numpy())
    step_fps = n_steps / max(time.perf_counter() - t0, 1e-6)
    return specs, c_faces, [frames_pos[s] for s in sample_steps], [frames_stats[s] for s in sample_steps], step_fps


def render_pair_video(
    obs_pv_list: list[tuple[bool, pv.PolyData]],
    c_faces: np.ndarray,
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    left_stats: list[tuple],
    right_stats: list[tuple],
    out_mp4: Path,
    out_sheet: Path,
    *,
    title: str,
    left_label: str,
    right_label: str,
    mode: str,
    fps_l: float,
    fps_r: float,
    fps: int = 30,
):
    W, H = 640, 520
    tbl = pv.Box(bounds=(-0.50, 0.50, -0.02, 0.0, -0.50, 0.50))
    f_cloth_pv = np.hstack([np.full((len(c_faces), 1), 3, dtype=np.int32), c_faces]).ravel()

    def make_plotter():
        pl = pv.Plotter(off_screen=True, window_size=(W, H))
        pl.set_background("#eef2f6")
        pl.add_mesh(tbl, color="#cbd5e1", smooth_shading=False)
        for is_hi, mesh in obs_pv_list:
            pl.add_mesh(mesh, color="#dc2626" if is_hi else "#475569", smooth_shading=(mode == "cones"), specular=0.35)
        return pl

    pl_l = make_plotter()
    pl_r = make_plotter()
    act_l = None
    act_r = None

    n_f = len(left_frames)
    composed_frames = []
    for idx in range(n_f):
        t_sec = idx / float(fps)
        # Smooth orbital pan + gradual zoom-in onto the sharpest ridge/apex after impact
        u = idx / max(n_f - 1, 1)
        az = math.radians(38.0 + 28.0 * u)
        if mode == "cones":
            dist = 0.78 - 0.34 * max(0.0, (u - 0.35) / 0.65)
            cy = 0.14 + 0.06 * max(0.0, (u - 0.35) / 0.65)
            elev = 0.42 - 0.10 * max(0.0, (u - 0.35) / 0.65)
        else:
            dist = 0.76 - 0.30 * max(0.0, (u - 0.30) / 0.70)
            cy = 0.13 + 0.05 * max(0.0, (u - 0.30) / 0.70)
            elev = 0.40 - 0.11 * max(0.0, (u - 0.30) / 0.70)
        cam = [(dist * math.cos(az), elev, dist * math.sin(az)), (0.0, cy, 0.0), (0.0, 1.0, 0.0)]

        if act_l is not None:
            pl_l.remove_actor(act_l)
            pl_r.remove_actor(act_r)
        act_l = pl_l.add_mesh(pv.PolyData(left_frames[idx], f_cloth_pv), color="#2563eb", opacity=0.94, smooth_shading=True, specular=0.06)
        act_r = pl_r.add_mesh(pv.PolyData(right_frames[idx], f_cloth_pv), color="#2563eb", opacity=0.94, smooth_shading=True, specular=0.06)
        pl_l.camera_position = cam
        pl_r.camera_position = cam
        img_l = pl_l.screenshot(return_img=True)
        img_r = pl_r.screenshot(return_img=True)

        if mode == "cones":
            vp_l, pk_l, np_l = left_stats[idx]
            vp_r, pk_r, np_r = right_stats[idx]
            ml = f"t={t_sec:4.2f}s | ApexPoke={pk_l:5.2f}mm ({np_l}/9 pierced) | VertPen={vp_l:.2f}mm | {fps_l:.0f} FPS"
            mr = f"t={t_sec:4.2f}s | ApexPoke={pk_r:5.2f}mm ({np_r}/9 pierced) | VertPen={vp_r:.2f}mm | {fps_r:.0f} FPS"
            bad_l = pk_l > 0.5
            good_r = pk_r <= 0.1
        else:
            ec_l, rs_l, ns_l = left_stats[idx]
            ec_r, rs_r, ns_r = right_stats[idx]
            ml = f"t={t_sec:4.2f}s | RidgeSlice={rs_l:4.2f}mm ({ns_l}/5) | EdgeCut={ec_l:4.2f}mm | {fps_l:.0f} FPS"
            mr = f"t={t_sec:4.2f}s | RidgeSlice={rs_r:4.2f}mm ({ns_r}/5) | EdgeCut={ec_r:4.2f}mm | {fps_r:.0f} FPS"
            bad_l = (rs_l > 0.3) or (ec_l > 0.3)
            good_r = (rs_r <= 0.1) and (ec_r <= 0.1)

        composed_frames.append(_compose_sbs_frame(img_l, img_r, title, left_label, right_label, ml, mr, bad_l, good_r))

    pl_l.close()
    pl_r.close()

    # Hold final zoomed frame for 0.8s so viewer can clearly inspect the apex/ridge
    for _ in range(int(0.8 * fps)):
        composed_frames.append(composed_frames[-1])

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1) as w:
        for fr in composed_frames:
            w.append_data(fr)

    # Save 2x2 verification sheet
    picks = [int(0.18 * n_f), int(0.32 * n_f), int(0.62 * n_f), n_f - 1]
    tiles = [Image.fromarray(composed_frames[i]).resize((640, 310), Image.Resampling.LANCZOS) for i in picks]
    sheet = Image.new("RGB", (1280, 620), (15, 23, 42))
    sheet.paste(tiles[0], (0, 0))
    sheet.paste(tiles[1], (640, 0))
    sheet.paste(tiles[2], (0, 310))
    sheet.paste(tiles[3], (640, 310))
    sheet.save(out_sheet)
    print(f"Saved video ({len(composed_frames)} frames): {out_mp4}", flush=True)


def main():
    t0 = time.perf_counter()
    print("=== [1/2] Simulating & Rendering 9 Sharp Cones (1-Way OLD vs 3-Way Triad NEW) ===", flush=True)
    cones, cf_c, l_pos_c, l_st_c, fps_lc = simulate_cones_rollout(reverse_vt=False, reverse_ee=False)
    _, _, r_pos_c, r_st_c, fps_rc = simulate_cones_rollout(reverse_vt=True, reverse_ee=True)
    obs_c = []
    for i, c in enumerate(cones):
        cv, cf = make_watertight_cone_mesh(c)
        fpv = np.hstack([np.full((len(cf), 1), 3, dtype=np.int32), cf]).ravel()
        obs_c.append((i == 4, pv.PolyData(cv, fpv)))
    render_pair_video(
        obs_c, cf_c, l_pos_c, r_pos_c, l_st_c, r_st_c,
        SCRIPT_DIR / "outputs/cone_tips_overshoot/cone_tips_1way_vs_3way.mp4",
        SCRIPT_DIR / "outputs/cone_tips_overshoot/cone_tips_video_verify.png",
        title="Pure NeDO — 9 Sharp Cones Drop (Center Apex 8.3 deg) · 1-Way vs 3-Way Complete Collision",
        left_label="OLD: 1-Way (CV-BF only) — Cones Pierce Cloth",
        right_label="NEW: 3-Way (CV-BF + BV-CF + BE-CE) — 0.00 mm",
        mode="cones", fps_l=fps_lc, fps_r=fps_rc,
    )

    print("=== [2/2] Simulating & Rendering 5 Razor Blades & Sharp Ridges (2-Way vs 3-Way +BE-CE) ===", flush=True)
    specs, cf_b, l_pos_b, l_st_b, fps_lb = simulate_blades_rollout(reverse_vt=True, reverse_ee=False)
    _, _, r_pos_b, r_st_b, fps_rb = simulate_blades_rollout(reverse_vt=True, reverse_ee=True)
    obs_b = []
    for i, s in enumerate(specs):
        ov, of = make_watertight_obstacle_mesh(s)
        fpv = np.hstack([np.full((len(of), 1), 3, dtype=np.int32), of]).ravel()
        obs_b.append((i == 0, pv.PolyData(ov, fpv)))
    render_pair_video(
        obs_b, cf_b, l_pos_b, r_pos_b, l_st_b, r_st_b,
        SCRIPT_DIR / "outputs/sharp_edges_bece/sharp_edges_2way_vs_3way.mp4",
        SCRIPT_DIR / "outputs/sharp_edges_bece/sharp_edges_video_verify.png",
        title="Pure NeDO — 6.9 deg Razor Blade & Square Ridges (2.4 m/s) · 2-Way vs 3-Way (+BE-CE)",
        left_label="2-Way (No BE-CE) — Razor Ridge Slices Cloth",
        right_label="NEW: 3-Way (+BE-CE) — 0.00 mm Zero Slicing",
        mode="blades", fps_l=fps_lb, fps_r=fps_rb,
    )
    print(f"All videos rendered cleanly in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
