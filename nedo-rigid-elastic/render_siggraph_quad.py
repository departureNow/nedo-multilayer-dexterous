"""Render 2x2 Quad-Panel Diagnostic Video (1920x1080 @ 30 fps) for the 4 SIGGRAPH Rigid-Soft Benchmarks.

Highlights inverted tetrahedra (bright crimson) & rigid-soft penetration (orange-red) directly on elastic meshes,
with per-panel live HUD showing Solver FPS, inverted tet %, and max penetration (mm).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "siggraph_bench"
OUT_MP4 = OUT_DIR / "siggraph_rigid_soft_4panel.mp4"
OUT_GRID = OUT_DIR / "siggraph_rigid_soft_keyframes.png"

CASES = [
    ("hydraulic_press",   [(0.0, 0.34, 1.05), (0.0, 0.22, 0.0), (0.0, 1.0, 0.0)]),
    ("roller_wringer",    [(0.0, 0.44, 1.15), (0.0, 0.30, 0.0), (0.0, 1.0, 0.0)]),
    ("hopper_avalanche",  [(0.55, 0.62, 1.10), (0.0, 0.24, 0.0), (0.0, 1.0, 0.0)]),
    ("cannonball_impact", [(0.15, 0.42, 1.15), (0.08, 0.16, 0.0), (0.0, 1.0, 0.0)]),
]


def load_font(size: int, bold: bool = False):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p, size) if os.path.exists(p) else ImageFont.load_default()


def faces_to_pv(faces: np.ndarray) -> np.ndarray:
    n = len(faces)
    return np.hstack([np.full((n, 1), 3, dtype=np.int32), faces.astype(np.int32)]).ravel()


def color_elastic_vertices(pen_mm: np.ndarray, inv_v: np.ndarray) -> np.ndarray:
    """Base cyan-teal elastic body; penetration -> bright orange-red; inverted tets -> vivid magenta-red."""
    n = len(pen_mm)
    rgb = np.zeros((n, 3), dtype=np.uint8)
    # Base pleasing soft-body teal (#38bdf8)
    rgb[:, 0] = 56
    rgb[:, 1] = 189
    rgb[:, 2] = 248
    # Penetration heatmap (0..8 mm -> orange-red)
    t_pen = np.clip(pen_mm / 6.0, 0.0, 1.0)
    rgb[:, 0] = np.clip(rgb[:, 0] * (1 - t_pen) + 255 * t_pen, 0, 255).astype(np.uint8)
    rgb[:, 1] = np.clip(rgb[:, 1] * (1 - t_pen) + 90 * t_pen, 0, 255).astype(np.uint8)
    rgb[:, 2] = np.clip(rgb[:, 2] * (1 - t_pen) + 30 * t_pen, 0, 255).astype(np.uint8)
    # Inverted tets -> vivid crimson (#ef4444)
    mask_inv = inv_v > 0.5
    rgb[mask_inv] = [239, 35, 60]
    return rgb


def main():
    pv.OFF_SCREEN = True
    pw, ph = 960, 500
    datasets = []
    plotters = []
    e_meshes = []
    r_meshes = []

    for cname, cam in CASES:
        d = np.load(OUT_DIR / f"{cname}_rollout.npz")
        s = json.loads(str(d["summary_json"]))
        datasets.append((d, s))

        pl = pv.Plotter(off_screen=True, window_size=(pw, ph))
        pl.set_background("#f1f5f9", top="#cbd5e1")
        pl.enable_anti_aliasing("msaa")

        ef = faces_to_pv(d["surf_faces"])
        rf = faces_to_pv(d["rigid_faces"])
        em = pv.PolyData(d["elastic_pos"][0].copy(), ef)
        em["colors"] = color_elastic_vertices(d["pen_mm"][0], d["inv_v"][0])
        rm = pv.PolyData(d["rigid_pos"][0].copy(), rf)

        pl.add_mesh(em, scalars="colors", rgb=True, smooth_shading=True, specular=0.35, specular_power=25)
        pl.add_mesh(rm, color="#475569", smooth_shading=False, opacity=0.72, specular=0.6, specular_power=40)
        pl.camera_position = cam
        plotters.append(pl)
        e_meshes.append(em)
        r_meshes.append(rm)

    n_frames = max(len(d["elastic_pos"]) for d, _ in datasets)
    fonts = {
        "title": load_font(20, bold=True),
        "panel": load_font(15, bold=True),
        "hud": load_font(13, bold=True),
        "foot": load_font(14, bold=False),
    }

    writer = imageio_ffmpeg.write_frames(
        str(OUT_MP4), (1920, 1080), fps=30.0, codec="libx264", quality=8,
        output_params=["-pix_fmt", "yuv420p"],
    )
    writer.send(None)

    key_idx = int(n_frames * 0.55)
    key_img = None

    for fi in range(n_frames):
        canvas = Image.new("RGB", (1920, 1080), (15, 23, 42))
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.text((20, 10), "SIGGRAPH Rigid-Soft Coupling Stress-Test Suite (Unified NeDO GPU) | Red = Inverted Tets / Penetration Heatmap", fill=(241, 245, 249, 255), font=fonts["title"])

        for k, ((d, s), pl, em, rm) in enumerate(zip(datasets, plotters, e_meshes, r_meshes)):
            idx = min(fi, len(d["elastic_pos"]) - 1)
            pl.clear_actors()
            em = pv.PolyData(d["elastic_pos"][idx].copy(), faces_to_pv(d["surf_faces"]))
            em["colors"] = color_elastic_vertices(d["pen_mm"][idx], d["inv_v"][idx])
            rm = pv.PolyData(d["rigid_pos"][idx].copy(), faces_to_pv(d["rigid_faces"]))
            pl.add_mesh(em, scalars="colors", rgb=True, smooth_shading=True, specular=0.35, specular_power=25)
            pl.add_mesh(rm, color="#475569", smooth_shading=False, opacity=0.72, specular=0.6, specular_power=40)
            img = pl.screenshot(return_img=True)
            x0 = (k % 2) * 960
            y0 = 44 + (k // 2) * 500
            canvas.paste(Image.fromarray(img), (x0, y0))

            # Panel badge + live diagnostic HUD
            draw.rounded_rectangle([x0 + 10, y0 + 8, x0 + 560, y0 + 36], radius=5, fill=(15, 23, 42, 210))
            draw.text((x0 + 18, y0 + 13), s["title"], fill=(248, 250, 252, 255), font=fonts["panel"])

            cur_pen = float(d["pen_mm"][idx].max())
            cur_inv = float(d["inv_v"][idx].mean() * 100.0)
            cur_fps = float(d["solver_fps"][idx])
            hud_txt = f"{cur_fps:5.1f} FPS | {s['n_verts']}V/{s['n_tets']}T | Pen:{cur_pen:4.1f}mm | InvV:{cur_inv:4.1f}%"
            draw.rounded_rectangle([x0 + 10, y0 + 462, x0 + 530, y0 + 490], radius=5, fill=(15, 23, 42, 215))
            col_hud = (248, 113, 113, 255) if (cur_pen > 8.0 or cur_inv > 2.0) else (74, 242, 161, 255)
            draw.text((x0 + 18, y0 + 468), hud_txt, fill=col_hud, font=fonts["hud"])

        draw.line([(960, 44), (960, 1044)], fill=(51, 65, 85, 255), width=2)
        draw.line([(0, 544), (1920, 544)], fill=(51, 65, 85, 255), width=2)
        draw.text((20, 1052), f"Frame {fi:03d}/{n_frames-1:03d} ({fi/30.0:.2f}s) | Cyan = Healthy Elastic | Orange = Rigid-Soft Penetration | Crimson = Inverted Tetrahedra (det F <= 0)", fill=(148, 163, 184, 255), font=fonts["foot"])

        arr = np.asarray(canvas, dtype=np.uint8)
        writer.send(arr)
        if fi == key_idx:
            key_img = canvas.copy()

    writer.close()
    for pl in plotters:
        pl.close()
    if key_img is not None:
        key_img.save(str(OUT_GRID))
    print(f"Saved 2x2 SIGGRAPH diagnostic video: {OUT_MP4} ({n_frames} frames @ 30 fps)", flush=True)


if __name__ == "__main__":
    main()
