"""Batch Isaac Sim RTX + DLSS renderer and 2x3 multi-category showcase compositor.

Renders 6 distinct DexGarmentLab garment categories via render_isaac_gam_cloth.py,
then composites:
  1. multi_garment_6cat_showcase.mp4  (1920x840 @ 30fps synchronized 2x3 showcase)
  2. multi_garment_6cat_gallery.png   (6-category Before / Mid-Fold / Final Settled comparison sheet)
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paths import WORK_ROOT
OUT_ROOT = Path(os.environ.get("OUT_ROOT", str(WORK_ROOT / "outputs" / "multi_garment_bench")))
from paths import ISAAC_PYTHON as ISAAC_PY

SHOWCASE_ITEMS = [
    ("03_hoodie_thlc009",  "Hoodie (THLC_009)",       "tops",     "0.24,0.50,0.36"),
    ("04_tshirt_tnsc043",  "T-Shirt (TNSC_043)",      "tops",     "0.20,0.46,0.72"),
    ("05_jacket_tclo006",  "Open Jacket (TCLO_006)",  "tops",     "0.56,0.24,0.34"),
    ("06_vest_tcnc029",    "Vest (TCNC_029)",         "nosleeve", "0.78,0.58,0.20"),
    ("07_trousers_pl001",  "Trousers (PL_001)",       "trousers", "0.22,0.32,0.48"),
    ("09_dress_dlls008",   "Long Dress (DLLS_008)",   "dress",    "0.72,0.26,0.42"),
]


def load_font(size: int, bold: bool = False):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p, size) if os.path.exists(p) else ImageFont.load_default()


def read_mp4_frames(mp4_path: Path, target_size: tuple[int, int]) -> list[np.ndarray]:
    gen = imageio_ffmpeg.read_frames(str(mp4_path))
    meta = next(gen)
    w, h = meta["size"]
    frames = []
    for raw in gen:
        im = Image.frombytes("RGB", (w, h), raw).resize(target_size, Image.Resampling.LANCZOS)
        frames.append(np.asarray(im, dtype=np.uint8))
    return frames


def main():
    t0 = time.perf_counter()
    # Load benchmark metrics for overlay badges
    bench_map = {}
    bench_json = OUT_ROOT / "benchmark_results.json"
    if bench_json.exists():
        for rec in json.loads(bench_json.read_text(encoding="utf-8")):
            bench_map[rec["id"]] = rec

    # 1. Render each category with Isaac Sim RayTracedLighting + IndirectDiffuse + AO + DLSS Quality
    mp4_paths = []
    for gid, label, ftype, color in SHOWCASE_ITEMS:
        usda = OUT_ROOT / f"{gid}_fold.usda"
        npz = OUT_ROOT / f"rollout_{gid}.npz"
        mp4 = OUT_ROOT / f"{gid}_isaac_pip.mp4"
        kf = OUT_ROOT / f"{gid}_isaac_keyframes.png"
        if not usda.exists() or not npz.exists():
            raise FileNotFoundError(f"Missing USD/NPZ for {gid}: {usda}")

        env = os.environ.copy()
        env.update({
            "OUT_DIR": str(OUT_ROOT),
            "USDA_PATH": str(usda),
            "ROLLOUT_NPZ": str(npz),
            "OUT_MP4_PATH": str(mp4),
            "OUT_KEYFRAMES_PATH": str(kf),
            "GARMENT_LABEL": label,
            "FOLD_TYPE": ftype,
            "CLOTH_COLOR": color,
            "RENDER_MODE": "RayTracedLighting",
            "USE_OMNIPBR": "1",
        })
        if os.environ.get("SKIP_EXISTING", "0") == "1" and mp4.exists():
            print(f">>> Reusing existing [{gid}] -> {mp4.name}", flush=True)
            mp4_paths.append((gid, label, mp4))
            continue
        print(f"\n>>> Rendering [{gid}] {label} via Isaac Sim RTX + DLSS ...", flush=True)
        t_r = time.perf_counter()
        proc = subprocess.run(
            [ISAAC_PY, str(WORK_ROOT / "render_isaac_gam_cloth.py")],
            cwd=str(WORK_ROOT), env=env, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(f"[RENDER ERROR {gid}] rc={proc.returncode}\n{proc.stderr[-1000:]}", flush=True)
            raise RuntimeError(f"Isaac Sim render failed for {gid}")
        print(f"<<< Finished [{gid}] in {time.perf_counter()-t_r:.1f}s -> {mp4.name}", flush=True)
        mp4_paths.append((gid, label, mp4))

    # 2. Composite 2x3 synchronized showcase video (1920x840 @ 30fps)
    tile_w, tile_h = 640, 400
    all_frames = [read_mp4_frames(mp4, (tile_w, tile_h)) for _, _, mp4 in mp4_paths]
    max_n = max(len(fr) for fr in all_frames)

    out_vid = OUT_ROOT / "multi_garment_6cat_showcase.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(out_vid), (1920, 840), fps=30.0, codec="libx264", quality=8,
        output_params=["-pix_fmt", "yuv420p"],
    )
    writer.send(None)
    font_hdr = load_font(20, True)
    font_sub = load_font(14, True)

    for fi in range(max_n):
        canvas = Image.new("RGB", (1920, 840), (15, 23, 42))
        dr = ImageDraw.Draw(canvas, "RGBA")
        dr.text(
            (20, 9),
            f"100% Pure NeDO + Real XHand True-Newton Force Control (~4.4 N/finger) | 6-Category Regression ({fi/30.0:.1f}s)",
            fill=(248, 250, 252, 255), font=font_hdr,
        )
        for idx, ((gid, label, _), frs) in enumerate(zip(mp4_paths, all_frames)):
            r, c = idx // 3, idx % 3
            x0, y0 = c * tile_w, 40 + r * tile_h
            fr = frs[min(fi, len(frs) - 1)]
            canvas.paste(Image.fromarray(fr), (x0, y0))
            rec = bench_map.get(gid)
            if rec:
                pr = rec.get("pinch_fn_med_r_n", 0.0)
                pl = rec.get("pinch_fn_med_l_n", 0.0)
                badge = f"{label} | Pinch {pr:.1f}/{pl:.1f}N | Area -{rec['area_reduce_pct']:.1f}% | Pen {rec['vis_pen_verts']}v"
                dr.rectangle([x0 + 6, y0 + 26, x0 + tile_w - 6, y0 + 48], fill=(15, 23, 42, 210))
                dr.text((x0 + 12, y0 + 29), badge, fill=(74, 242, 161, 255), font=font_sub)
        writer.send(np.asarray(canvas, dtype=np.uint8))
    writer.close()

    # 3. Build 6-category x 3-stage (Initial / Mid-Fold / Final Settled) Gallery Image
    gw, gh = 560, 350
    gallery = Image.new("RGB", (gw * 3, 50 + gh * 6), (15, 23, 42))
    gdr = ImageDraw.Draw(gallery, "RGBA")
    gdr.text(
        (20, 12),
        "6-Category True-Newton Force Folding Gallery (Pure NeDO + XHand ~4.4 N/finger): Initial  |  Mid-Fold Pinch  |  Final Settled (0.00 N)",
        fill=(248, 250, 252, 255), font=font_hdr,
    )
    for row, ((gid, label, _), frs) in enumerate(zip(mp4_paths, all_frames)):
        n = len(frs)
        pick = [0, int(0.55 * (n - 1)), n - 1]
        rec = bench_map.get(gid)
        for col, pi in enumerate(pick):
            im = Image.fromarray(frs[pi]).resize((gw, gh), Image.Resampling.LANCZOS)
            gallery.paste(im, (col * gw, 50 + row * gh))
        if rec:
            pr = rec.get("pinch_fn_med_r_n", 0.0)
            pl = rec.get("pinch_fn_med_l_n", 0.0)
            pk = max(rec.get("pinch_fn_peak_r_n", 0.0), rec.get("pinch_fn_peak_l_n", 0.0))
            tag = (
                f"{label}  |  Pinch {pr:.2f}/{pl:.2f}N (Peak {pk:.2f}N)  |  {rec['sim_fps_30hz']:.1f} sim-fps  |  "
                f"Area -{rec['area_reduce_pct']:.1f}%  |  MaxY {rec['final_max_y_cm']:.1f}cm  |  RelFn {rec.get('rel_tail_max_fn_n', 0.0):.2f}N  |  Pen {rec['vis_pen_verts']}v/{rec['vis_pen_max_mm']:.2f}mm"
            )
            gdr.rectangle([8, 50 + row * gh + gh - 28, gw * 3 - 8, 50 + row * gh + gh - 4], fill=(15, 23, 42, 215))
            gdr.text((16, 50 + row * gh + gh - 25), tag, fill=(74, 242, 161, 255), font=font_sub)

    out_gal = OUT_ROOT / "multi_garment_6cat_gallery.png"
    gallery.save(out_gal)
    print(f"\nALL RENDERING COMPLETE in {time.perf_counter()-t0:.1f}s!\n  Showcase MP4: {out_vid}\n  Gallery PNG:  {out_gal}", flush=True)


if __name__ == "__main__":
    main()
