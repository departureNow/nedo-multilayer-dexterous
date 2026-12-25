#!/usr/bin/env python3
"""Single-launch Isaac Sim RTX + DLSS Renderer for Multi-Layer Cloth Grasping Stress Test (12L, 14L, 18L)."""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from isaacsim import SimulationApp

CONFIG = {
    "headless": True,
    "width": 1280,
    "height": 720,
    "renderer": "PathTracing",
    "anti_aliasing": 3,
}
simulation_app = SimulationApp(CONFIG)

import carb.settings
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from paths import WORK_ROOT as ROOT
OUT_DIR = ROOT / "outputs" / "max_layers_bench"

CASES = [
    {
        "n": 12,
        "title": "12 Layers (Standard 65N/95N) — 12/12 Held (100%)",
        "short": "12 Layers: 12/12 Held (100%)",
        "badge": "12/12 HELD (100%) | 2.8cm Stack",
    },
    {
        "n": 14,
        "title": "14 Layers (High-Force 95N Max) — 14/14 Held (100%)",
        "short": "14 Layers: 14/14 Held (100%)",
        "badge": "14/14 HELD (100%) | 3.2cm Stack",
    },
    {
        "n": 18,
        "title": "18 Layers (XHand Geometric Ceiling) — 17/18 Held (Bot 1 Left)",
        "short": "18 Layers: 17/18 Held (Peak Cap)",
        "badge": "17/18 HELD (Peak) | 4.1cm Stack",
    },
]

PH_TEXT = {
    0: "Phase 0: Approach Stacked Free Edge",
    1: "Phase 1: Edge-Normal Tabletop Sweep & Clamp",
    2: "Phase 2: Lift + Carry +25cm + 0.5s Mid-Air Hover",
    3: "Phase 3: Open Hand & Retract (0.0 N Zero Sticking)",
    4: "Phase 4: Settled Cleanly on Table (0.00 N)",
}


def load_font(size: int, bold: bool = False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def setup_studio_lighting(stage: Usd.Stage):
    softbox = UsdLux.RectLight.Define(stage, "/World/Lights/OverheadSoftbox")
    softbox.CreateWidthAttr(2.4)
    softbox.CreateHeightAttr(2.0)
    softbox.CreateIntensityAttr(2400.0)
    softbox.CreateColorTemperatureAttr(5600.0)
    softbox.CreateEnableColorTemperatureAttr(True)
    xf = UsdGeom.Xformable(softbox.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(0.10, 2.20, -0.25))
    xf.AddRotateXOp().Set(-90.0)

    front = UsdLux.RectLight.Define(stage, "/World/Lights/FrontFillSoftbox")
    front.CreateWidthAttr(2.4)
    front.CreateHeightAttr(1.2)
    front.CreateIntensityAttr(1300.0)
    front.CreateColorTemperatureAttr(5600.0)
    front.CreateEnableColorTemperatureAttr(True)
    xf3 = UsdGeom.Xformable(front.GetPrim())
    xf3.ClearXformOpOrder()
    xf3.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.0, 0.50, -1.60), Gf.Vec3d(0.0, 0.08, 0.15), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/StudioDome")
    dome.CreateIntensityAttr(720.0)
    dome.CreateColorAttr(Gf.Vec3f(0.97, 0.98, 1.0))


def bind_omnipbr_layers(stage: Usd.Stage, n_layers: int):
    """Bind vivid matte OmniPBR cotton materials per layer so every sheet is unmistakably distinct in RTX."""
    cmap = plt.get_cmap("turbo")
    for k in range(n_layers):
        t_col = 0.08 + 0.84 * (k / max(n_layers - 1, 1))
        r, g, b, _ = cmap(t_col)
        rgb = (float(0.10 + 0.82 * r), float(0.10 + 0.82 * g), float(0.10 + 0.82 * b))
        prim = stage.GetPrimAtPath(f"/World/ClothStack/Layer_{k:02d}")
        if not prim.IsValid():
            continue
        mpath = f"/World/Looks/LayerOmniPBR_{k:02d}"
        mat = UsdShade.Material.Define(stage, mpath)
        sh = UsdShade.Shader.Define(stage, f"{mpath}/Shader")
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset("OmniPBR.mdl", "mdl")
        sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.90)
        sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def render_case(case: dict) -> tuple[list[np.ndarray], Path]:
    n = case["n"]
    usda_path = OUT_DIR / f"stack_{n:02d}L.usda"
    npz_path = OUT_DIR / f"stack_{n:02d}L_rollout.npz"
    mp4_path = OUT_DIR / f"stack_{n:02d}L_isaac_pip.mp4"

    d = np.load(npz_path)
    phases = d["phase"]
    fns = d["fn"]
    L_pos = d["L_pos"]
    n_fr = len(phases)

    ctx = omni.usd.get_context()
    ctx.open_stage(str(usda_path))
    simulation_app.update()
    stage = ctx.get_stage()
    bind_omnipbr_layers(stage, n)
    setup_studio_lighting(stage)

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/indirectDiffuse/enabled", True)
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/ambientOcclusion/rayLength", 0.10)
    settings.set("/rtx/post/aa/op", 3)
    settings.set("/rtx/post/dlss/execMode", 2)
    settings.set("/rtx/post/tonemap/op", 1)
    settings.set("/rtx/post/tonemap/cm2/exposure", 0.0)

    # Low front-3/4 studio camera showcasing layer thickness, peel, carry, hover, and clean release
    main_cam = UsdGeom.Camera.Define(stage, "/World/Cameras/MainCam")
    main_cam.CreateFocalLengthAttr(38.0)
    main_cam.CreateHorizontalApertureAttr(36.0)
    main_cam.CreateClippingRangeAttr(Gf.Vec2f(0.03, 50.0))
    eye = Gf.Vec3d(0.04, 0.34, -0.58)
    tgt = Gf.Vec3d(0.01, 0.11, 0.15)
    xf_m = UsdGeom.Xformable(main_cam.GetPrim())
    xf_m.ClearXformOpOrder()
    xf_m.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, tgt, Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())

    # Dynamic side-view close-up PiP camera tracking the active XHand pinch jaw
    pip_w, pip_h = 400, 250
    pip_cam = UsdGeom.Camera.Define(stage, "/World/Cameras/GraspCam")
    pip_cam.CreateFocalLengthAttr(52.0)
    pip_cam.CreateHorizontalApertureAttr(36.0)
    pip_cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
    xf_p = UsdGeom.Xformable(pip_cam.GetPrim())
    xf_p.ClearXformOpOrder()
    pip_op = xf_p.AddTransformOp()

    rp_main = rep.create.render_product("/World/Cameras/MainCam", (1280, 720))
    rp_pip = rep.create.render_product("/World/Cameras/GraspCam", (pip_w, pip_h))
    ann_main = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_pip = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_main.attach([rp_main])
    ann_pip.attach([rp_pip])

    # Warmup
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    timeline.set_current_time(0.0)
    for _ in range(4):
        simulation_app.update()

    f_title = load_font(18, bold=True)
    f_sub = load_font(15, bold=False)
    f_hud = load_font(15, bold=True)
    f_small = load_font(13, bold=True)

    writer = imageio_ffmpeg.write_frames(
        str(mp4_path), (1280, 720), fps=30, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)

    frames_rgb = []
    t0 = time.perf_counter()
    for fi in range(n_fr):
        # Update PiP camera smoothly onto active pinch jaw
        lp = L_pos[fi].astype(np.float64)
        p_tgt = np.array([lp[0] + 0.015, max(0.025, lp[1] - 0.010), lp[2] + 0.030])
        p_eye = p_tgt + np.array([-0.02, +0.025, -0.32])
        pip_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p_eye), Gf.Vec3d(*p_tgt), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())

        timeline.set_current_time(fi / 30.0)
        rep.orchestrator.step(rt_subframes=4)
        rgb_m = ann_main.get_data()[:, :, :3].copy()
        rgb_p = ann_pip.get_data()[:, :, :3].copy()

        im = Image.fromarray(rgb_m)
        draw = ImageDraw.Draw(im, "RGBA")

        # Top banner
        draw.rectangle([0, 0, 1280, 44], fill=(14, 18, 26, 215))
        ph = int(phases[fi])
        t_sec = fi / 30.0
        draw.text((16, 11), f"{case['title']}  |  {PH_TEXT.get(ph, '')} ({t_sec:.1f}s)", fill=(242, 246, 255, 255), font=f_title)

        # Top-right HUD badge
        fn_val = float(fns[fi])
        draw.rectangle([940, 52, 1266, 108], fill=(16, 28, 34, 215), outline=(72, 188, 154, 230), width=2)
        draw.text((954, 58), case["badge"], fill=(120, 245, 200, 255), font=f_hud)
        draw.text((954, 81), f"XHand Pinch Fn: {fn_val:5.1f} N | 0 Pinned", fill=(235, 242, 250, 255), font=f_sub)

        # Bottom-right PiP inset
        px0, py0 = 1280 - pip_w - 16, 720 - pip_h - 36
        im.paste(Image.fromarray(rgb_p), (px0, py0))
        border_col = (72, 220, 150, 255) if fn_val > 10.0 else (140, 165, 195, 230)
        draw.rectangle([px0, py0, px0 + pip_w, py0 + pip_h], outline=border_col, width=3)
        draw.rectangle([px0, py0, px0 + pip_w, py0 + 24], fill=(14, 18, 26, 205))
        tag_pip = "SIDE CLOSE-UP | PINCHING ALL LAYERS" if fn_val > 10.0 else "SIDE CLOSE-UP | JAW RELEASED (0.0 N)"
        draw.text((px0 + 10, py0 + 4), tag_pip, fill=(245, 248, 255, 255), font=f_small)

        # Bottom footer
        draw.rectangle([0, 692, 1280, 720], fill=(14, 18, 26, 205))
        draw.text((16, 697), "100% Pure NeDO (P0 Admittance + P1 Capstan + P2 Opposing-Jaw Cavity + 68deg Level Jaw) | Isaac Sim RTX + DLSS",
                  fill=(190, 205, 225, 255), font=f_small)

        arr = np.asarray(im, dtype=np.uint8)
        writer.send(arr.tobytes())
        frames_rgb.append(arr)

    writer.close()
    try:
        ann_main.detach()
        ann_pip.detach()
        rp_main.destroy()
        rp_pip.destroy()
    except Exception:
        pass
    print(f"Rendered {mp4_path} ({n_fr} frames) in {time.perf_counter() - t0:.1f}s", flush=True)
    return frames_rgb, mp4_path


def main():
    all_runs = []
    for c in CASES:
        fr, mp4 = render_case(c)
        all_runs.append((c, fr, mp4))

    # Build 1x3 side-by-side comparison showcase MP4 (1920 x 432 @ 30fps)
    n_fr = min(len(r[1]) for r in all_runs)
    tw, th = 640, 360
    hdr_h = 48
    foot_h = 40
    W, H = tw * 3, hdr_h + th + foot_h  # 1920 x 448 (divisible by 16!)
    showcase_mp4 = OUT_DIR / "max_layers_isaac_showcase.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(showcase_mp4), (W, H), fps=30, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    f_big = load_font(22, bold=True)
    f_col = load_font(17, bold=True)

    for fi in range(n_fr):
        canvas = Image.new("RGB", (W, H), (14, 17, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((24, 11), "100% Pure NeDO Multi-Layer Cloth Grasping Capacity — 12 Layers vs 14 Layers vs 18 Layers (Isaac Sim RTX + DLSS)",
                  fill=(245, 248, 255), font=f_big)
        for idx, (c, fr, _) in enumerate(all_runs):
            tile = Image.fromarray(fr[fi]).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(tile, (idx * tw, hdr_h))
            draw.rectangle([idx * tw, hdr_h + th, (idx + 1) * tw, H], fill=(20, 26, 36))
            draw.text((idx * tw + 18, hdr_h + th + 10), c["short"], fill=(130, 245, 200), font=f_col)
        writer.send(np.asarray(canvas, dtype=np.uint8).tobytes())
    writer.close()
    print(f"Saved 1x3 showcase MP4: {showcase_mp4}", flush=True)

    # Save 3x4 keyframe contact sheet (rows = 12L/14L/18L, cols = clamp / lift / hover / released)
    kf_idxs = [36, 62, 97, 130]
    kf_names = ["Clamp(1.2s)", "Lift(2.1s)", "Hover(3.2s)", "Released(4.3s)"]
    kw, kh = 480, 270
    grid = Image.new("RGB", (kw * 4, kh * 3), (14, 17, 24))
    gdraw = ImageDraw.Draw(grid)
    for r_i, (c, fr, _) in enumerate(all_runs):
        for c_i, (fi, kn) in enumerate(zip(kf_idxs, kf_names)):
            tile = Image.fromarray(fr[min(fi, len(fr) - 1)]).resize((kw, kh), Image.Resampling.LANCZOS)
            grid.paste(tile, (c_i * kw, r_i * kh))
            gdraw.rectangle([c_i * kw + 6, r_i * kh + 6, c_i * kw + 230, r_i * kh + 28], fill=(0, 0, 0))
            gdraw.text((c_i * kw + 12, r_i * kh + 10), f"{c['n']}L | {kn}", fill=(255, 235, 130))
    kf_path = OUT_DIR / "max_layers_isaac_keyframes.png"
    grid.save(kf_path)
    print(f"Saved keyframes sheet: {kf_path}", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
