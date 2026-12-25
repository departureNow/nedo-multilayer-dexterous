#!/usr/bin/env python3
"""Single-launch NVIDIA Isaac Sim RTX + DLSS Cinematic Renderer for:
  1. Stage 26: 9 Sharp Cones (1-Way OLD vs 3-Way Triad NEW)
  2. Stage 27: 5 Razor Blades & Sharp Ridges (2-Way No BE-CE vs 3-Way +BE-CE)

Produces two 1920x700 @ 30fps H.264 cinema-grade side-by-side RTX+DLSS videos + verification sheets.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from isaacsim import SimulationApp

CONFIG = {
    "headless": True,
    "width": 960,
    "height": 600,
    "renderer": "RayTracedLighting",
    "anti_aliasing": 3,
}
simulation_app = SimulationApp(CONFIG)

import carb.settings
import imageio_ffmpeg
import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from paths import WORK_ROOT as ROOT

SCENES = [
    {
        "usda": ROOT / "outputs/cone_tips_overshoot/cone_tips_compare.usda",
        "meta": ROOT / "outputs/cone_tips_overshoot/cone_tips_compare_meta.json",
        "mp4": ROOT / "outputs/cone_tips_overshoot/cone_tips_isaac_rtx_dlss.mp4",
        "sheet": ROOT / "outputs/cone_tips_overshoot/cone_tips_isaac_rtx_verify.png",
        "title": "100% Pure NeDO  ·  9 Sharp Cones Drop (Center Apex 8.3 deg)  |  Isaac Sim RTX + DLSS",
        "left_label": "OLD: 1-Way (CV-BF only) — 9/9 Cones Pierce Cloth",
        "right_label": "NEW: 3-Way Triad (CV-BF + BV-CF + BE-CE) — 0.00 mm",
        "footer": "CUDA-Graph Pure NeDO (Zero Retraining)  |  Exact Analytic Cone SDF & Apex-Triangle Poke-Through Audit  |  RTX RayTracedLighting + GI + AO + DLSS Quality",
    },
    {
        "usda": ROOT / "outputs/sharp_edges_bece/sharp_edges_compare.usda",
        "meta": ROOT / "outputs/sharp_edges_bece/sharp_edges_compare_meta.json",
        "mp4": ROOT / "outputs/sharp_edges_bece/sharp_edges_isaac_rtx_dlss.mp4",
        "sheet": ROOT / "outputs/sharp_edges_bece/sharp_edges_isaac_rtx_verify.png",
        "title": "100% Pure NeDO  ·  6.9 deg Razor Blade & 90 deg Square Ridges (2.4 m/s)  |  Isaac Sim RTX + DLSS",
        "left_label": "2-Way (No BE-CE) — Razor Ridge Slices Cloth",
        "right_label": "NEW: 3-Way Complete (+BE-CE) — 0.00 mm Zero Slicing",
        "footer": "CUDA-Graph Pure NeDO (Bridson/IPC 3-Way Triad)  |  41-Ray Ridge Slicing & Cloth-Edge Penetration Audit  |  RTX RayTracedLighting + GI + AO + DLSS Quality",
    },
]


def load_font(size: int, bold: bool = False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_omnipbr(stage: Usd.Stage, path: str, rgb: tuple[float, float, float], roughness: float, metallic: float):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset("OmniPBR.mdl", "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def bind_studio_materials(stage: Usd.Stage):
    mat_table = make_omnipbr(stage, "/World/Looks/TableStone", (0.76, 0.78, 0.81), roughness=0.58, metallic=0.0)
    mat_hero  = make_omnipbr(stage, "/World/Looks/AnodizedCrimson", (0.82, 0.10, 0.11), roughness=0.22, metallic=0.82)
    mat_obs   = make_omnipbr(stage, "/World/Looks/BrushedTitanium", (0.24, 0.28, 0.34), roughness=0.28, metallic=0.78)
    mat_cloth = make_omnipbr(stage, "/World/Looks/CobaltFabric", (0.14, 0.34, 0.74), roughness=0.86, metallic=0.0)

    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if p.endswith("/Table"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_table)
        elif p.endswith("/Hero"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_hero)
        elif p.endswith("/Cloth"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_cloth)
        elif "/Obs_" in p:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_obs)


def setup_cinematic_lights(stage: Usd.Stage, sep_x: float):
    # Twin matched 3-point softbox rigs above Left (-sep/2) and Right (+sep/2) stages for 100% identical illumination
    for tag, ox in (("L", -0.5 * sep_x), ("R", +0.5 * sep_x)):
        key = UsdLux.RectLight.Define(stage, f"/World/Lights/KeySoftbox_{tag}")
        key.CreateWidthAttr(1.4)
        key.CreateHeightAttr(1.2)
        key.CreateIntensityAttr(2400.0)
        key.CreateColorTemperatureAttr(5600.0)
        key.CreateEnableColorTemperatureAttr(True)
        xf = UsdGeom.Xformable(key.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(ox + 0.75, 1.35, 0.90), Gf.Vec3d(ox, 0.12, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)
        ).GetInverse())

        rim = UsdLux.RectLight.Define(stage, f"/World/Lights/RimWarm_{tag}")
        rim.CreateWidthAttr(1.2)
        rim.CreateHeightAttr(0.8)
        rim.CreateIntensityAttr(1500.0)
        rim.CreateColorTemperatureAttr(4300.0)
        rim.CreateEnableColorTemperatureAttr(True)
        xf2 = UsdGeom.Xformable(rim.GetPrim())
        xf2.ClearXformOpOrder()
        xf2.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(ox - 0.85, 0.90, -0.75), Gf.Vec3d(ox, 0.14, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)
        ).GetInverse())

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/StudioDome")
    dome.CreateIntensityAttr(650.0)
    dome.CreateColorAttr(Gf.Vec3f(0.96, 0.97, 1.0))


def render_one_scene(cfg: dict):
    meta = json.loads(cfg["meta"].read_text())
    mode = meta["mode"]
    sep_x = float(meta["sep_x"])
    n_fr = int(meta["n_frames"])
    fps = int(meta["fps"])
    fps_l = float(meta["fps_l"])
    fps_r = float(meta["fps_r"])
    l_stats = meta["left_stats"]
    r_stats = meta["right_stats"]

    ctx = omni.usd.get_context()
    ctx.open_stage(str(cfg["usda"]))
    simulation_app.update()
    stage = ctx.get_stage()
    bind_studio_materials(stage)
    setup_cinematic_lights(stage, sep_x)

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/indirectDiffuse/enabled", True)
    settings.set("/rtx/reflections/enabled", True)
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/ambientOcclusion/rayLength", 0.12)
    settings.set("/rtx/post/aa/op", 3)            # NVIDIA DLSS
    settings.set("/rtx/post/dlss/execMode", 2)    # DLSS Quality
    settings.set("/rtx/post/tonemap/op", 1)       # ACES Filmic
    settings.set("/rtx/post/tonemap/cm2/exposure", 0.0)

    cam_l = UsdGeom.Camera.Define(stage, "/World/Cameras/LeftCam")
    cam_r = UsdGeom.Camera.Define(stage, "/World/Cameras/RightCam")
    for c in (cam_l, cam_r):
        c.CreateFocalLengthAttr(42.0)
        c.CreateHorizontalApertureAttr(36.0)
        c.CreateClippingRangeAttr(Gf.Vec2f(0.02, 40.0))

    xf_l = UsdGeom.Xformable(cam_l.GetPrim()); xf_l.ClearXformOpOrder(); op_l = xf_l.AddTransformOp()
    xf_r = UsdGeom.Xformable(cam_r.GetPrim()); xf_r.ClearXformOpOrder(); op_r = xf_r.AddTransformOp()

    cam_w, cam_h = 958, 600
    rp_l = rep.create.render_product("/World/Cameras/LeftCam", (cam_w, cam_h))
    rp_r = rep.create.render_product("/World/Cameras/RightCam", (cam_w, cam_h))
    ann_l = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_r = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_l.attach([rp_l])
    ann_r.attach([rp_r])

    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    timeline.set_current_time(0.0)
    for _ in range(5):
        simulation_app.update()

    f_title = load_font(20, bold=True)
    f_badge = load_font(16, bold=True)
    f_hud = load_font(16, bold=True)
    f_foot = load_font(13, bold=False)

    top_h = 52
    bot_h = 68
    out_w = cam_w * 2 + 4  # 1920
    out_h = top_h + cam_h + bot_h  # 720

    writer = imageio_ffmpeg.write_frames(
        str(cfg["mp4"]), (out_w, out_h), fps=fps, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)

    composed_all = []
    t0 = time.perf_counter()
    for fi in range(n_fr):
        t_sec = fi / float(fps)
        u = fi / max(n_fr - 1, 1)
        # Cinematic smooth orbit & dolly-in onto the sharpest cone apex / razor ridge
        az = math.radians(36.0 + 30.0 * u)
        zoom = max(0.0, (u - 0.30) / 0.70)
        zoom_s = zoom * zoom * (3.0 - 2.0 * zoom)  # smoothstep
        if mode == "cones":
            dist = 0.86 - 0.42 * zoom_s
            elev = 0.44 - 0.14 * zoom_s
            tgt_y = 0.14 + 0.065 * zoom_s
        else:
            dist = 0.84 - 0.38 * zoom_s
            elev = 0.42 - 0.13 * zoom_s
            tgt_y = 0.13 + 0.055 * zoom_s

        dx = dist * math.cos(az)
        dz = dist * math.sin(az)
        op_l.Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(-0.5 * sep_x + dx, elev, dz), Gf.Vec3d(-0.5 * sep_x, tgt_y, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)
        ).GetInverse())
        op_r.Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(+0.5 * sep_x + dx, elev, dz), Gf.Vec3d(+0.5 * sep_x, tgt_y, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)
        ).GetInverse())

        timeline.set_current_time(t_sec)
        rep.orchestrator.step(rt_subframes=6)
        rgb_l = ann_l.get_data()[:, :, :3].copy()
        rgb_r = ann_r.get_data()[:, :, :3].copy()

        canvas = Image.new("RGB", (out_w, out_h), (14, 18, 26))
        canvas.paste(Image.fromarray(rgb_l), (0, top_h))
        canvas.paste(Image.fromarray(rgb_r), (cam_w + 4, top_h))
        draw = ImageDraw.Draw(canvas, "RGBA")

        # Divider
        draw.rectangle([cam_w, top_h, cam_w + 3, top_h + cam_h + 40], fill=(55, 65, 81, 255))
        # Top title
        draw.text((20, 14), cfg["title"], fill=(241, 245, 249, 255), font=f_title)

        if mode == "cones":
            vp_l, pk_l, np_l = l_stats[fi]
            vp_r, pk_r, np_r = r_stats[fi]
            bad_l = pk_l > 0.5
            good_r = pk_r <= 0.1
            ml = f"t = {t_sec:4.2f}s   |   ApexPoke = {pk_l:5.2f} mm ({int(np_l)}/9 pierced)   |   VertPen = {vp_l:.2f} mm   |   {fps_l:.0f} StepFPS"
            mr = f"t = {t_sec:4.2f}s   |   ApexPoke = {pk_r:5.2f} mm ({int(np_r)}/9 pierced)   |   VertPen = {vp_r:.2f} mm   |   {fps_r:.0f} StepFPS"
        else:
            ec_l, rs_l, ns_l = l_stats[fi]
            ec_r, rs_r, ns_r = r_stats[fi]
            bad_l = (rs_l > 0.3) or (ec_l > 0.3)
            good_r = (rs_r <= 0.1) and (ec_r <= 0.1)
            ml = f"t = {t_sec:4.2f}s   |   RidgeSlice = {rs_l:4.2f} mm ({int(ns_l)}/5 sliced)   |   EdgeCut = {ec_l:4.2f} mm   |   {fps_l:.0f} StepFPS"
            mr = f"t = {t_sec:4.2f}s   |   RidgeSlice = {rs_r:4.2f} mm ({int(ns_r)}/5 sliced)   |   EdgeCut = {ec_r:4.2f} mm   |   {fps_r:.0f} StepFPS"

        # Auto-sized badges
        bb_l = draw.textbbox((0, 0), cfg["left_label"], font=f_badge)
        bw_l = (bb_l[2] - bb_l[0]) + 24
        draw.rounded_rectangle([16, top_h + 14, 16 + bw_l, top_h + 46], radius=7,
                               fill=(135, 24, 28, 225) if bad_l else (24, 34, 48, 215))
        draw.text((28, top_h + 21), cfg["left_label"], fill=(254, 226, 226, 255) if bad_l else (226, 232, 240, 255), font=f_badge)

        bb_r = draw.textbbox((0, 0), cfg["right_label"], font=f_badge)
        bw_r = (bb_r[2] - bb_r[0]) + 24
        draw.rounded_rectangle([cam_w + 20, top_h + 14, cam_w + 20 + bw_r, top_h + 46], radius=7,
                               fill=(18, 92, 48, 225) if good_r else (24, 34, 48, 215))
        draw.text((cam_w + 32, top_h + 21), cfg["right_label"], fill=(220, 252, 231, 255) if good_r else (226, 232, 240, 255), font=f_badge)

        # Bottom metric bar + footer
        y_m = top_h + cam_h + 10
        draw.text((20, y_m), ml, fill=(252, 165, 165, 255) if bad_l else (203, 213, 225, 255), font=f_hud)
        draw.text((cam_w + 24, y_m), mr, fill=(134, 239, 172, 255) if good_r else (203, 213, 225, 255), font=f_hud)
        draw.line([(0, top_h + cam_h + 40), (out_w, top_h + cam_h + 40)], fill=(38, 46, 60, 255), width=1)
        draw.text((20, top_h + cam_h + 46), cfg["footer"], fill=(148, 163, 184, 255), font=f_foot)

        arr = np.asarray(canvas, dtype=np.uint8)
        writer.send(arr.tobytes())
        composed_all.append(arr)

    # Hold final zoomed frame 0.8s
    for _ in range(int(0.8 * fps)):
        writer.send(composed_all[-1].tobytes())
    writer.close()

    # Save 2x2 verification sheet
    picks = [int(0.18 * n_fr), int(0.35 * n_fr), int(0.65 * n_fr), n_fr - 1]
    tiles = [Image.fromarray(composed_all[i]).resize((960, 360), Image.Resampling.LANCZOS) for i in picks]
    sheet = Image.new("RGB", (1920, 720), (14, 18, 26))
    sheet.paste(tiles[0], (0, 0))
    sheet.paste(tiles[1], (960, 0))
    sheet.paste(tiles[2], (0, 360))
    sheet.paste(tiles[3], (960, 360))
    sheet.save(cfg["sheet"])

    try:
        ann_l.detach()
        ann_r.detach()
        rp_l.destroy()
        rp_r.destroy()
    except Exception:
        pass
    print(f"Rendered RTX+DLSS video ({n_fr} frames) in {time.perf_counter() - t0:.1f}s -> {cfg['mp4']}", flush=True)


def main():
    for cfg in SCENES:
        render_one_scene(cfg)
    simulation_app.close()


if __name__ == "__main__":
    main()
