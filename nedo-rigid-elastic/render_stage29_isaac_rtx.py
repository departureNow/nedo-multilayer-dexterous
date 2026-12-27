#!/usr/bin/env python3
"""Single-launch NVIDIA Isaac Sim RTX + DLSS Cinematic Renderer for Stage 29 Breakthroughs:
  1. Sprint 20 m/s + -20g Sudden Stop (3-Layer Dressed Human): Stage 28 JointBody vs Stage 29 Unified
  2. Kick 2x (33.0 m/s High-Dynamic Dressed Human): Stage 28 JointBody vs Stage 29 Unified
  3. Real 3D Double-Layer T-Shirt TNLC_042 Extreme Crumple + Release: DAT OFF vs Stage 29 Unified (0/0/0)

Produces three 1920x720 @ 30fps H.264 cinema-grade RTX+DLSS side-by-side videos + 2x2 verification sheets.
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

OUT_DIR = Path(__file__).resolve().parent / "outputs/fast_human_crumple"

SCENES = [
    {
        "usd": OUT_DIR / "sprint_20ms_compare.usdc",
        "meta": OUT_DIR / "sprint_20ms_compare_meta.json",
        "mp4": OUT_DIR / "sprint_20ms_isaac_rtx_dlss.mp4",
        "sheet": OUT_DIR / "sprint_20ms_isaac_rtx_verify.png",
        "title": "100% Pure NeDO  ·  3-Layer Dressed Human 20 m/s Sprint + -20g Stop (0.4x Slow-Mo)  |  Isaac Sim RTX + DLSS",
        "left_label": "BEFORE (Stage 28): World-Frame JointBody — Multi-Meter Spikes",
        "right_label": "AFTER (Stage 29): Comoving + Non-Tearing + Decoupled — 0/0 Self & Body",
        "footer": "100% Pure NeDO (Zero Retraining)  |  Comoving Frame + Graph-Coherent Non-Tearing BodyDAT + 2-Pass Decoupled Sliding  |  GPU Exact Tri-Tri Audit",
    },
    {
        "usd": OUT_DIR / "kick_2x_compare.usdc",
        "meta": OUT_DIR / "kick_2x_compare_meta.json",
        "mp4": OUT_DIR / "kick_2x_isaac_rtx_dlss.mp4",
        "sheet": OUT_DIR / "kick_2x_isaac_rtx_verify.png",
        "title": "100% Pure NeDO  ·  2x High-Dynamic Kick (33.0 m/s, 0.5x Slow-Mo)  |  Isaac Sim RTX + DLSS",
        "left_label": "BEFORE (Stage 28): JointBody — 1.7m Foot Spike & Torn Skirt",
        "right_label": "AFTER (Stage 29): Non-Tearing + Decoupled + Local-CFL — BodyTri=0, FinLag=0.0mm",
        "footer": "100% Pure NeDO (Zero Retraining)  |  CUDA-Graph Edge-Bounded Non-Tearing BodyDAT + Local-CFL Substeps  |  RTX RayTracedLighting + GI + AO + DLSS",
    },
    {
        "usd": OUT_DIR / "crumple_tshirt_compare.usdc",
        "meta": OUT_DIR / "crumple_tshirt_compare_meta.json",
        "mp4": OUT_DIR / "crumple_tshirt_isaac_rtx_dlss.mp4",
        "sheet": OUT_DIR / "crumple_tshirt_isaac_rtx_verify.png",
        "title": "100% Pure NeDO  ·  Real 3D Double-Layer T-Shirt Extreme Crumple + Release (0.5x)  |  Isaac Sim RTX + DLSS",
        "left_label": "BASELINE (DAT OFF): Penalty Only — Permanent Self-Knotting",
        "right_label": "STAGE 29 UNIFIED (Ring1 + DynamicBuf): 0 / 0 / 0 Zero Self-Intersections",
        "footer": "Exact Same Unified Stage 29 Config (Zero Per-Scene Tuning)  |  Peak Row Density ~600 VT / 950 EE, 0 Overflow  |  RTX RayTracedLighting + DLSS",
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


def make_omnipbr(
    stage: Usd.Stage,
    path: str,
    rgb: tuple[float, float, float],
    roughness: float,
    metallic: float,
    opacity: float | None = None,
):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset("OmniPBR.mdl", "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if opacity is not None:
        sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(float(opacity))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def bind_materials(stage: Usd.Stage, mode: str):
    mat_body = make_omnipbr(stage, "/World/Looks/MannequinPorcelain", (0.76, 0.74, 0.72), roughness=0.42, metallic=0.05)
    mat_floor = make_omnipbr(stage, "/World/Looks/StudioSlate", (0.56, 0.59, 0.64), roughness=0.56, metallic=0.04)
    mat_stripe = make_omnipbr(stage, "/World/Looks/TrackStripe", (0.90, 0.91, 0.93), roughness=0.38, metallic=0.0)
    mat_glass = make_omnipbr(stage, "/World/Looks/FrostedPressGlass", (0.55, 0.72, 0.94), roughness=0.18, metallic=0.10, opacity=0.20)

    if mode == "sprint_20ms":
        mat_c0 = make_omnipbr(stage, "/World/Looks/NavyShorts", (0.11, 0.17, 0.30), roughness=0.84, metallic=0.0)
        mat_c1 = make_omnipbr(stage, "/World/Looks/CoralUndershirt", (0.80, 0.24, 0.20), roughness=0.80, metallic=0.0)
        mat_c2 = make_omnipbr(stage, "/World/Looks/CobaltOvershirt", (0.13, 0.40, 0.82), roughness=0.82, metallic=0.0)
    elif mode == "kick_2x":
        mat_c0 = make_omnipbr(stage, "/World/Looks/SapphireDress", (0.12, 0.36, 0.78), roughness=0.72, metallic=0.0)
        mat_c1 = mat_c0
        mat_c2 = mat_c0
    else:
        mat_c0 = make_omnipbr(stage, "/World/Looks/CeruleanTShirt", (0.13, 0.45, 0.78), roughness=0.84, metallic=0.0)
        mat_c1 = mat_c0
        mat_c2 = mat_c0

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        p = str(prim.GetPath())
        if p.endswith("/Body"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_body)
        elif p.endswith("/StageFloor") or p.endswith("/Runway"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_floor)
        elif p.endswith("/TrackStripes"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_stripe)
        elif p.endswith("/PressWalls"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_glass)
        elif p.endswith("/Cloth_0"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_c0)
        elif p.endswith("/Cloth_1"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_c1)
        elif p.endswith("/Cloth_2"):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_c2)


def setup_lights(stage: Usd.Stage, mode: str, sep_axis: str, sep_dist: float):
    # Create twin matched key + rim softboxes that can optionally track sprint runners
    rig_ops = []
    for tag, sign in (("L", -0.5), ("R", +0.5)):
        ox = sign * sep_dist if sep_axis == "x" else 0.0
        oz = sign * sep_dist if sep_axis == "z" else 0.0
        scale = 2.8 if mode != "crumple_tshirt" else 1.2
        k_int = 3200.0 if mode != "crumple_tshirt" else 2400.0
        r_int = 1800.0 if mode != "crumple_tshirt" else 1400.0

        key = UsdLux.RectLight.Define(stage, f"/World/Lights/Key_{tag}")
        key.CreateWidthAttr(scale * 1.4)
        key.CreateHeightAttr(scale * 1.2)
        key.CreateIntensityAttr(k_int)
        key.CreateColorTemperatureAttr(5600.0)
        key.CreateEnableColorTemperatureAttr(True)
        xf_k = UsdGeom.Xformable(key.GetPrim()); xf_k.ClearXformOpOrder(); op_k = xf_k.AddTransformOp()

        rim = UsdLux.RectLight.Define(stage, f"/World/Lights/Rim_{tag}")
        rim.CreateWidthAttr(scale * 1.2)
        rim.CreateHeightAttr(scale * 0.9)
        rim.CreateIntensityAttr(r_int)
        rim.CreateColorTemperatureAttr(4300.0)
        rim.CreateEnableColorTemperatureAttr(True)
        xf_r = UsdGeom.Xformable(rim.GetPrim()); xf_r.ClearXformOpOrder(); op_r = xf_r.AddTransformOp()

        rig_ops.append((ox, oz, op_k, op_r))

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/StudioDome")
    dome.CreateIntensityAttr(720.0)
    dome.CreateColorAttr(Gf.Vec3f(0.96, 0.97, 1.0))
    return rig_ops


def update_rig_lights(rig_ops, mode: str, anchor: tuple[float, float, float]):
    ax, ay, az = anchor
    for ox, oz, op_k, op_r in rig_ops:
        if mode == "crumple_tshirt":
            op_k.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(ox + 0.85, 1.45, oz + 0.95), Gf.Vec3d(ox, 0.24, oz), Gf.Vec3d(0.0, 1.0, 0.0)
            ).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(ox - 0.90, 0.95, oz - 0.85), Gf.Vec3d(ox, 0.24, oz), Gf.Vec3d(0.0, 1.0, 0.0)
            ).GetInverse())
        else:
            op_k.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(ox + ax + 2.4, ay + 2.8, oz + az + 2.8), Gf.Vec3d(ox + ax, ay, oz + az), Gf.Vec3d(0.0, 1.0, 0.0)
            ).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(ox + ax - 2.6, ay + 1.8, oz + az - 2.4), Gf.Vec3d(ox + ax, ay, oz + az), Gf.Vec3d(0.0, 1.0, 0.0)
            ).GetInverse())


def render_one_scene(cfg: dict):
    meta = json.loads(cfg["meta"].read_text())
    mode = meta["mode"]
    sep_axis = meta["sep_axis"]
    sep_dist = float(meta["sep_dist"])
    n_fr = int(meta["n_frames"])
    fps = int(meta["fps"])
    fps_l = float(meta["fps_l"])
    fps_r = float(meta["fps_r"])
    l_stats = meta["left_stats"]
    r_stats = meta["right_stats"]
    coms = meta.get("target_coms")

    ctx = omni.usd.get_context()
    ctx.open_stage(str(cfg["usd"]))
    simulation_app.update()
    stage = ctx.get_stage()
    bind_materials(stage, mode)
    rig_ops = setup_lights(stage, mode, sep_axis, sep_dist)

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/indirectDiffuse/enabled", True)
    settings.set("/rtx/reflections/enabled", True)
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/ambientOcclusion/rayLength", 0.18)
    settings.set("/rtx/post/aa/op", 3)            # NVIDIA DLSS
    settings.set("/rtx/post/dlss/execMode", 2)    # DLSS Quality
    settings.set("/rtx/post/tonemap/op", 1)       # ACES Filmic
    settings.set("/rtx/post/tonemap/cm2/exposure", 0.0)

    cam_l = UsdGeom.Camera.Define(stage, "/World/Cameras/LeftCam")
    cam_r = UsdGeom.Camera.Define(stage, "/World/Cameras/RightCam")
    for c in (cam_l, cam_r):
        c.CreateFocalLengthAttr(38.0 if mode != "crumple_tshirt" else 42.0)
        c.CreateHorizontalApertureAttr(36.0)
        # Keep far clip strictly below inter-stage separation so twin scenes never bleed across the horizon
        far_clip = 22.0 if mode == "sprint_20ms" else (20.0 if mode == "kick_2x" else 10.0)
        c.CreateClippingRangeAttr(Gf.Vec2f(0.05, far_clip))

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

    f_title = load_font(19, bold=True)
    f_badge = load_font(15, bold=True)
    f_hud = load_font(15, bold=True)
    f_foot = load_font(12, bold=False)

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
        t_code = fi / float(fps)
        u = fi / max(n_fr - 1, 1)
        u_s = u * u * (3.0 - 2.0 * u)

        if mode == "sprint_20ms":
            cx, cy, cz = coms[fi]
            # Track runner along +X with sleek 3/4 side tracking angle and generous studio headroom
            tgt = (cx - 0.15, 1.04, cz)
            az = math.radians(58.0 + 52.0 * u_s)  # sweeps from front-side to rear-3/4 during -20g sudden stop
            dist = 3.55
            eye_off = (dist * math.cos(az), 1.56, dist * math.sin(az))
            update_rig_lights(rig_ops, mode, (cx, 1.04, cz))
            oz_l, oz_r = -0.5 * sep_dist, +0.5 * sep_dist
            op_l.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(tgt[0] + eye_off[0], eye_off[1], oz_l + tgt[2] + eye_off[2]),
                Gf.Vec3d(tgt[0], tgt[1], oz_l + tgt[2]),
                Gf.Vec3d(0.0, 1.0, 0.0),
            ).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(tgt[0] + eye_off[0], eye_off[1], oz_r + tgt[2] + eye_off[2]),
                Gf.Vec3d(tgt[0], tgt[1], oz_r + tgt[2]),
                Gf.Vec3d(0.0, 1.0, 0.0),
            ).GetInverse())
        elif mode == "kick_2x":
            cx, cy, cz = coms[fi]
            tgt = (cx, cy + 0.04, cz)
            az = math.radians(36.0 + 44.0 * u_s)
            dist = 2.88
            eye_off = (dist * math.cos(az), cy + 0.44, dist * math.sin(az))
            update_rig_lights(rig_ops, mode, (cx, cy, cz))
            ox_l, ox_r = -0.5 * sep_dist, +0.5 * sep_dist
            op_l.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(ox_l + tgt[0] + eye_off[0], eye_off[1], tgt[2] + eye_off[2]),
                Gf.Vec3d(ox_l + tgt[0], tgt[1], tgt[2]),
                Gf.Vec3d(0.0, 1.0, 0.0),
            ).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(ox_r + tgt[0] + eye_off[0], eye_off[1], tgt[2] + eye_off[2]),
                Gf.Vec3d(ox_r + tgt[0], tgt[1], tgt[2]),
                Gf.Vec3d(0.0, 1.0, 0.0),
            ).GetInverse())
        else:
            # Real T-shirt crumple + release
            zoom = max(0.0, (u - 0.25) / 0.75)
            zoom_s = zoom * zoom * (3.0 - 2.0 * zoom)
            az = math.radians(34.0 + 36.0 * u)
            dist = 0.96 - 0.16 * zoom_s
            elev = 0.62 - 0.10 * zoom_s
            tgt_y = 0.27 - 0.07 * zoom_s
            update_rig_lights(rig_ops, mode, (0.0, tgt_y, 0.0))
            dx, dz = dist * math.cos(az), dist * math.sin(az)
            ox_l, ox_r = -0.5 * sep_dist, +0.5 * sep_dist
            op_l.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(ox_l + dx, elev, dz), Gf.Vec3d(ox_l, tgt_y, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)
            ).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(ox_r + dx, elev, dz), Gf.Vec3d(ox_r, tgt_y, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)
            ).GetInverse())

        timeline.set_current_time(t_code)
        rep.orchestrator.step(rt_subframes=6)
        rgb_l = ann_l.get_data()[:, :, :3].copy()
        rgb_r = ann_r.get_data()[:, :, :3].copy()

        canvas = Image.new("RGB", (out_w, out_h), (14, 18, 26))
        canvas.paste(Image.fromarray(rgb_l), (0, top_h))
        canvas.paste(Image.fromarray(rgb_r), (cam_w + 4, top_h))
        draw = ImageDraw.Draw(canvas, "RGBA")

        draw.rectangle([cam_w, top_h, cam_w + 3, top_h + cam_h + 40], fill=(55, 65, 81, 255))
        draw.text((18, 15), cfg["title"], fill=(241, 245, 249, 255), font=f_title)

        sl = l_stats[fi]
        sr = r_stats[fi]
        if mode in ("sprint_20ms", "kick_2x"):
            bad_l = (sl["lag_mm"] > 80.0) or (sl["bstr"] > 3.0) or (sl["body_tri"] > 0)
            good_r = (sr["body_tri"] == 0) and (sr["bstr"] < 2.2)
            ml = (
                f"t={sl['t']:4.2f}s  v={sl['v']:4.1f}m/s | Self={sl['self_non_adj']}/{sl['self_sh1']} "
                f"| BodyTri={sl['body_tri']} | Lag={sl['lag_mm']:.1f}mm | BStr={sl['bstr']:.1f}x | {fps_l:.1f} FPS"
            )
            mr = (
                f"t={sr['t']:4.2f}s  v={sr['v']:4.1f}m/s | Self={sr['self_non_adj']}/{sr['self_sh1']} "
                f"| BodyTri={sr['body_tri']} | Lag={sr['lag_mm']:.1f}mm | BStr={sr['bstr']:.2f}x | {fps_r:.1f} FPS"
            )
        else:
            bad_l = sl["self_non_adj"] > 0
            good_r = (sr["self_non_adj"] == 0) and (sr["self_sh1"] == 0) and (sr["body_tri"] == 0)
            bl = sl["bbox_cm"]
            br = sr["bbox_cm"]
            ml = (
                f"t={sl['t']:4.2f}s | Self={sl['self_non_adj']} (sh1={sl['self_sh1']}) | BodyTri={sl['body_tri']} "
                f"| Box={bl[0]:.0f}x{bl[1]:.0f}x{bl[2]:.0f}cm | {fps_l:.0f} FPS"
            )
            mr = (
                f"t={sr['t']:4.2f}s | Self={sr['self_non_adj']} (sh1={sr['self_sh1']}) | BodyTri={sr['body_tri']} "
                f"| Box={br[0]:.0f}x{br[1]:.0f}x{br[2]:.0f}cm | {fps_r:.0f} FPS"
            )

        bb_l = draw.textbbox((0, 0), cfg["left_label"], font=f_badge)
        bw_l = (bb_l[2] - bb_l[0]) + 22
        draw.rounded_rectangle(
            [14, top_h + 12, 14 + bw_l, top_h + 42], radius=7,
            fill=(135, 24, 28, 225) if bad_l else (24, 34, 48, 215),
        )
        draw.text((25, top_h + 19), cfg["left_label"], fill=(254, 226, 226, 255) if bad_l else (226, 232, 240, 255), font=f_badge)

        bb_r = draw.textbbox((0, 0), cfg["right_label"], font=f_badge)
        bw_r = (bb_r[2] - bb_r[0]) + 22
        draw.rounded_rectangle(
            [cam_w + 18, top_h + 12, cam_w + 18 + bw_r, top_h + 42], radius=7,
            fill=(18, 92, 48, 225) if good_r else (24, 34, 48, 215),
        )
        draw.text((cam_w + 29, top_h + 19), cfg["right_label"], fill=(220, 252, 231, 255) if good_r else (226, 232, 240, 255), font=f_badge)

        y_m = top_h + cam_h + 11
        draw.text((18, y_m), ml, fill=(252, 165, 165, 255) if bad_l else (203, 213, 225, 255), font=f_hud)
        draw.text((cam_w + 22, y_m), mr, fill=(134, 239, 172, 255) if good_r else (203, 213, 225, 255), font=f_hud)
        draw.line([(0, top_h + cam_h + 40), (out_w, top_h + cam_h + 40)], fill=(38, 46, 60, 255), width=1)
        draw.text((18, top_h + cam_h + 47), cfg["footer"], fill=(148, 163, 184, 255), font=f_foot)

        arr = np.asarray(canvas, dtype=np.uint8)
        writer.send(arr.tobytes())
        composed_all.append(arr)

    # Hold final frame 0.8s
    for _ in range(int(0.8 * fps)):
        writer.send(composed_all[-1].tobytes())
    writer.close()

    # Save 2x2 verification sheet picking 4 dramatic moments
    if mode == "sprint_20ms":
        picks = [int(0.28 * n_fr), int(0.55 * n_fr), int(0.75 * n_fr), n_fr - 1]
    elif mode == "kick_2x":
        picks = [int(0.25 * n_fr), int(0.58 * n_fr), int(0.80 * n_fr), n_fr - 1]
    else:
        picks = [int(0.25 * n_fr), int(0.58 * n_fr), int(0.78 * n_fr), n_fr - 1]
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
