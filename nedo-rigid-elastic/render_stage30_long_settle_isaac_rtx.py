#!/usr/bin/env python3
"""Single-launch NVIDIA Isaac Sim RTX + DLSS Renderer for Extended Static-Settling Videos (3.2-3.6 s):
  1. sprint_20ms_settle_isaac_rtx_dlss.mp4   : 20 m/s Sprint + -20g Stop + 2.45s FULL STATIC HOLD (Kin vs S29)
  2. kick_2x_settle_isaac_rtx_dlss.mp4       : 2x 33 m/s Kick + 1.80s FULL STATIC HOLD (Kin vs S29)
  3. crumple_tshirt_settle_isaac_rtx_dlss.mp4: Real T-Shirt Crumple + 2.15s FULL STATIC TABLE REST (DAT OFF vs S29)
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

from paths import WORK_ROOT

OUT_DIR = WORK_ROOT / "outputs/fast_human_crumple"

SCENES = [
    {
        "usd": OUT_DIR / "sprint_20ms_settle_compare.usdc",
        "meta": OUT_DIR / "sprint_20ms_settle_compare_meta.json",
        "mp4": OUT_DIR / "sprint_20ms_settle_isaac_rtx_dlss.mp4",
        "sheet": OUT_DIR / "sprint_20ms_settle_isaac_rtx_verify.png",
        "title": "100% Pure NeDO  ·  20 m/s Sprint + -20g Stop + 2.45s Static Settling (3.50s 1x Real-Time)  |  Isaac Sim RTX + DLSS",
        "left_label": "BEFORE (Stage 28 Kinematic): Permanently Shredded & Pierced",
        "right_label": "AFTER (Stage 29 Unified): Smooth Static Draping — Self=0/0, BodyTri=0",
        "footer": "Body Frozen 100% Stationary at t >= 1.05s (2.45s Pure Static Rest)  |  Live Cloth v_rms (mm/s) & Exact GPU Tri-Tri Audit",
    },
    {
        "usd": OUT_DIR / "kick_2x_settle_compare.usdc",
        "meta": OUT_DIR / "kick_2x_settle_compare_meta.json",
        "mp4": OUT_DIR / "kick_2x_settle_isaac_rtx_dlss.mp4",
        "sheet": OUT_DIR / "kick_2x_settle_isaac_rtx_verify.png",
        "title": "100% Pure NeDO  ·  2x High-Dynamic Kick (33 m/s) + 1.80s Static Settling (3.60s 1x)  |  Isaac Sim RTX + DLSS",
        "left_label": "BEFORE (Stage 28 Kinematic): Caught & Piercing Leg at Rest",
        "right_label": "AFTER (Stage 29 Unified): Calm Zero-Jitter Static Drapery — BodyTri=0",
        "footer": "Dancer Frozen 100% Stationary at t >= 1.80s (1.80s Pure Static Rest)  |  Live Cloth v_rms (mm/s), BodyLag & Exact GPU Audit",
    },
    {
        "usd": OUT_DIR / "crumple_tshirt_settle_compare.usdc",
        "meta": OUT_DIR / "crumple_tshirt_settle_compare_meta.json",
        "mp4": OUT_DIR / "crumple_tshirt_settle_isaac_rtx_dlss.mp4",
        "sheet": OUT_DIR / "crumple_tshirt_settle_isaac_rtx_verify.png",
        "title": "100% Pure NeDO  ·  Real 3D T-Shirt Extreme Crumple + 2.15s Static Table Rest (3.20s 1x)  |  Isaac Sim RTX + DLSS",
        "left_label": "BASELINE (DAT OFF): Permanently Self-Knotted After 2.15s Rest",
        "right_label": "STAGE 29 UNIFIED: 0/0/0 Zero Intersections — Calm Static Rest",
        "footer": "Walls Retracted at t = 1.05s -> 2.15s Pure Gravity Table Settling  |  Live Cloth v_rms (mm/s) & Exact GPU Self-Intersection Audit",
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


def make_omnipbr(stage, path, rgb, roughness, metallic, opacity=None):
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


def bind_materials(stage, mode):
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
        mat_c1 = mat_c2 = mat_c0
    else:
        mat_c0 = make_omnipbr(stage, "/World/Looks/CeruleanTShirt", (0.13, 0.45, 0.78), roughness=0.84, metallic=0.0)
        mat_c1 = mat_c2 = mat_c0

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        p = str(prim.GetPath())
        if p.endswith("/Body"): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_body)
        elif p.endswith("/StageFloor") or p.endswith("/Runway"): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_floor)
        elif p.endswith("/TrackStripes"): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_stripe)
        elif p.endswith("/PressWalls"): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_glass)
        elif p.endswith("/Cloth_0"): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_c0)
        elif p.endswith("/Cloth_1"): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_c1)
        elif p.endswith("/Cloth_2"): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_c2)


def setup_lights(stage, mode, sep_axis, sep_dist):
    rig_ops = []
    for tag, sign in (("L", -0.5), ("R", +0.5)):
        ox = sign * sep_dist if sep_axis == "x" else 0.0
        oz = sign * sep_dist if sep_axis == "z" else 0.0
        scale = 2.8 if mode != "crumple_tshirt" else 1.2
        key = UsdLux.RectLight.Define(stage, f"/World/Lights/Key_{tag}")
        key.CreateWidthAttr(scale * 1.4); key.CreateHeightAttr(scale * 1.2)
        key.CreateIntensityAttr(3200.0 if mode != "crumple_tshirt" else 2400.0)
        key.CreateColorTemperatureAttr(5600.0); key.CreateEnableColorTemperatureAttr(True)
        xf_k = UsdGeom.Xformable(key.GetPrim()); xf_k.ClearXformOpOrder(); op_k = xf_k.AddTransformOp()

        rim = UsdLux.RectLight.Define(stage, f"/World/Lights/Rim_{tag}")
        rim.CreateWidthAttr(scale * 1.2); rim.CreateHeightAttr(scale * 0.9)
        rim.CreateIntensityAttr(1800.0 if mode != "crumple_tshirt" else 1400.0)
        rim.CreateColorTemperatureAttr(4300.0); rim.CreateEnableColorTemperatureAttr(True)
        xf_r = UsdGeom.Xformable(rim.GetPrim()); xf_r.ClearXformOpOrder(); op_r = xf_r.AddTransformOp()
        rig_ops.append((ox, oz, op_k, op_r))
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/StudioDome")
    dome.CreateIntensityAttr(720.0); dome.CreateColorAttr(Gf.Vec3f(0.96, 0.97, 1.0))
    return rig_ops


def update_rig_lights(rig_ops, mode, anchor):
    ax, ay, az = anchor
    for ox, oz, op_k, op_r in rig_ops:
        if mode == "crumple_tshirt":
            op_k.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox + 0.85, 1.45, oz + 0.95), Gf.Vec3d(ox, 0.24, oz), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox - 0.90, 0.95, oz - 0.85), Gf.Vec3d(ox, 0.24, oz), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())
        else:
            op_k.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox + ax + 2.4, ay + 2.8, oz + az + 2.8), Gf.Vec3d(ox + ax, ay, oz + az), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox + ax - 2.6, ay + 1.8, oz + az - 2.4), Gf.Vec3d(ox + ax, ay, oz + az), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())


def render_one_scene(cfg: dict):
    meta = json.loads(cfg["meta"].read_text())
    mode = meta["mode"]
    sep_axis = meta["sep_axis"]
    sep_dist = float(meta["sep_dist"])
    freeze_at_s = float(meta["freeze_at_s"])
    n_fr = int(meta["n_frames"])
    fps = int(meta["fps"])
    l_stats = meta["left_stats"]
    r_stats = meta["right_stats"]
    coms = meta.get("target_coms")

    ctx = omni.usd.get_context()
    ctx.open_stage(str(cfg["usd"]))
    simulation_app.update()
    stage = ctx.get_stage()
    # Prevent omni.timeline endTimeCode wrap-around / DLSS motion-vector ghosting on the last frame (fi == n_fr - 1)
    stage.SetEndTimeCode(float(n_fr + 10))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            pts_attr = UsdGeom.Mesh(prim).GetPointsAttr()
            ts = pts_attr.GetTimeSamples()
            if ts and len(ts) > 1:
                last_pts = pts_attr.Get(ts[-1])
                pts_attr.Set(last_pts, float(n_fr))
                pts_attr.Set(last_pts, float(n_fr + 1))
    bind_materials(stage, mode)
    rig_ops = setup_lights(stage, mode, sep_axis, sep_dist)

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/indirectDiffuse/enabled", True)
    settings.set("/rtx/reflections/enabled", True)
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/ambientOcclusion/rayLength", 0.18)
    settings.set("/rtx/post/aa/op", 3)
    settings.set("/rtx/post/dlss/execMode", 2)
    settings.set("/rtx/post/tonemap/op", 1)
    settings.set("/rtx/post/tonemap/cm2/exposure", 0.0)

    cam_l = UsdGeom.Camera.Define(stage, "/World/Cameras/LeftCam")
    cam_r = UsdGeom.Camera.Define(stage, "/World/Cameras/RightCam")
    far_clip = 22.0 if mode == "sprint_20ms" else (20.0 if mode == "kick_2x" else 10.0)
    for c in (cam_l, cam_r):
        c.CreateFocalLengthAttr(38.0 if mode != "crumple_tshirt" else 42.0)
        c.CreateHorizontalApertureAttr(36.0)
        c.CreateClippingRangeAttr(Gf.Vec2f(0.05, far_clip))

    xf_l = UsdGeom.Xformable(cam_l.GetPrim()); xf_l.ClearXformOpOrder(); op_l = xf_l.AddTransformOp()
    xf_r = UsdGeom.Xformable(cam_r.GetPrim()); xf_r.ClearXformOpOrder(); op_r = xf_r.AddTransformOp()

    cam_w, cam_h = 958, 600
    rp_l = rep.create.render_product("/World/Cameras/LeftCam", (cam_w, cam_h))
    rp_r = rep.create.render_product("/World/Cameras/RightCam", (cam_w, cam_h))
    ann_l = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_r = rep.AnnotatorRegistry.get_annotator("rgb")
    ann_l.attach([rp_l]); ann_r.attach([rp_r])

    timeline = omni.timeline.get_timeline_interface()
    timeline.set_looping(False)
    timeline.set_end_time((n_fr + 10) / float(fps))
    timeline.stop(); timeline.set_current_time(0.0)
    for _ in range(5):
        simulation_app.update()

    f_title = load_font(18, bold=True)
    f_badge = load_font(15, bold=True)
    f_phase = load_font(14, bold=True)
    f_hud = load_font(15, bold=True)
    f_foot = load_font(12, bold=False)

    top_h, bot_h = 52, 68
    out_w, out_h = cam_w * 2 + 4, top_h + cam_h + bot_h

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
            tgt = (cx - 0.12, 1.04, cz)
            # Keep camera steady during late static hold so any micro-jitter is 100% exposed (no camera motion hiding jitter!)
            az = math.radians(60.0 + 55.0 * min(u / 0.55, 1.0))
            dist = 3.55
            eye_off = (dist * math.cos(az), 1.54, dist * math.sin(az))
            update_rig_lights(rig_ops, mode, (cx, 1.04, cz))
            oz_l, oz_r = -0.5 * sep_dist, +0.5 * sep_dist
            op_l.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(tgt[0] + eye_off[0], eye_off[1], oz_l + tgt[2] + eye_off[2]), Gf.Vec3d(tgt[0], tgt[1], oz_l + tgt[2]), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(tgt[0] + eye_off[0], eye_off[1], oz_r + tgt[2] + eye_off[2]), Gf.Vec3d(tgt[0], tgt[1], oz_r + tgt[2]), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())
        elif mode == "kick_2x":
            cx, cy, cz = coms[fi]
            tgt = (cx, cy + 0.04, cz)
            # Lock camera during last 1.4s static settling to strictly expose any micro-jitter!
            az = math.radians(38.0 + 42.0 * min(u / 0.60, 1.0))
            dist = 2.88
            eye_off = (dist * math.cos(az), cy + 0.44, dist * math.sin(az))
            update_rig_lights(rig_ops, mode, (cx, cy, cz))
            ox_l, ox_r = -0.5 * sep_dist, +0.5 * sep_dist
            op_l.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox_l + tgt[0] + eye_off[0], eye_off[1], tgt[2] + eye_off[2]), Gf.Vec3d(ox_l + tgt[0], tgt[1], tgt[2]), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox_r + tgt[0] + eye_off[0], eye_off[1], tgt[2] + eye_off[2]), Gf.Vec3d(ox_r + tgt[0], tgt[1], tgt[2]), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())
        else:
            # Lock camera during last 1.5s static table rest to strictly expose any micro-jitter!
            u_cam = min(u / 0.55, 1.0)
            u_cs = u_cam * u_cam * (3.0 - 2.0 * u_cam)
            az = math.radians(36.0 + 32.0 * u_cs)
            dist = 0.94 - 0.16 * u_cs
            elev = 0.60 - 0.10 * u_cs
            tgt_y = 0.27 - 0.07 * u_cs
            update_rig_lights(rig_ops, mode, (0.0, tgt_y, 0.0))
            dx, dz = dist * math.cos(az), dist * math.sin(az)
            ox_l, ox_r = -0.5 * sep_dist, +0.5 * sep_dist
            op_l.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox_l + dx, elev, dz), Gf.Vec3d(ox_l, tgt_y, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())
            op_r.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox_r + dx, elev, dz), Gf.Vec3d(ox_r, tgt_y, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())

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

        sl, sr = l_stats[fi], r_stats[fi]
        is_static = sr["t"] >= freeze_at_s
        phase_txt = f"STATIC HOLD ({sr['t'] - freeze_at_s:.2f}s)" if is_static else "DYNAMIC MOTION"
        phase_bg = (15, 76, 129, 225) if is_static else (120, 53, 15, 220)

        if mode in ("sprint_20ms", "kick_2x"):
            bad_l = (sl["body_tri"] > 0) or (sl["inside_v"] > 0) or (sl["cstr"] > 10.0)
            good_r = (sr["body_tri"] == 0) and (sr["bstr"] < 2.2)
            ml = (
                f"t={sl['t']:4.2f}s | Self={sl['self_non_adj']}/{sl['self_sh1']} | BodyTri={sl['body_tri']} "
                f"InV={sl['inside_v']} | CStr={sl['cstr']:.1f}x | v_rms={sl['v_rms_mms']:.0f}mm/s"
            )
            mr = (
                f"t={sr['t']:4.2f}s | Self={sr['self_non_adj']}/{sr['self_sh1']} | BodyTri={sr['body_tri']} "
                f"| Lag={sr['lag_mm']:.1f}mm | BStr={sr['bstr']:.2f}x | v_rms={sr['v_rms_mms']:.1f}mm/s"
            )
        else:
            bad_l = sl["self_non_adj"] > 0
            good_r = (sr["self_non_adj"] == 0) and (sr["self_sh1"] == 0) and (sr["body_tri"] == 0)
            ml = (
                f"t={sl['t']:4.2f}s | Self={sl['self_non_adj']} (sh1={sl['self_sh1']}) | BodyTri={sl['body_tri']} "
                f"| Box={sl['bbox_cm'][0]:.0f}x{sl['bbox_cm'][1]:.0f}x{sl['bbox_cm'][2]:.0f}cm | v_rms={sl['v_rms_mms']:.1f}mm/s"
            )
            mr = (
                f"t={sr['t']:4.2f}s | Self={sr['self_non_adj']} (sh1={sr['self_sh1']}) | BodyTri={sr['body_tri']} "
                f"| Box={sr['bbox_cm'][0]:.0f}x{sr['bbox_cm'][1]:.0f}x{sr['bbox_cm'][2]:.0f}cm | v_rms={sr['v_rms_mms']:.1f}mm/s"
            )

        for x0, lbl, fill_bg, fill_fg in (
            (14, cfg["left_label"], (135, 24, 28, 225) if bad_l else (24, 34, 48, 215), (254, 226, 226, 255) if bad_l else (226, 232, 240, 255)),
            (cam_w + 18, cfg["right_label"], (18, 92, 48, 225) if good_r else (24, 34, 48, 215), (220, 252, 231, 255) if good_r else (226, 232, 240, 255)),
        ):
            bb = draw.textbbox((0, 0), lbl, font=f_badge)
            bw = (bb[2] - bb[0]) + 22
            draw.rounded_rectangle([x0, top_h + 12, x0 + bw, top_h + 42], radius=7, fill=fill_bg)
            draw.text((x0 + 11, top_h + 19), lbl, fill=fill_fg, font=f_badge)

        # Phase pill top-right of right viewport
        pbb = draw.textbbox((0, 0), phase_txt, font=f_phase)
        pw = (pbb[2] - pbb[0]) + 20
        px = out_w - pw - 14
        draw.rounded_rectangle([px, top_h + 12, px + pw, top_h + 40], radius=7, fill=phase_bg)
        draw.text((px + 10, top_h + 18), phase_txt, fill=(241, 245, 249, 255), font=f_phase)

        y_m = top_h + cam_h + 11
        draw.text((18, y_m), ml, fill=(252, 165, 165, 255) if bad_l else (203, 213, 225, 255), font=f_hud)
        draw.text((cam_w + 22, y_m), mr, fill=(134, 239, 172, 255) if good_r else (203, 213, 225, 255), font=f_hud)
        draw.line([(0, top_h + cam_h + 40), (out_w, top_h + cam_h + 40)], fill=(38, 46, 60, 255), width=1)
        draw.text((18, top_h + cam_h + 47), cfg["footer"], fill=(148, 163, 184, 255), font=f_foot)

        arr = np.asarray(canvas, dtype=np.uint8)
        writer.send(arr.tobytes())
        composed_all.append(arr)

    # Hold final static frame 0.8s
    for _ in range(int(0.8 * fps)):
        writer.send(composed_all[-1].tobytes())
    writer.close()

    # Pick 4 frames showcasing: dynamic peak -> start of static hold -> mid settle -> final static equilibrium
    if mode == "sprint_20ms":
        picks = [int(0.30 * n_fr), int(0.45 * n_fr), int(0.72 * n_fr), n_fr - 1]
    elif mode == "kick_2x":
        picks = [int(0.42 * n_fr), int(0.58 * n_fr), int(0.78 * n_fr), n_fr - 1]
    else:
        picks = [int(0.27 * n_fr), int(0.45 * n_fr), int(0.72 * n_fr), n_fr - 1]
    tiles = [Image.fromarray(composed_all[i]).resize((960, 360), Image.Resampling.LANCZOS) for i in picks]
    sheet = Image.new("RGB", (1920, 720), (14, 18, 26))
    sheet.paste(tiles[0], (0, 0)); sheet.paste(tiles[1], (960, 0))
    sheet.paste(tiles[2], (0, 360)); sheet.paste(tiles[3], (960, 360))
    sheet.save(cfg["sheet"])

    try:
        ann_l.detach(); ann_r.detach(); rp_l.destroy(); rp_r.destroy()
    except Exception:
        pass
    print(f"Rendered extended static-settle RTX+DLSS video ({n_fr} frames) in {time.perf_counter() - t0:.1f}s -> {cfg['mp4']}", flush=True)


def main():
    for cfg in SCENES:
        render_one_scene(cfg)
    simulation_app.close()


if __name__ == "__main__":
    main()
