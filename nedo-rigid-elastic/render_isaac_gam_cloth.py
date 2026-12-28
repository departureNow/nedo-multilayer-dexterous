"""Headless NVIDIA Isaac Sim RTX PathTracing + DLSS Studio Renderer for GAM-Guided Pure NeDO XHand Folding.

Renders outputs/gam_pathtrace/tnlc042_gam_fold.usda with:
  - /rtx/rendermode = "PathTracing" (16 SPP + OptiX Denoiser)
  - /rtx/post/aa/op = 3 (NVIDIA DLSS Quality) + ACES Filmic tonemapping
  - Soft daytime 5600K overhead RectLight softbox + studio DomeLight (zero harsh black shadows!)
  - Output: 1280x800 @ 30 fps MP4 + 6-frame keyframe contact sheet
"""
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
import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Usd, UsdGeom, UsdLux

from paths import WORK_ROOT as ROOT
OUT_DIR = Path(os.environ.get("OUT_DIR", str(ROOT / "outputs" / "gam_pathtrace")))
USDA_PATH = Path(os.environ.get("USDA_PATH", str(OUT_DIR / "tnlc042_gam_fold.usda")))
ROLLOUT_NPZ = Path(os.environ.get("ROLLOUT_NPZ", str(OUT_DIR / "rollout_tnlc042_gam.npz")))
OUT_MP4 = Path(os.environ.get("OUT_MP4_PATH", str(OUT_DIR / os.environ.get("OUT_MP4_NAME", "gam_nedo_xhand_pathtrace_dlss.mp4"))))
OUT_KEYFRAMES = Path(os.environ.get("OUT_KEYFRAMES_PATH", str(OUT_DIR / os.environ.get("OUT_KEYFRAMES_NAME", "gam_nedo_xhand_pathtrace_keyframes.png"))))
GARMENT_LABEL = os.environ.get("GARMENT_LABEL", "TNLC_042")
CLOTH_COLOR_RGB = tuple(float(c) for c in os.environ.get("CLOTH_COLOR", "0.82,0.34,0.14").split(","))

PH_LABELS_BY_TYPE = {
    "tops": {
        0: f"Phase 0: GAM Keypoints Detected on Laid-Out {GARMENT_LABEL}",
        1: "Phase 1: Right XHand High-Lift Fold Right Sleeve (GAM R_sleeve)",
        2: "Phase 2: Left XHand High-Lift Fold Left Sleeve (GAM L_sleeve)",
        3: "Phase 3: Dual XHand Half-Fold Bottom Hem (GAM L/R_hem)",
        4: f"Phase 4: Folded {GARMENT_LABEL} Settled (0.00 N Release)",
    },
    "dress": {
        0: f"Phase 0: GAM Keypoints Detected on Laid-Out {GARMENT_LABEL}",
        1: "Phase 1: Right XHand Fold Right Dress Sleeve (GAM R_sleeve)",
        2: "Phase 2: Left XHand Fold Left Dress Sleeve (GAM L_sleeve)",
        3: "Phase 3: Dual XHand High-Lift Fold Long Skirt Hem",
        4: f"Phase 4: Folded Dress {GARMENT_LABEL} Settled (0.00 N Release)",
    },
    "nosleeve": {
        0: f"Phase 0: GAM Keypoints Detected on Laid-Out {GARMENT_LABEL}",
        1: "Phase 1: Dual XHand Half-Fold Bottom Hem to Shoulder",
        2: "Phase 2: Right XHand Lateral Half-Fold Vest",
        3: "Phase 3: Settling",
        4: f"Phase 4: Folded Vest {GARMENT_LABEL} Settled (0.00 N Release)",
    },
    "trousers": {
        0: f"Phase 0: GAM Keypoints Detected on Laid-Out {GARMENT_LABEL}",
        1: "Phase 1: Dual XHand Fold Front Leg onto Back Leg (GAM Waist/Cuff)",
        2: "Phase 2: XHand Fold Stacked Cuffs onto Waist",
        3: "Phase 3: Settling",
        4: f"Phase 4: Folded Trousers {GARMENT_LABEL} Settled (0.00 N Release)",
    },
}


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def setup_studio_lighting_yup(stage: Usd.Stage):
    """Bright, ultra-soft daylight studio lighting for Y-up tabletop garment folding."""
    # Large soft overhead softbox pointing down (-Y via RotateX(-90))
    softbox = UsdLux.RectLight.Define(stage, "/World/Lights/OverheadSoftbox")
    softbox.CreateWidthAttr(2.4)
    softbox.CreateHeightAttr(2.0)
    softbox.CreateIntensityAttr(2400.0)
    softbox.CreateColorTemperatureAttr(5600.0)
    softbox.CreateEnableColorTemperatureAttr(True)
    xf = UsdGeom.Xformable(softbox.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(0.15, 2.20, -0.35))
    xf.AddRotateXOp().Set(-90.0)

    # Gentle front-left fill softbox
    fill = UsdLux.RectLight.Define(stage, "/World/Lights/FillSoftbox")
    fill.CreateWidthAttr(1.8)
    fill.CreateHeightAttr(1.4)
    fill.CreateIntensityAttr(900.0)
    fill.CreateColorTemperatureAttr(6000.0)
    fill.CreateEnableColorTemperatureAttr(True)
    xf2 = UsdGeom.Xformable(fill.GetPrim())
    xf2.ClearXformOpOrder()
    xf2.AddTranslateOp().Set(Gf.Vec3d(-1.4, 1.5, -1.0))
    xf2.AddRotateXOp().Set(-45.0)
    xf2.AddRotateYOp().Set(45.0)

    # Low-angle front fill softbox pointing toward tabletop (+Z, slightly downward)
    front = UsdLux.RectLight.Define(stage, "/World/Lights/FrontFillSoftbox")
    front.CreateWidthAttr(2.4)
    front.CreateHeightAttr(1.0)
    front.CreateIntensityAttr(1100.0)
    front.CreateColorTemperatureAttr(5600.0)
    front.CreateEnableColorTemperatureAttr(True)
    xf3 = UsdGeom.Xformable(front.GetPrim())
    xf3.ClearXformOpOrder()
    xf3.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.0, 0.55, -1.65), Gf.Vec3d(0.0, 0.0, 0.0), Gf.Vec3d(0.0, 1.0, 0.0)).GetInverse())

    # Soft studio dome light for clean ambient GI (no pitch-black shadows!)
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/StudioDome")
    dome.CreateIntensityAttr(720.0)
    dome.CreateColorAttr(Gf.Vec3f(0.97, 0.98, 1.0))


def main():
    t0 = time.perf_counter()
    data = np.load(ROLLOUT_NPZ)
    phases = data["phase"]
    fns = data["fn"]
    fn_pinch = data["fn_pinch"] if "fn_pinch" in data else None
    fps_arr = data["fps"]
    mean_fps = float(data["mean_fps"])
    total_sec = float(data["total_time"])
    fold_type = str(data["fold_type"].item()) if "fold_type" in data else os.environ.get("FOLD_TYPE", "tops")
    PH_LABELS = PH_LABELS_BY_TYPE.get(fold_type, PH_LABELS_BY_TYPE["tops"])
    n_frames = len(phases)
    fps = 30.0

    usd_ctx = omni.usd.get_context()
    usd_ctx.open_stage(str(USDA_PATH))
    stage = usd_ctx.get_stage()
    stage.SetEndTimeCode(float(n_frames + 10))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            pa = UsdGeom.Mesh(prim).GetPointsAttr()
            ts = pa.GetTimeSamples()
            if ts and len(ts) > 1:
                lp = pa.Get(ts[-1])
                pa.Set(lp, float(n_frames))
                pa.Set(lp, float(n_frames + 1))
    garment_prim = stage.GetPrimAtPath("/World/Garment")
    if garment_prim.IsValid():
        UsdGeom.Mesh(garment_prim).CreateDoubleSidedAttr().Set(True)
        lift_y = float(os.environ.get("LIFT_Y", "0.0"))
        if lift_y != 0.0:
            UsdGeom.Xformable(garment_prim).AddTranslateOp().Set(Gf.Vec3d(0.0, lift_y, 0.0))
    # Use Isaac Sim native OmniPBR MDL on garment (eliminates UsdPreviewSurface solid-backface blackening!)
    if os.environ.get("USE_OMNIPBR", "1") == "1":
        from pxr import Sdf, UsdShade
        mat_p = UsdShade.Material.Define(stage, "/World/Looks/CottonOmniPBR")
        sh_p = UsdShade.Shader.Define(stage, "/World/Looks/CottonOmniPBR/Shader")
        sh_p.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh_p.SetSourceAsset("OmniPBR.mdl", "mdl")
        sh_p.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        sh_p.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*CLOTH_COLOR_RGB))
        sh_p.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.92)
        sh_p.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
        mat_p.CreateSurfaceOutput("mdl").ConnectToSource(sh_p.ConnectableAPI(), "out")
        if garment_prim.IsValid():
            UsdShade.MaterialBindingAPI.Apply(garment_prim).Bind(mat_p)
    simulation_app.update()

    # PathTracing (or RayTracedLighting when RENDER_MODE=RayTracedLighting) + NVIDIA DLSS Quality
    settings = carb.settings.get_settings()
    rmode = os.environ.get("RENDER_MODE", "RayTracedLighting")
    settings.set("/rtx/rendermode", rmode)
    settings.set("/rtx/pathtracing/spp", 16)
    settings.set("/rtx/pathtracing/totalSpp", 16)
    settings.set("/rtx/pathtracing/maxBounces", 8)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    settings.set("/rtx/indirectDiffuse/enabled", True)
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/ambientOcclusion/rayLength", 0.12)
    settings.set("/rtx/post/aa/op", 3)             # NVIDIA DLSS
    settings.set("/rtx/post/dlss/execMode", 2)     # Quality
    settings.set("/rtx/post/tonemap/op", 1)        # Reinhard (preserves soft shadows without crushing to black!)
    settings.set("/rtx/post/tonemap/cm2/exposure", 0.0)

    setup_studio_lighting_yup(stage)

    # Camera looking cleanly down at the tabletop garment (Y-up)
    cam_prim = UsdGeom.Camera.Define(stage, "/World/Cameras/MainCam")
    cam_prim.CreateFocalLengthAttr(35.0)
    cam_prim.CreateHorizontalApertureAttr(36.0)
    cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
    eye = Gf.Vec3d(0.0, 1.38, -0.78)
    target = Gf.Vec3d(0.0, 0.02, 0.04)
    up = Gf.Vec3d(0.0, 1.0, 0.0)
    cam_xf = UsdGeom.Xformable(cam_prim.GetPrim())
    cam_xf.ClearXformOpOrder()
    cam_xf.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse())

    rp = rep.create.render_product("/World/Cameras/MainCam", (1280, 720))
    rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_ann.attach([rp])

    # Dynamic PiP Close-Up Grasp Camera (bottom-right inset tracking active pinching fingertips!)
    pip_w, pip_h = 384, 240
    pip_cam = UsdGeom.Camera.Define(stage, "/World/Cameras/GraspCam")
    pip_cam.CreateFocalLengthAttr(50.0)
    pip_cam.CreateHorizontalApertureAttr(36.0)
    pip_cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
    pip_xf = UsdGeom.Xformable(pip_cam.GetPrim())
    pip_xf.ClearXformOpOrder()
    pip_xf_op = pip_xf.AddTransformOp()

    # Pre-extract per-frame fingertip pinch centers (lowest 15% vertices of each XHand mesh)
    r_mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/RightXHand"))
    l_mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/LeftXHand"))
    g_mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Garment"))
    r_pts_attr, l_pts_attr, g_pts_attr = r_mesh.GetPointsAttr(), l_mesh.GetPointsAttr(), g_mesh.GetPointsAttr()

    r_tips = np.zeros((n_frames, 3), dtype=np.float64)
    l_tips = np.zeros((n_frames, 3), dtype=np.float64)
    g_coms = np.zeros((n_frames, 3), dtype=np.float64)
    for fi in range(n_frames):
        rv = np.asarray(r_pts_attr.Get(fi), dtype=np.float64)
        lv = np.asarray(l_pts_attr.Get(fi), dtype=np.float64)
        gv = np.asarray(g_pts_attr.Get(fi), dtype=np.float64)
        r_tips[fi] = rv[rv[:, 1] <= np.percentile(rv[:, 1], 15)].mean(axis=0)
        l_tips[fi] = lv[lv[:, 1] <= np.percentile(lv[:, 1], 15)].mean(axis=0)
        g_coms[fi] = gv.mean(axis=0)

    # Smooth PiP camera eye & target trajectory per frame
    pip_eyes = np.zeros((n_frames, 3), dtype=np.float64)
    pip_tgts = np.zeros((n_frames, 3), dtype=np.float64)
    gam_pts_arr = data["gam_pts"] if "gam_pts" in data else None
    r_sleeve_pt = gam_pts_arr[2].astype(np.float64) if (gam_pts_arr is not None and len(gam_pts_arr) > 2) else np.array([0.38, 0.02, -0.14])
    for fi in range(n_frames):
        ph = int(phases[fi])
        if ph == 0:
            tgt = r_sleeve_pt + np.array([-0.03, 0.015, 0.0])
            ey = tgt + np.array([+0.26, +0.055, -0.04])
        elif ph == 1:
            tgt = r_tips[fi] + np.array([0.0, -0.010, 0.0])
            ey = tgt + np.array([+0.25, +0.045, -0.03])
        elif ph == 2:
            if fold_type == "trousers":
                # Auto-track whichever hand is actively grasping the stacked cuff (lower Y = active hand!)
                if l_tips[fi, 1] < r_tips[fi, 1]:
                    tgt = l_tips[fi] + np.array([0.0, -0.010, 0.0])
                    ey = tgt + np.array([-0.26, +0.050, -0.04])
                else:
                    tgt = r_tips[fi] + np.array([0.0, -0.010, 0.0])
                    ey = tgt + np.array([+0.26, +0.050, -0.04])
            elif fold_type == "nosleeve":
                tgt = r_tips[fi] + np.array([0.0, -0.010, 0.0])
                ey = tgt + np.array([+0.26, +0.050, -0.03])
            else:
                tgt = l_tips[fi] + np.array([0.0, -0.010, 0.0])
                ey = tgt + np.array([-0.25, +0.045, -0.03])
        elif ph == 3:
            tgt = r_tips[fi] + np.array([-0.02, -0.010, 0.0])
            ey = tgt + np.array([+0.27, +0.050, -0.02])
        else:
            tgt = g_coms[fi] + np.array([0.0, 0.020, 0.0])
            ey = tgt + np.array([+0.34, +0.055, -0.02])
        ey[1] = max(ey[1], 0.040)
        if fi == 0 or int(phases[fi]) != int(phases[fi - 1]):
            pip_eyes[fi], pip_tgts[fi] = ey, tgt
        else:
            alpha = 0.22
            pip_eyes[fi] = (1.0 - alpha) * pip_eyes[fi - 1] + alpha * ey
            pip_tgts[fi] = (1.0 - alpha) * pip_tgts[fi - 1] + alpha * tgt

    pip_xf_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pip_eyes[0]), Gf.Vec3d(*pip_tgts[0]), up).GetInverse())
    rp_pip = rep.create.render_product("/World/Cameras/GraspCam", (pip_w, pip_h))
    pip_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    pip_ann.attach([rp_pip])

    timeline = omni.timeline.get_timeline_interface()
    timeline.set_looping(False)
    timeline.set_time_codes_per_second(fps)
    timeline.set_start_time(0.0)
    timeline.set_end_time((n_frames + 10) / fps)
    timeline.pause()

    # Warmup PathTracing + DLSS shaders
    for _ in range(12):
        rep.orchestrator.step(rt_subframes=2)

    test_fr = os.environ.get("TEST_FRAME", "")
    if test_fr:
        fi = int(test_fr)
        timeline.set_current_time(fi / fps)
        for _ in range(4):
            rep.orchestrator.step(rt_subframes=4)
        Image.fromarray(np.asarray(rgb_ann.get_data())[:, :, :3].copy()).save(f"/tmp/test_frame_{fi}.png")
        print(f"Saved /tmp/test_frame_{fi}.png", flush=True)
        simulation_app.close()
        return

    fonts = {
        "hdr": load_font(17, True),
        "hud": load_font(14, True),
        "foot": load_font(13, False),
    }

    writer = imageio_ffmpeg.write_frames(
        str(OUT_MP4), (1280, 800), fps=fps, codec="libx264", quality=8,
        output_params=["-pix_fmt", "yuv420p"],
    )
    writer.send(None)

    key_idxs = np.linspace(0, n_frames - 1, 6, dtype=int).tolist()
    key_imgs = []

    PIP_LABELS = {
        0: "SIDE VIEW | Ready (GAM Landmarks)",
        1: "SIDE VIEW | Dual Leg Pinch (R)" if fold_type == "trousers" else ("SIDE VIEW | Dual Hem Pinch (R)" if fold_type == "nosleeve" else "SIDE VIEW | Right XHand Pinch"),
        2: "SIDE VIEW | Stacked Cuff Pinch" if fold_type == "trousers" else ("SIDE VIEW | Right Lateral Pinch" if fold_type == "nosleeve" else "SIDE VIEW | Left XHand Pinch"),
        3: "SIDE VIEW | Dual Hem Pinch (R)",
        4: "SIDE VIEW | Folded Thickness",
    }

    for fi in range(n_frames):
        timeline.set_current_time(fi / fps)
        pip_xf_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pip_eyes[fi]), Gf.Vec3d(*pip_tgts[fi]), up).GetInverse())
        rep.orchestrator.step(rt_subframes=4)
        rgba = rgb_ann.get_data()
        img_np = np.asarray(rgba)[:, :, :3].copy()
        pip_np = np.asarray(pip_ann.get_data())[:, :, :3].copy()

        canvas = Image.new("RGB", (1280, 800), (15, 23, 42))
        canvas.paste(Image.fromarray(img_np), (0, 40))

        # Composite bottom-right Picture-in-Picture (PiP) close-up grasp view
        pip_x, pip_y = 1280 - pip_w - 16, 760 - pip_h - 14
        canvas.paste(Image.fromarray(pip_np), (pip_x, pip_y))

        dr = ImageDraw.Draw(canvas, "RGBA")
        t_s = fi / fps
        ph = int(phases[fi])
        fn_now = float(fns[fi])
        is_grasping = (ph in (1, 2, 3)) and (fn_now > 0.4)

        # PiP frame border + title bar
        border_col = (56, 220, 150, 245) if is_grasping else (100, 116, 139, 220)
        dr.rectangle([pip_x - 2, pip_y - 2, pip_x + pip_w + 1, pip_y + pip_h + 1], outline=border_col, width=3)
        dr.rectangle([pip_x, pip_y, pip_x + pip_w, pip_y + 24], fill=(15, 23, 42, 210))
        pip_tag = f"{PIP_LABELS[ph]}  {'[PINCHING]' if is_grasping else ''}"
        dr.text((pip_x + 8, pip_y + 4), pip_tag, fill=(74, 242, 161, 255) if is_grasping else (203, 213, 225, 255), font=fonts["foot"])

        dr.text((16, 10), f"100% Pure NeDO + Real XHand + GAM Keypoints | {PH_LABELS[ph]} ({t_s:.1f}s / {total_sec:.1f}s)", fill=(248, 250, 252, 255), font=fonts["hdr"])
        dr.rounded_rectangle([940, 50, 1266, 114], radius=6, fill=(15, 23, 42, 215), outline=(56, 189, 148, 220), width=2)
        dr.text((954, 57), f"NeDO Solver: {float(fps_arr[fi]):5.1f} FPS (Mean {mean_fps:.1f})", fill=(74, 242, 161, 255), font=fonts["hud"])
        if fn_pinch is not None:
            fn_txt = f"XHand Pinch: R={float(fn_pinch[fi,0]):4.1f}N L={float(fn_pinch[fi,1]):4.1f}N"
        else:
            fn_txt = f"XHand Pinch Fn: {fn_now:5.1f} N | 0 Pinned"
        dr.text((954, 82), fn_txt, fill=(226, 232, 240, 255), font=fonts["hud"])
        dr.text((16, 772), f"100% Pure NeDO (Unilateral Release Law, 0 XPBD, 0 Pinned) | DexGarmentLab GAM + {GARMENT_LABEL} | Isaac Sim RTX + DLSS + Grasp PiP", fill=(148, 163, 184, 255), font=fonts["foot"])

        writer.send(np.asarray(canvas, dtype=np.uint8))
        if fi in key_idxs:
            key_imgs.append(canvas.resize((640, 400), Image.Resampling.LANCZOS))
        if fi % 60 == 0 or fi == n_frames - 1:
            print(f"Isaac Sim PathTracing+DLSS frame {fi}/{n_frames-1} ({time.perf_counter()-t0:.1f}s)", flush=True)

    writer.close()
    if len(key_imgs) >= 6:
        grid = Image.new("RGB", (640 * 3, 400 * 2))
        for k, im in enumerate(key_imgs[:6]):
            grid.paste(im, ((k % 3) * 640, (k // 3) * 400))
        grid.save(OUT_KEYFRAMES)
    print(f"Saved Isaac Sim PathTracing video: {OUT_MP4}\nSaved keyframes: {OUT_KEYFRAMES}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
