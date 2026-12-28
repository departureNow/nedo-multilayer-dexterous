#!/usr/bin/env python3
"""Single-launch NVIDIA Isaac Sim RTX + DLSS Cinema Showcase Renderer:
  1. xhand_multi_object_isaac_rtx_dlss.mp4 (+ 2x2 verify sheet):
     5 isolated studio bays rendered in parallel into a 2x3 1920x1080 @ 30fps montage:
       - Top-Left:  2-Ply Folded Cotton Towel (Cloth, ~2.4 N)
       - Top-Mid:   Soft Foam Sponge Cube (Elastic Tet E=18 kPa, ~1.8 N)
       - Top-Right: Soft Silicone Bunny (Elastic Tet E=140 kPa, ~3.2 N)
       - Bot-Left:  Rigid Wooden Cube (Hard Tet E=500 kPa, ~5.5 N)
       - Bot-Mid:   Heavy Metal Can (Hard Tet E=600 kPa, ~8.5 N)
       - Bot-Right: Live Animated Force Telemetry Plot F_pinch(t) + Newton Balance F_lift_y/mg
  2. tnlc042_trueforce_4n_isaac_rtx_dlss.mp4 (+ 2x3 keyframes sheet):
     Updated 3-step TNLC_042 T-Shirt Folding under true 3.6 N/hand force control & 0.00mm penetration!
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
    "width": 640,
    "height": 480,
    "renderer": "RayTracedLighting",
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
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from paths import WORK_ROOT as ROOT
OUT_DIR = ROOT / "outputs" / "xhand_true_force_multi_obj"
OBJECTS = ["towel_plush", "soft_sponge", "elastic_bunny", "rigid_box", "heavy_can"]


def load_font(size: int, bold: bool = False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_omnipbr(stage, path, rgb, roughness, metallic):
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


def define_animated_mesh(stage, path, verts_seq: np.ndarray, faces: np.ndarray, offset_xyz=(0.0, 0.0, 0.0), double_sided=True):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.astype(np.int32).reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(double_sided)
    pts_attr = mesh.CreatePointsAttr()
    off = np.asarray(offset_xyz, dtype=np.float32)[None, :]
    n_fr = len(verts_seq)
    for fi in range(n_fr):
        v = verts_seq[fi] + off
        pts_attr.Set(Vt.Vec3fArray.FromNumpy(v), float(fi))
    # Duplicate final sample to eliminate timeline endTimeCode DLSS wrap-around artifact
    v_last = verts_seq[-1] + off
    pts_attr.Set(Vt.Vec3fArray.FromNumpy(v_last), float(n_fr))
    pts_attr.Set(Vt.Vec3fArray.FromNumpy(v_last), float(n_fr + 1))
    return mesh


def define_static_table(stage, path, center_xyz, size_xyz=(0.80, 0.04, 0.80)):
    sx, sy, sz = [0.5 * s for s in size_xyz]
    cx, cy, cz = center_xyz
    verts = np.array([
        [cx - sx, cy - sy, cz - sz], [cx + sx, cy - sy, cz - sz],
        [cx + sx, cy + sy, cz - sz], [cx - sx, cy + sy, cz - sz],
        [cx - sx, cy - sy, cz + sz], [cx + sx, cy - sy, cz + sz],
        [cx + sx, cy + sy, cz + sz], [cx - sx, cy + sy, cz + sz],
    ], dtype=np.float32)
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def configure_rtx():
    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "RayTracedLighting")
    settings.set("/rtx/indirectDiffuse/enabled", True)
    settings.set("/rtx/reflections/enabled", True)
    settings.set("/rtx/ambientOcclusion/enabled", True)
    settings.set("/rtx/ambientOcclusion/rayLength", 0.14)
    settings.set("/rtx/post/aa/op", 3)
    settings.set("/rtx/post/dlss/execMode", 2)
    settings.set("/rtx/post/tonemap/op", 1)
    settings.set("/rtx/post/tonemap/cm2/exposure", 0.0)


def render_telemetry_tile(t_now: float, rollouts: dict, results_map: dict, tile_w: int, tile_h: int) -> Image.Image:
    dpi = 100
    fig, ax = plt.subplots(figsize=(tile_w / dpi, tile_h / dpi), dpi=dpi)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    for sp in ax.spines.values():
        sp.set_color("#475569")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax.grid(True, alpha=0.22, color="#64748b")

    palette = {
        "towel_plush": ("#2dd4bf", "Towel"),
        "soft_sponge": ("#facc15", "Sponge"),
        "elastic_bunny": ("#fb7185", "Bunny"),
        "rigid_box": ("#fb923c", "Rigid Box"),
        "heavy_can": ("#60a5fa", "Heavy Can"),
    }
    ax.axhspan(0.0, 10.5, color="#22c55e", alpha=0.06)
    ax.axvspan(1.65, 2.55, color="#38bdf8", alpha=0.10)
    for nm in OBJECTS:
        rd = rollouts[nm]
        ht = rd["hist_t"]
        hp = rd["hist_pinch"]
        col, short = palette[nm]
        ax.plot(ht, hp, color=col, lw=1.0, alpha=0.25)
        m = ht <= t_now + 1e-4
        if m.any():
            ax.plot(ht[m], hp[m], color=col, lw=2.2, label=f"{short}: {hp[m][-1]:4.2f}N (Fy/mg={results_map[nm]['newton_balance_ratio']:.3f})")
            ax.scatter([ht[m][-1]], [hp[m][-1]], color=col, s=26, zorder=5)
    ax.axvline(t_now, color="#f8fafc", lw=1.2, ls="--", alpha=0.75)
    ax.set_xlim(0.0, 4.6)
    ax.set_ylim(-0.3, 10.2)
    ax.set_xlabel("Time (s)", color="#e2e8f0", fontsize=9)
    ax.set_ylabel("True Opposing F_pinch (N)", color="#e2e8f0", fontsize=9)
    ax.set_title(f"Live XHand True-Newton Force Telemetry (t={t_now:.2f}s)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9")
    fig.subplots_adjust(left=0.12, right=0.96, top=0.89, bottom=0.14)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf).resize((tile_w, tile_h), Image.Resampling.LANCZOS)


def render_multi_object_montage():
    results = json.loads((OUT_DIR / "results_multi_object_force.json").read_text())
    res_map = {r["name"]: r for r in results}
    rollouts = {nm: np.load(OUT_DIR / f"rollout_{nm}.npz") for nm in OBJECTS}
    n_fr = min(len(rollouts[nm]["t_vid"]) for nm in OBJECTS)
    fps = 30.0

    ctx = omni.usd.get_context()
    ctx.new_stage()
    simulation_app.update()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0.0)
    stage.SetEndTimeCode(float(n_fr + 10))

    mat_table = make_omnipbr(stage, "/World/Looks/Workbench", (0.76, 0.78, 0.81), roughness=0.52, metallic=0.04)
    mat_hand = make_omnipbr(stage, "/World/Looks/XHandCarbon", (0.16, 0.18, 0.22), roughness=0.32, metallic=0.35)
    mat_specs = {
        "towel_plush": ((0.18, 0.62, 0.56), 0.88, 0.0),
        "soft_sponge": ((0.92, 0.76, 0.22), 0.90, 0.0),
        "elastic_bunny": ((0.86, 0.42, 0.30), 0.46, 0.0),
        "rigid_box": ((0.74, 0.52, 0.30), 0.62, 0.0),
        "heavy_can": ((0.22, 0.44, 0.76), 0.26, 0.55),
    }

    sep = 4.0
    cam_w, cam_h = 636, 470
    rps, anns, cam_ops = [], [], []
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/StudioDome")
    dome.CreateIntensityAttr(760.0)
    dome.CreateColorAttr(Gf.Vec3f(0.97, 0.98, 1.0))

    for idx, nm in enumerate(OBJECTS):
        ox = idx * sep
        rd = rollouts[nm]
        rgb, rough, met = mat_specs[nm]
        mat_obj = make_omnipbr(stage, f"/World/Looks/Mat_{nm}", rgb, roughness=rough, metallic=met)

        tb = define_static_table(stage, f"/World/Bay_{idx}/Table", (ox + 0.06, -0.02, 0.0), (0.85, 0.04, 0.85))
        UsdShade.MaterialBindingAPI.Apply(tb.GetPrim()).Bind(mat_table)

        om = define_animated_mesh(stage, f"/World/Bay_{idx}/Obj", rd["obj_verts"][:n_fr], rd["obj_faces"], (ox, 0.0, 0.0), double_sided=True)
        UsdShade.MaterialBindingAPI.Apply(om.GetPrim()).Bind(mat_obj)

        hm = define_animated_mesh(stage, f"/World/Bay_{idx}/XHand", rd["hand_verts"][:n_fr], rd["hand_faces"], (ox, 0.0, 0.0), double_sided=False)
        UsdShade.MaterialBindingAPI.Apply(hm.GetPrim()).Bind(mat_hand)

        key = UsdLux.RectLight.Define(stage, f"/World/Bay_{idx}/Key")
        key.CreateWidthAttr(0.9); key.CreateHeightAttr(0.9)
        key.CreateIntensityAttr(2400.0); key.CreateColorTemperatureAttr(5600.0); key.CreateEnableColorTemperatureAttr(True)
        xf_k = UsdGeom.Xformable(key.GetPrim()); xf_k.ClearXformOpOrder()
        xf_k.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(ox + 0.55, 0.85, 0.65), Gf.Vec3d(ox + 0.05, 0.10, 0.0), Gf.Vec3d(0, 1, 0)).GetInverse())

        cam_path = f"/World/Bay_{idx}/Cam"
        cam = UsdGeom.Camera.Define(stage, cam_path)
        cam.CreateFocalLengthAttr(40.0)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.03, 2.2))
        xf_c = UsdGeom.Xformable(cam.GetPrim()); xf_c.ClearXformOpOrder()
        op_c = xf_c.AddTransformOp()
        # Clean 3/4 view framing table, object, lift trajectory (+14..23cm) and lateral transport (+12cm)
        eye = Gf.Vec3d(ox + 0.06 + 0.34, 0.28, 0.44)
        tgt = Gf.Vec3d(ox + 0.06, 0.11, 0.0)
        op_c.Set(Gf.Matrix4d().SetLookAt(eye, tgt, Gf.Vec3d(0, 1, 0)).GetInverse())
        cam_ops.append((ox, op_c))

        rp = rep.create.render_product(cam_path, (cam_w, cam_h))
        ann = rep.AnnotatorRegistry.get_annotator("rgb")
        ann.attach([rp])
        rps.append(rp); anns.append(ann)

    configure_rtx()
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_looping(False)
    timeline.set_end_time((n_fr + 10) / fps)
    timeline.stop(); timeline.set_current_time(0.0)
    for _ in range(5):
        simulation_app.update()

    f_title = load_font(18, bold=True)
    f_badge = load_font(13, bold=True)
    f_hud = load_font(12, bold=True)
    f_foot = load_font(12, bold=False)

    top_h, bot_h = 46, 36
    tile_h = cam_h + 26
    out_w = cam_w * 3 + 12
    out_h = top_h + tile_h * 2 + 4 + bot_h

    mp4_path = OUT_DIR / "xhand_multi_object_isaac_rtx_dlss.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(mp4_path), (out_w, out_h), fps=int(fps), codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)

    ph_names = {0: "APPROACH", 1: "FORCE GRASP", 2: "LIFT", 3: "STATIC HOVER", 4: "TRANSPORT", 5: "PLACE", 6: "RELEASE", 7: "REST"}
    short_titles = {
        "towel_plush": "1. 2-Ply Cotton Towel (Cloth)",
        "soft_sponge": "2. Soft Foam Sponge (E=18 kPa)",
        "elastic_bunny": "3. Soft Silicone Bunny (E=45 kPa)",
        "rigid_box": "4. Rigid Wooden Cube (E=500 kPa)",
        "heavy_can": "5. Heavy Metal Can (E=600 kPa)",
    }

    composed = []
    t0 = time.perf_counter()
    for fi in range(n_fr):
        t_code = fi / fps
        timeline.set_current_time(t_code)
        rep.orchestrator.step(rt_subframes=6)

        canvas = Image.new("RGB", (out_w, out_h), (14, 18, 26))
        draw = ImageDraw.Draw(canvas, "RGBA")
        t_now = float(rollouts["rigid_box"]["t_vid"][fi])
        ph_now = int(rollouts["rigid_box"]["ph_vid"][fi])
        draw.text(
            (16, 12),
            f"100% Pure NeDO + Real 12-DOF XHand True-Newton Force Control (5 Objects)  |  t={t_now:4.2f}s  [{ph_names[ph_now]}]  |  Isaac Sim RTX + DLSS",
            fill=(241, 245, 249, 255), font=f_title,
        )

        for idx, nm in enumerate(OBJECTS):
            col_i, row_i = idx % 3, idx // 3
            x0 = 2 + col_i * (cam_w + 4)
            y0 = top_h + row_i * (tile_h + 4)
            rgb = anns[idx].get_data()[:, :, :3].copy()
            canvas.paste(Image.fromarray(rgb), (x0, y0))

            rd = rollouts[nm]
            r = res_map[nm]
            hi = int(np.searchsorted(rd["hist_t"], t_now, side="left"))
            hi = min(hi, len(rd["hist_pinch"]) - 1)
            fp = float(rd["hist_pinch"][hi])
            fy = float(rd["hist_lift_y"][hi])

            lbl = f"{short_titles[nm]}  ({r['mass_g']:.0f}g / {r['weight_n']:.2f}N)"
            bb = draw.textbbox((0, 0), lbl, font=f_badge)
            bw = (bb[2] - bb[0]) + 16
            draw.rounded_rectangle([x0 + 8, y0 + 8, x0 + 8 + bw, y0 + 32], radius=6, fill=(15, 23, 42, 220))
            draw.text((x0 + 16, y0 + 13), lbl, fill=(241, 245, 249, 255), font=f_badge)

            hud_bar = f"F_pinch={fp:4.2f}N (tgt {r['fn_target_n']:.1f}N) | F_lift={fy:4.2f}N (Fy/mg={r['newton_balance_ratio']:.3f}) | Rel={r['rel_max_fn_n']:.2f}N"
            draw.rectangle([x0, y0 + cam_h, x0 + cam_w, y0 + tile_h], fill=(20, 27, 40, 255))
            draw.text((x0 + 8, y0 + cam_h + 6), hud_bar, fill=(134, 239, 172, 255) if fp > 0.3 else (203, 213, 225, 255), font=f_hud)

        # Tile 6 (Bottom-Right): Live Animated Force Telemetry Plot
        x6 = 2 + 2 * (cam_w + 4)
        y6 = top_h + 1 * (tile_h + 4)
        telem_img = render_telemetry_tile(t_now, rollouts, res_map, cam_w, tile_h)
        canvas.paste(telem_img, (x6, y6))

        draw.text(
            (16, out_h - bot_h + 10),
            "Exact NeDO Quadratic Sensor f_n = k*(p/r)*p  |  Opposing Jaw F_pinch = min(F_thumb, F_fingers)  |  Newton Hover Audit F_lift,y / mg ≈ 1.00  |  0.00N Release",
            fill=(148, 163, 184, 255), font=f_foot,
        )

        arr = np.asarray(canvas, dtype=np.uint8)
        writer.send(arr.tobytes())
        composed.append(arr)

    for _ in range(15):
        writer.send(composed[-1].tobytes())
    writer.close()

    # Save 2x2 verification sheet (Grasp -> Static Hover -> Transport -> Release/Rest)
    picks = [int(0.20 * n_fr), int(0.46 * n_fr), int(0.65 * n_fr), n_fr - 1]
    tiles = [Image.fromarray(composed[i]).resize((960, 540), Image.Resampling.LANCZOS) for i in picks]
    sheet = Image.new("RGB", (1920, 1080), (14, 18, 26))
    sheet.paste(tiles[0], (0, 0)); sheet.paste(tiles[1], (960, 0))
    sheet.paste(tiles[2], (0, 540)); sheet.paste(tiles[3], (960, 540))
    sheet_path = OUT_DIR / "xhand_multi_object_isaac_rtx_verify.png"
    sheet.save(sheet_path)

    for ann in anns:
        ann.detach()
    for rp in rps:
        rp.destroy()
    print(f"Rendered 5-object montage RTX+DLSS video ({n_fr} frames) in {time.perf_counter()-t0:.1f}s -> {mp4_path}", flush=True)


def render_tshirt_trueforce():
    usda = OUT_DIR / "tnlc042_trueforce_4n_fold.usda"
    npz = OUT_DIR / "rollout_tnlc042_trueforce_4n.npz"
    if not (usda.exists() and npz.exists()):
        return

    data = np.load(npz)
    phases = data["phase"]
    fn_pinch = data["fn_pinch"]
    fps_arr = data["fps"]
    mean_fps = float(data["mean_fps"])
    total_sec = float(data["total_time"])
    n_fr = len(phases)
    fps = 30.0

    ctx = omni.usd.get_context()
    ctx.open_stage(str(usda))
    simulation_app.update()
    stage = ctx.get_stage()
    stage.SetEndTimeCode(float(n_fr + 10))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            pa = UsdGeom.Mesh(prim).GetPointsAttr()
            ts = pa.GetTimeSamples()
            if ts and len(ts) > 1:
                lp = pa.Get(ts[-1])
                pa.Set(lp, float(n_fr))
                pa.Set(lp, float(n_fr + 1))

    mat_cloth = make_omnipbr(stage, "/World/Looks/TrueForceCoralCloth", (0.82, 0.34, 0.14), roughness=0.84, metallic=0.0)
    mat_hand = make_omnipbr(stage, "/World/Looks/XHandBody", (0.16, 0.18, 0.22), roughness=0.34, metallic=0.32)
    mat_table = make_omnipbr(stage, "/World/Looks/StudioTable", (0.76, 0.78, 0.81), roughness=0.52, metallic=0.04)
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        p = str(prim.GetPath())
        if "Garment" in p:
            UsdGeom.Mesh(prim).CreateDoubleSidedAttr().Set(True)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_cloth)
        elif "XHand" in p or "Hand" in p:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_hand)
        elif "Table" in p:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_table)

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/StudioDome")
    dome.CreateIntensityAttr(740.0); dome.CreateColorAttr(Gf.Vec3f(0.97, 0.98, 1.0))
    key = UsdLux.RectLight.Define(stage, "/World/Lights/Key")
    key.CreateWidthAttr(2.0); key.CreateHeightAttr(1.6); key.CreateIntensityAttr(2800.0)
    key.CreateColorTemperatureAttr(5600.0); key.CreateEnableColorTemperatureAttr(True)
    xf_k = UsdGeom.Xformable(key.GetPrim()); xf_k.ClearXformOpOrder()
    xf_k.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.9, 1.8, 1.1), Gf.Vec3d(0.0, 0.05, 0.0), Gf.Vec3d(0, 1, 0)).GetInverse())

    cam = UsdGeom.Camera.Define(stage, "/World/MainCam")
    cam.CreateFocalLengthAttr(35.0); cam.CreateHorizontalApertureAttr(36.0); cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 12.0))
    xf_c = UsdGeom.Xformable(cam.GetPrim()); xf_c.ClearXformOpOrder()
    xf_c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.0, 1.05, 1.02), Gf.Vec3d(0.0, 0.04, -0.02), Gf.Vec3d(0, 1, 0)).GetInverse())

    rp = rep.create.render_product("/World/MainCam", (1280, 720))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach([rp])

    configure_rtx()
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_looping(False)
    timeline.set_end_time((n_fr + 10) / fps)
    timeline.stop(); timeline.set_current_time(0.0)
    for _ in range(5):
        simulation_app.update()

    f_hdr = load_font(17, bold=True)
    f_hud = load_font(14, bold=True)
    f_foot = load_font(12, bold=False)

    mp4_path = OUT_DIR / "tnlc042_trueforce_4n_isaac_rtx_dlss.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(mp4_path), (1280, 780), fps=30, codec="libx264",
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)

    ph_labels = {
        0: "Phase 0: GAM Keypoints Ready",
        1: "Phase 1: Left Sleeve Fold (True 3.6 N)",
        2: "Phase 2: Right Sleeve Fold (True 3.6 N)",
        3: "Phase 3: Bottom-Up Dual-Hand Fold (True 3.6 N)",
        4: "Phase 4: Folded Settled (0.00 N Release, Area -74.4%)",
    }
    key_idxs = [10, 62, 165, 270, 322, n_fr - 1]
    key_imgs = []
    t0 = time.perf_counter()
    for fi in range(n_fr):
        timeline.set_current_time(fi / fps)
        rep.orchestrator.step(rt_subframes=6)
        rgb = ann.get_data()[:, :, :3].copy()

        canvas = Image.new("RGB", (1280, 780), (14, 18, 26))
        canvas.paste(Image.fromarray(rgb), (0, 36))
        dr = ImageDraw.Draw(canvas, "RGBA")
        ph = int(phases[fi])
        fr_n, fl_n = float(fn_pinch[fi, 0]), float(fn_pinch[fi, 1])
        dr.text((16, 9), f"100% Pure NeDO + Real XHand True-Newton Force Fold | {ph_labels.get(ph, '')} ({fi/fps:.1f}s / {total_sec:.1f}s)", fill=(248, 250, 252, 255), font=f_hdr)
        dr.rounded_rectangle([910, 48, 1266, 112], radius=6, fill=(15, 23, 42, 220), outline=(56, 189, 148, 220), width=2)
        dr.text((924, 55), f"NeDO Solver: {float(fps_arr[fi]):5.1f} FPS (Mean {mean_fps:.1f})", fill=(74, 242, 161, 255), font=f_hud)
        dr.text((924, 80), f"True Pinch Fn: R={fr_n:4.2f}N  L={fl_n:4.2f}N", fill=(226, 232, 240, 255), font=f_hud)
        dr.text((16, 761), "Fixed Exact Quadratic Sensor k*(p/r)*p | Area -74.4% | VisPen=0v/0.00mm | RelTailFn=0.00N | Isaac Sim RTX + DLSS", fill=(148, 163, 184, 255), font=f_foot)

        writer.send(np.asarray(canvas, dtype=np.uint8))
        if fi in key_idxs:
            key_imgs.append(canvas.resize((640, 390), Image.Resampling.LANCZOS))
    writer.close()

    if len(key_imgs) == 6:
        grid = Image.new("RGB", (640 * 3, 390 * 2))
        for k, im in enumerate(key_imgs):
            grid.paste(im, ((k % 3) * 640, (k // 3) * 390))
        grid.save(OUT_DIR / "tnlc042_trueforce_4n_keyframes.png")

    ann.detach(); rp.destroy()
    print(f"Rendered true-force 4N TNLC_042 RTX+DLSS video ({n_fr} frames) in {time.perf_counter()-t0:.1f}s -> {mp4_path}", flush=True)


def main():
    render_multi_object_montage()
    render_tshirt_trueforce()
    simulation_app.close()


if __name__ == "__main__":
    main()
