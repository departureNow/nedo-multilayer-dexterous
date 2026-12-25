"""Render the NeDO Rigid-Elastic Gripper-Bunny rollout to MP4, keyframes, and diagnostic plots."""
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pyvista as pv

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "gripper_bunny"


def phase_label(t: float, phases: dict) -> str:
    if t < phases["settle_end"]:
        return "Phase 1: Settle"
    if t < phases["clamp_end"]:
        return "Phase 2: Clamp (Two-Way PD)"
    if t < phases["lift_end"]:
        return "Phase 3: Friction Lift"
    if t < phases["hold_end"]:
        return "Phase 4: Mid-Air Hold"
    if t < phases["release_end"]:
        return "Phase 5: Release"
    return "Phase 6: Elastic Drop & Bounce"


def render_video_and_keyframes(out_dir: Path = OUT_DIR):
    data = np.load(out_dir / "rollout.npz")
    summary = json.loads((out_dir / "summary.json").read_text())

    elastic = data["positions"]
    body = data["body_positions"]
    faces = data["faces"]
    body_faces = data["body_faces"]
    body_comp = data["body_face_component_id"]
    times = data["times"]
    dt = float(data["dt"])
    fps = 1.0 / dt
    phases = summary["phases"]
    body_colors = summary["body_colors"]

    width, height = 1280, 720
    plotter = pv.Plotter(window_size=(width, height), off_screen=True)
    plotter.set_background("#f8fafc", top="#e2e8f0")
    plotter.enable_anti_aliasing("ssaa")

    items = []
    # Add each rigid body component with its own material color
    for comp_id in np.unique(body_comp):
        c_faces = body_faces[body_comp == comp_id]
        ids, local = np.unique(c_faces, return_inverse=True)
        cells = np.column_stack([np.full(len(c_faces), 3), local.reshape(-1, 3)]).ravel()
        mesh = pv.PolyData(body[0, ids], cells)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        color = body_colors[int(comp_id)] if int(comp_id) < len(body_colors) else "#94a3b8"
        specular = 0.05 if comp_id == 0 else 0.35
        ambient = 0.45 if comp_id == 0 else 0.30
        actor = plotter.add_mesh(mesh, color=color, smooth_shading=False, ambient=ambient, specular=specular)
        actor.prop.interpolation = "phong"
        items.append((mesh, body, ids, False))

    # Add elastic Stanford Bunny
    e_ids, e_local = np.unique(faces, return_inverse=True)
    e_cells = np.column_stack([np.full(len(faces), 3), e_local.reshape(-1, 3)]).ravel()
    bunny_mesh = pv.PolyData(elastic[0, e_ids], e_cells)
    bunny_mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
    bunny_actor = plotter.add_mesh(
        bunny_mesh,
        color="#e07a5f",
        smooth_shading=True,
        ambient=0.32,
        diffuse=0.72,
        specular=0.22,
        specular_power=25.0,
    )
    bunny_actor.prop.interpolation = "phong"
    items.append((bunny_mesh, elastic, e_ids, True))

    # Add connecting vertical finger stems between palm and left/right jaws for visual clarity
    stem_meshes = []
    for jaw_idx in (2, 3):
        jaw_faces = body_faces[body_comp == jaw_idx]
        jaw_ids = np.unique(jaw_faces)
        palm_faces = body_faces[body_comp == 1]
        palm_ids = np.unique(palm_faces)
        cyl = pv.Cylinder(center=(0, 0.18, 0), direction=(0, 1, 0), radius=0.011, height=0.14, resolution=16)
        plotter.add_mesh(cyl, color="#475569", smooth_shading=True, ambient=0.30, specular=0.35)
        stem_meshes.append((cyl, jaw_ids, palm_ids))

    center = np.array([0.0, 0.21, 0.0])
    cam_pos = center + np.array([0.78, 0.28, 0.56])
    plotter.camera_position = [cam_pos, center, (0.0, 1.0, 0.0)]
    plotter.camera.view_angle = 36.0

    # Keyframe timestamps to capture
    key_times = [0.20, 0.80, 1.50, 2.15, 2.85]
    key_indices = [int(np.argmin(np.abs(times - kt))) for kt in key_times]
    key_frames = {}

    video_path = out_dir / "gripper_bunny.mp4"
    proc = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", f"{fps:.2f}",
            "-i", "-", "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(video_path),
        ],
        stdin=subprocess.PIPE,
    )

    try:
        for idx in range(len(elastic)):
            for mesh, verts, ids, smooth in items:
                mesh.points = verts[idx, ids]
                mesh.clear_point_data()
                mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)

            # Update connecting finger stems
            for cyl, jaw_ids, palm_ids in stem_meshes:
                j_pts = body[idx, jaw_ids]
                p_pts = body[idx, palm_ids]
                j_top = float(j_pts[:, 1].max())
                p_bot = float(p_pts[:, 1].min())
                z_mid = float(0.5 * (j_pts[:, 2].min() + j_pts[:, 2].max()))
                h = max(0.02, p_bot - j_top)
                new_cyl = pv.Cylinder(
                    center=(0.0, j_top + 0.5 * h, z_mid),
                    direction=(0.0, 1.0, 0.0),
                    radius=0.011,
                    height=h,
                    resolution=16,
                )
                cyl.points = new_cyl.points

            t = float(times[idx])
            plotter.add_text(
                f"NeDO Rigid-Elastic Coupling | t = {t:.2f} s | {phase_label(t, phases)}",
                position="upper_left",
                font_size=13,
                color="#0f172a",
                name="hud",
            )
            plotter.render()
            frame = np.ascontiguousarray(plotter.screenshot(return_img=True)[:, :, :3])
            proc.stdin.write(frame.tobytes())
            if idx in key_indices:
                key_frames[idx] = frame.copy()
    finally:
        proc.stdin.close()
        rc = proc.wait()
        plotter.close()
        if rc != 0:
            raise RuntimeError("ffmpeg encoding failed")

    print(f"Saved video: {video_path} ({len(elastic)} frames @ {fps:.1f} fps)", flush=True)

    # Compose 5-panel keyframe strip
    thumbs = []
    tw, th = 512, 288
    for idx in key_indices:
        im = Image.fromarray(key_frames[idx]).resize((tw, th), Image.Resampling.LANCZOS)
        thumbs.append(im)
    strip = Image.new("RGB", (tw * len(thumbs), th), (255, 255, 255))
    for i, im in enumerate(thumbs):
        strip.paste(im, (i * tw, 0))
    kf_path = out_dir / "keyframes.png"
    strip.save(kf_path)
    print(f"Saved keyframes: {kf_path}", flush=True)


def render_diagnostics(out_dir: Path = OUT_DIR):
    summary = json.loads((out_dir / "summary.json").read_text())
    hist = summary["history"]
    phases = summary["phases"]
    mg = summary["bunny_mass_kg"] * 9.81

    t = np.array([r["time"] for r in hist])
    com_y = np.array([r["bunny_com_y"] for r in hist])
    y_min = np.array([r["bunny_y_min"] for r in hist])
    jaw_y = np.array([r["jaw_y"] for r in hist])
    fn_l = np.array([r["left_jaw_normal_N"] for r in hist])
    fn_r = np.array([r["right_jaw_normal_N"] for r in hist])
    fy_sum = -np.array([r["left_jaw_fric_y_N"] + r["right_jaw_fric_y_N"] for r in hist])
    deflect = np.array([r["jaw_deflect_mm"] for r in hist])
    min_det = np.array([r["min_det_F"] for r in hist])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=160)

    def add_phase_lines(ax):
        for k in ("settle_end", "clamp_end", "lift_end", "hold_end", "release_end"):
            ax.axvline(phases[k], color="#94a3b8", ls="--", lw=0.9, alpha=0.8)

    # Panel 1: Height trajectory
    ax = axes[0]
    add_phase_lines(ax)
    ax.plot(t, jaw_y, label="Rigid Jaw Y", color="#475569", lw=2.0)
    ax.plot(t, com_y, label="Elastic Bunny COM Y", color="#e07a5f", lw=2.2)
    ax.plot(t, y_min, label="Bunny Bottom Y", color="#2a9d8f", lw=1.6, ls="-.")
    ax.set_title("Vertical Trajectory (Lift & Hold)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Height (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 2: Two-way contact forces
    ax = axes[1]
    add_phase_lines(ax)
    ax.plot(t, fn_l, label="Left Jaw Normal |Fn|", color="#2563eb", lw=1.8)
    ax.plot(t, fn_r, label="Right Jaw Normal |Fn|", color="#7c3aed", lw=1.8, ls="--")
    ax.plot(t, fy_sum, label="Total Upward Friction Fy", color="#d97706", lw=2.0)
    ax.axhline(mg, color="#dc2626", ls=":", lw=1.4, label=f"Bunny Weight mg={mg:.1f} N")
    ax.set_title("Two-Way Contact Reaction Forces")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force (N)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    # Panel 3: Inversion-free & PD compliance
    ax = axes[2]
    add_phase_lines(ax)
    l1 = ax.plot(t, min_det, label="Min Tet det(F)", color="#059669", lw=2.0)
    ax.axhline(0.0, color="#dc2626", ls=":", lw=1.2)
    ax.set_ylabel("Min det(F) (>0 inversion-free)", color="#059669")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Time (s)")
    ax.set_title("Elastic Stability & PD Jaw Compliance")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    l2 = ax2.plot(t, deflect, label="PD Jaw Deflection (mm)", color="#ea580c", lw=1.8, ls="--")
    ax2.set_ylabel("Jaw Deflection (mm)", color="#ea580c")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="lower left")

    fig.tight_layout()
    diag_path = out_dir / "diagnostics.png"
    fig.savefig(diag_path)
    plt.close(fig)
    print(f"Saved diagnostics: {diag_path}", flush=True)


if __name__ == "__main__":
    render_video_and_keyframes()
    render_diagnostics()
