"""Render both the 20s Dexterous Hand Grasp and the 8s Elastic Bunny Squeeze demos."""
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


def dex_phase_label(t: float, phases: dict) -> str:
    if t < phases["settle_end"]:
        return "Phase 1: Settle"
    if t < phases["grasp_end"]:
        return "Phase 2: 5-Finger Enveloping Grasp"
    if t < phases["lift_end"]:
        return "Phase 3: Lift"
    if t < phases["hold_end"]:
        return "Phase 4: 10s Static Hold"
    if t < phases["release_end"]:
        return "Phase 5: Release"
    return "Phase 6: Drop & Settle"


def squeeze_phase_label(t: float) -> str:
    if t < 0.4:
        return "Settle"
    if t < 1.8:
        return "Cycle 1: Deep Compression"
    if t < 3.0:
        return "Cycle 1: Hold Squished"
    if t < 4.2:
        return "Cycle 1: Elastic Recovery"
    if t < 4.6:
        return "Rest"
    if t < 5.6:
        return "Cycle 2: Deep Squash"
    if t < 6.2:
        return "Cycle 2: Hold Squashed"
    if t < 7.0:
        return "Cycle 2: Fast Rebound"
    return "Elastic Wobble & Settle"


def render_rollout(
    out_dir: Path,
    video_name: str,
    title_prefix: str,
    label_fn,
    key_times: list[float],
    cam_offset: tuple[float, float, float],
    cam_center: tuple[float, float, float],
):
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
    body_colors = summary["body_colors"]

    width, height = 1280, 720
    plotter = pv.Plotter(window_size=(width, height), off_screen=True)
    plotter.set_background("#f8fafc", top="#e2e8f0")
    plotter.enable_anti_aliasing("ssaa")

    items = []
    for comp_id in np.unique(body_comp):
        c_faces = body_faces[body_comp == comp_id]
        ids, local = np.unique(c_faces, return_inverse=True)
        cells = np.column_stack([np.full(len(c_faces), 3), local.reshape(-1, 3)]).ravel()
        mesh = pv.PolyData(body[0, ids], cells)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        color = body_colors[int(comp_id)] if int(comp_id) < len(body_colors) else "#94a3b8"
        is_ground = int(comp_id) == 0
        actor = plotter.add_mesh(
            mesh,
            color=color,
            smooth_shading=(not is_ground),
            ambient=0.45 if is_ground else 0.30,
            specular=0.05 if is_ground else 0.35,
        )
        actor.prop.interpolation = "phong"
        items.append((mesh, body, ids))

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
    items.append((bunny_mesh, elastic, e_ids))

    center = np.array(cam_center, dtype=np.float64)
    cam_pos = center + np.array(cam_offset, dtype=np.float64)
    plotter.camera_position = [cam_pos, center, (0.0, 1.0, 0.0)]
    plotter.camera.view_angle = 36.0

    key_indices = [int(np.argmin(np.abs(times - kt))) for kt in key_times]
    key_frames = {}

    video_path = out_dir / video_name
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

    ms = summary["mesh_scale"]
    sim_hz = summary["sim_hz"]
    ms_per_step = summary["ms_per_step"]
    rigid_info = (
        f"Hand {ms['hand_links_count']} links ({ms['hand_verts']}V/{ms['hand_faces']}F)"
        if "hand_links_count" in ms
        else f"Rigid {ms['rigid_bodies_count']} bodies ({ms['total_rigid_verts']}V/{ms['total_rigid_faces']}F)"
    )
    meta_line = (
        f"Mesh: Bunny {ms['elastic_verts']:,}V / {ms['elastic_tets']:,} Tets ({ms['elastic_surface_faces']:,}F) + {rigid_info} | "
        f"Sim: {sim_hz:.1f} Hz ({ms_per_step:.2f} ms/step) | Video: {fps:.0f} fps"
    )

    try:
        for idx in range(len(elastic)):
            for mesh, verts, ids in items:
                mesh.points = verts[idx, ids]
                mesh.clear_point_data()
                mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)

            t = float(times[idx])
            plotter.add_text(
                f"{title_prefix} | t = {t:5.2f} s | {label_fn(t)}\n{meta_line}",
                position="upper_left",
                font_size=11,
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

    tw, th = 512, 288
    thumbs = [Image.fromarray(key_frames[idx]).resize((tw, th), Image.Resampling.LANCZOS) for idx in key_indices]
    strip = Image.new("RGB", (tw * len(thumbs), th), (255, 255, 255))
    for i, im in enumerate(thumbs):
        strip.paste(im, (i * tw, 0))
    strip.save(out_dir / "keyframes.png")
    print(f"Rendered {video_path} ({len(elastic)} frames @ {fps:.1f} fps) & keyframes.png", flush=True)


def plot_dex_diagnostics(out_dir: Path):
    s = json.loads((out_dir / "summary.json").read_text())
    h = s["history"]
    phases = s["phases"]
    mg = s["bunny_mass_kg"] * 9.81
    t = np.array([r["time"] for r in h])
    com_y = np.array([r["bunny_com_y"] for r in h])
    y_min = np.array([r["bunny_y_min"] for r in h])
    palm_y = np.array([r["palm_y"] for r in h])
    fn_f = np.array([r["fn_fingers_N"] for r in h])
    fn_t = np.array([r["fn_thumb_N"] for r in h])
    fy_up = np.array([r["fy_fric_total_N"] for r in h])
    min_det = np.array([r["min_det_F"] for r in h])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), dpi=160)
    for ax in axes:
        for k in ("settle_end", "grasp_end", "lift_end", "hold_end", "release_end"):
            ax.axvline(phases[k], color="#94a3b8", ls="--", lw=0.9, alpha=0.8)
        ax.grid(True, alpha=0.3)

    axes[0].plot(t, palm_y, label="Palm Y", color="#334155", lw=1.8)
    axes[0].plot(t, com_y, label="Elastic Bunny COM Y", color="#e07a5f", lw=2.2)
    axes[0].plot(t, y_min, label="Bunny Bottom Y", color="#2a9d8f", lw=1.6, ls="-.")
    axes[0].set_title("20s Vertical Trajectory (10s Static Hold)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Height (m)")
    axes[0].legend(fontsize=8)

    axes[1].plot(t, fn_f, label="4-Finger Normal |Fn|", color="#2563eb", lw=1.8)
    axes[1].plot(t, fn_t, label="Thumb Normal |Fn|", color="#7c3aed", lw=1.8, ls="--")
    axes[1].plot(t, fy_up, label="Total Upward Friction Fy", color="#d97706", lw=2.0)
    axes[1].axhline(mg, color="#dc2626", ls=":", lw=1.4, label=f"Bunny Weight mg={mg:.1f} N")
    axes[1].set_title("5-Finger Two-Way Contact Forces")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Force (N)")
    axes[1].legend(fontsize=8)

    axes[2].plot(t, min_det, label="Min Tet det(F)", color="#059669", lw=2.0)
    axes[2].axhline(0.0, color="#dc2626", ls=":", lw=1.2)
    axes[2].set_title("20s Long-Horizon Elastic Stability")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Min det(F)")
    axes[2].set_ylim(-0.3, 1.08)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "diagnostics.png")
    plt.close(fig)


def plot_squeeze_diagnostics(out_dir: Path):
    s = json.loads((out_dir / "summary.json").read_text())
    h = s["history"]
    t = np.array([r["time"] for r in h])
    bh = np.array([r["bunny_height_m"] for r in h])
    bw = np.array([r["bunny_width_x_m"] for r in h])
    comp = np.array([r["compression_pct"] for r in h])
    fp = np.array([r["plate_normal_N"] for r in h])
    min_det = np.array([r["min_det_F"] for r in h])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2), dpi=160)
    for ax in axes:
        ax.grid(True, alpha=0.3)

    axes[0].plot(t, bh, label="Bunny Height Y (m)", color="#e07a5f", lw=2.2)
    axes[0].plot(t, bw, label="Lateral Bulge Width X (m)", color="#2563eb", lw=2.0, ls="--")
    axes[0].set_title("Compression & Lateral Bulging")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Extent (m)")
    axes[0].legend(fontsize=8)

    axes[1].plot(t, fp, label="Press Reaction Force (N)", color="#d97706", lw=2.2)
    axes[1].set_title("Two-Way Press Force")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Force (N)")
    ax1b = axes[1].twinx()
    ax1b.plot(t, comp, label="Compression (%)", color="#7c3aed", lw=1.6, ls="--")
    ax1b.set_ylabel("Vertical Compression (%)", color="#7c3aed")
    axes[1].legend(fontsize=8, loc="upper left")

    axes[2].plot(t, min_det, label="Min Tet det(F)", color="#059669", lw=2.0)
    axes[2].axhline(0.0, color="#dc2626", ls=":", lw=1.2)
    axes[2].set_title("Volumetric Elasticity Recovery")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Min det(F)")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "diagnostics.png")
    plt.close(fig)


if __name__ == "__main__":
    dex_dir = ROOT / "outputs" / "dexterous_hand_20s"
    dex_summary = json.loads((dex_dir / "summary.json").read_text())
    render_rollout(
        dex_dir,
        "dexterous_hand_20s.mp4",
        "NeDO 5-Finger Dexterous Hand (20s)",
        lambda t: dex_phase_label(t, dex_summary["phases"]),
        key_times=[0.8, 3.0, 6.0, 14.0, 18.5],
        cam_offset=(0.82, 0.28, 0.56),
        cam_center=(0.0, 0.22, 0.016),
    )
    plot_dex_diagnostics(dex_dir)

    sq_dir = ROOT / "outputs" / "bunny_squeeze"
    render_rollout(
        sq_dir,
        "bunny_squeeze.mp4",
        "NeDO Elastic Bunny Squeeze Demo",
        squeeze_phase_label,
        key_times=[0.2, 2.4, 4.1, 5.9, 7.6],
        cam_offset=(0.68, 0.24, 0.52),
        cam_center=(0.0, 0.13, 0.0),
    )
    plot_squeeze_diagnostics(sq_dir)
