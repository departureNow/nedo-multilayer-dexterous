"""Render the Unified NeDO Multi-Physics (Rigid + Soft + Cloth in ONE GNN) video & keyframes."""
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image
import pyvista as pv

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "unified_multiphysics"


def phase_label(t: float) -> str:
    if t < 1.4:
        return "Cloth Drape + Free Rigid Cube Drop"
    if t < 2.6:
        return "Rigid Jaws Clamp Cloth + Elastic Bunny"
    if t < 4.0:
        return "Unified Lift (Rigid + Cloth + Soft)"
    if t < 5.0:
        return "Mid-Air Hold"
    return "Release & Bounce"


def main():
    data = np.load(OUT_DIR / "rollout.npz")
    summary = json.loads((OUT_DIR / "summary.json").read_text())

    positions = data["positions"]
    faces = data["faces"]
    face_comp = data["face_component_id"]
    g_v = data["ground_vertices"]
    g_f = data["ground_faces"]
    times = data["times"]
    dt = float(data["dt"])
    fps = 1.0 / dt
    colors = summary["component_colors"]
    ms = summary["mesh_scale"]

    width, height = 1280, 720
    plotter = pv.Plotter(window_size=(width, height), off_screen=True)
    plotter.set_background("#f8fafc", top="#e2e8f0")
    plotter.enable_anti_aliasing("ssaa")

    # Static ground
    g_cells = np.column_stack([np.full(len(g_f), 3), g_f]).ravel()
    g_mesh = pv.PolyData(g_v, g_cells)
    g_mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
    plotter.add_mesh(g_mesh, color="#d8dde4", smooth_shading=False, ambient=0.45, specular=0.05)

    items = []
    for comp_id in np.unique(face_comp):
        c_faces = faces[face_comp == comp_id]
        ids, local = np.unique(c_faces, return_inverse=True)
        cells = np.column_stack([np.full(len(c_faces), 3), local.reshape(-1, 3)]).ravel()
        mesh = pv.PolyData(positions[0, ids], cells)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        smooth = int(comp_id) in (0, 1)  # smooth shading on Bunny & Cloth; crisp facets on Rigid bodies
        actor = plotter.add_mesh(
            mesh,
            color=colors[int(comp_id)],
            smooth_shading=smooth,
            ambient=0.32,
            diffuse=0.72,
            specular=0.25 if not smooth else 0.18,
        )
        actor.prop.interpolation = "phong"
        items.append((mesh, ids))

    center = np.array([0.02, 0.20, 0.01])
    cam_pos = center + np.array([0.78, 0.30, 0.58])
    plotter.camera_position = [cam_pos, center, (0.0, 1.0, 0.0)]
    plotter.camera.view_angle = 36.0

    key_times = [0.45, 1.10, 2.50, 4.40, 5.75]
    key_indices = [int(np.argmin(np.abs(times - kt))) for kt in key_times]
    key_frames = {}

    meta_line = (
        f"ONE NeDO GNN ({ms['total_gnn_verts']:,}V): Soft Bunny {ms['soft_verts']:,}V/{ms['soft_tets']:,}T + "
        f"Cloth {ms['cloth_verts']}V/{ms['cloth_faces']}F + "
        f"Rigid 3 bodies ({ms['rigid_verts']}V/{ms['rigid_faces']}F) | "
        f"Sim: {summary['sim_hz']:.1f} Hz ({summary['ms_per_step']:.1f} ms/step) | Video: {fps:.0f} fps"
    )

    video_path = OUT_DIR / "unified_multiphysics.mp4"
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
        for idx in range(len(positions)):
            for mesh, ids in items:
                mesh.points = positions[idx, ids]
                mesh.clear_point_data()
                mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)

            t = float(times[idx])
            plotter.add_text(
                f"Unified NeDO (Rigid + Soft + Cloth) | t = {t:4.2f} s | {phase_label(t)}\n{meta_line}",
                position="upper_left",
                font_size=10,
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
            raise RuntimeError("ffmpeg failed")

    tw, th = 512, 288
    thumbs = [Image.fromarray(key_frames[idx]).resize((tw, th), Image.Resampling.LANCZOS) for idx in key_indices]
    strip = Image.new("RGB", (tw * len(thumbs), th), (255, 255, 255))
    for i, im in enumerate(thumbs):
        strip.paste(im, (i * tw, 0))
    strip.save(OUT_DIR / "keyframes.png")
    print(f"Rendered {video_path} ({len(positions)} frames @ {fps:.1f} fps) & keyframes.png", flush=True)


if __name__ == "__main__":
    main()
