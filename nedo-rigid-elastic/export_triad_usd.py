#!/usr/bin/env python3
"""Export dual side-by-side OpenUSD stages for Stage 26 (9 Sharp Cones) & Stage 27 (5 Razor Blades)
for cinematic NVIDIA Isaac Sim RTX + DLSS rendering.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from render_triad_collision_videos import simulate_blades_rollout, simulate_cones_rollout
from bench_cloth_cone_tips import make_watertight_cone_mesh
from bench_cloth_sharp_edges import make_watertight_obstacle_mesh

SEP_X = 12.0  # Left scene at X=-6.0m, Right scene at X=+6.0m (zero cross-frame background bleed)


def _define_static_mesh(stage: Usd.Stage, path: str, verts: np.ndarray, faces: np.ndarray, offset_x: float = 0.0, smooth: bool = True):
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = verts.astype(np.float64).copy()
    pts[:, 0] += offset_x
    mesh.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.astype(np.int32).ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    if not smooth:
        # Flat facet shading for crisp razor blade & square bar edges
        pass
    return mesh


def _define_anim_cloth(stage: Usd.Stage, path: str, frames_verts: list[np.ndarray], faces: np.ndarray, offset_x: float):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.astype(np.int32).ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    pts_attr = mesh.CreatePointsAttr()
    for fi, v in enumerate(frames_verts):
        arr = v.astype(np.float32).copy()
        arr[:, 0] += offset_x
        pts_attr.Set(arr, time=fi)
    return mesh


def _define_table(stage: Usd.Stage, path: str, offset_x: float):
    tb = UsdGeom.Mesh.Define(stage, path)
    x0, x1 = -2.40 + offset_x, 2.40 + offset_x
    tb.CreatePointsAttr([
        (x0, 0.0, -2.40), (x1, 0.0, -2.40), (x1, 0.0, 2.40), (x0, 0.0, 2.40),
        (x0, -0.04, -2.40), (x1, -0.04, -2.40), (x1, -0.04, 2.40), (x0, -0.04, 2.40),
    ])
    tb.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    tb.CreateFaceVertexIndicesAttr([
        0, 3, 2, 1,
        4, 5, 6, 7,
        0, 1, 5, 4,
        2, 3, 7, 6,
        1, 2, 6, 5,
        3, 0, 4, 7,
    ])
    tb.CreateSubdivisionSchemeAttr("none")
    return tb


def export_stage(
    usda_path: Path,
    meta_path: Path,
    obs_meshes: list[tuple[bool, np.ndarray, np.ndarray]],
    c_faces: np.ndarray,
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    left_stats: list[tuple],
    right_stats: list[tuple],
    fps_l: float,
    fps_r: float,
    mode: str,
):
    n_fr = len(left_frames)
    if usda_path.exists():
        usda_path.unlink()
    stage = Usd.Stage.CreateNew(str(usda_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_fr - 1)
    stage.SetTimeCodesPerSecond(30.0)
    stage.SetFramesPerSecond(30.0)

    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Looks")

    for side, off_x, c_frames in (("Left", -0.5 * SEP_X, left_frames), ("Right", +0.5 * SEP_X, right_frames)):
        UsdGeom.Xform.Define(stage, f"/World/{side}")
        _define_table(stage, f"/World/{side}/Table", off_x)
        for idx, (is_hi, ov, of) in enumerate(obs_meshes):
            tag = "Hero" if is_hi else f"Obs_{idx:02d}"
            _define_static_mesh(stage, f"/World/{side}/{tag}", ov, of, offset_x=off_x, smooth=(mode == "cones"))
        _define_anim_cloth(stage, f"/World/{side}/Cloth", c_frames, c_faces, offset_x=off_x)

    stage.GetRootLayer().Save()
    meta = {
        "mode": mode,
        "sep_x": SEP_X,
        "n_frames": n_fr,
        "fps": 30,
        "fps_l": round(float(fps_l), 1),
        "fps_r": round(float(fps_r), 1),
        "left_stats": [list(map(float, x)) for x in left_stats],
        "right_stats": [list(map(float, x)) for x in right_stats],
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Exported USD ({n_fr} frames): {usda_path}", flush=True)


def main():
    t0 = time.perf_counter()
    print("=== [1/2] Exporting 9 Sharp Cones Compare USD ===", flush=True)
    cones, cf_c, l_pos_c, l_st_c, fps_lc = simulate_cones_rollout(reverse_vt=False, reverse_ee=False, duration_s=2.4, fps=30)
    _, _, r_pos_c, r_st_c, fps_rc = simulate_cones_rollout(reverse_vt=True, reverse_ee=True, duration_s=2.4, fps=30)
    obs_c = []
    for i, c in enumerate(cones):
        cv, cf = make_watertight_cone_mesh(c)
        obs_c.append((i == 4, cv, cf))
    export_stage(
        SCRIPT_DIR / "outputs/cone_tips_overshoot/cone_tips_compare.usda",
        SCRIPT_DIR / "outputs/cone_tips_overshoot/cone_tips_compare_meta.json",
        obs_c, cf_c, l_pos_c, r_pos_c, l_st_c, r_st_c, fps_lc, fps_rc, mode="cones",
    )

    print("=== [2/2] Exporting 5 Razor Blades Compare USD ===", flush=True)
    specs, cf_b, l_pos_b, l_st_b, fps_lb = simulate_blades_rollout(reverse_vt=True, reverse_ee=False, duration_s=2.2, fps=30)
    _, _, r_pos_b, r_st_b, fps_rb = simulate_blades_rollout(reverse_vt=True, reverse_ee=True, duration_s=2.2, fps=30)
    obs_b = []
    for i, s in enumerate(specs):
        ov, of = make_watertight_obstacle_mesh(s)
        obs_b.append((i == 0, ov, of))
    export_stage(
        SCRIPT_DIR / "outputs/sharp_edges_bece/sharp_edges_compare.usda",
        SCRIPT_DIR / "outputs/sharp_edges_bece/sharp_edges_compare_meta.json",
        obs_b, cf_b, l_pos_b, r_pos_b, l_st_b, r_st_b, fps_lb, fps_rb, mode="blades",
    )
    print(f"USD export finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
