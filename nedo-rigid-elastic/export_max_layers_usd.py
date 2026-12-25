#!/usr/bin/env python3
"""Export rainbow-layered multi-sheet cloth grasping rollouts to USD for Isaac Sim RTX+DLSS rendering."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from xhand_kinematics import XHandModel
from run_dexterous_cloth_fold import solve_2link_ik

OUT_DIR = SCRIPT_DIR / "outputs" / "max_layers_bench"


def _make_pbr_mat(stage: Usd.Stage, path: str, color: tuple[float, float, float], roughness: float, metallic: float = 0.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _bind_mat(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _define_capsule_link(stage: Usd.Stage, path: str, p0_frames: np.ndarray, p1_frames: np.ndarray, radius: float, mat):
    """Animated rigid cylinder link connecting p0 -> p1 across frames."""
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateAxisAttr("Y")
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(1.0)
    xf = UsdGeom.Xformable(cyl.GetPrim())
    xf.ClearXformOpOrder()
    op = xf.AddTransformOp()
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for fi in range(len(p0_frames)):
        a = p0_frames[fi].astype(np.float64)
        b = p1_frames[fi].astype(np.float64)
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            L = 1e-6
            u = up_ref
        else:
            u = d / L
        mid = 0.5 * (a + b)
        c = float(np.dot(up_ref, u))
        if c > 0.9999:
            R = np.eye(3)
        elif c < -0.9999:
            R = np.diag([1.0, -1.0, -1.0])
        else:
            ax = np.cross(up_ref, u)
            s = np.linalg.norm(ax)
            ax /= s
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + K * s + (K @ K) * (1.0 - c)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R @ np.diag([1.0, L, 1.0])
        M[:3, 3] = mid
        op.Set(Gf.Matrix4d(*M.T.reshape(-1).tolist()), time=fi)
    _bind_mat(cyl.GetPrim(), mat)


def export_one(n_layers: int):
    npz_path = OUT_DIR / f"stack_{n_layers:02d}L_rollout.npz"
    usda_path = OUT_DIR / f"stack_{n_layers:02d}L.usda"
    d = np.load(npz_path)
    cloth = d["cloth"]        # (T, V, 3)
    faces = d["faces"]        # (F, 3)
    L_pos = d["L_pos"]        # (T, 3)
    L_pinch = d["L_pinch"]    # (T,)
    L_yaw = d["L_yaw"]        # (T,)
    n_fr = len(cloth)
    nv_per = cloth.shape[1] // n_layers
    nf_per = len(faces) // n_layers

    l_xhand = XHandModel("left", col_target_faces=110, watertight_hull=True, col_margin=0.0022)
    l_vis_frames = []
    wrist_pts = []
    for fi in range(n_fr):
        q = l_xhand.pinch_joints(float(L_pinch[fi]), tight=False, wide=True, five_finger=True, capstan_curl=True)
        T = l_xhand.wrist_tf_for_pinch(L_pos[fi], yaw=float(L_yaw[fi]))
        l_vis_frames.append(l_xhand.packed_vertices(T, q, collision=False))
        wrist_pts.append(T[:3, 3].copy())
    l_vis_frames = np.stack(l_vis_frames, axis=0)
    wrist_pts = np.stack(wrist_pts, axis=0)

    # 2-link arm behind left wrist for realistic robot grounding
    shoulder = np.array([-0.52, 0.56, 0.42], dtype=np.float64)
    pole = np.array([-0.75, 0.65, 0.55], dtype=np.float64)
    elbow_pts = np.stack([solve_2link_ik(shoulder, wrist_pts[fi], 0.44, 0.42, pole) for fi in range(n_fr)], axis=0)
    shoulder_pts = np.tile(shoulder, (n_fr, 1))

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
    UsdGeom.Xform.Define(stage, "/World/ClothStack")

    mat_table = _make_pbr_mat(stage, "/World/Looks/TableMat", (0.80, 0.82, 0.84), roughness=0.70, metallic=0.0)
    mat_xhand = _make_pbr_mat(stage, "/World/Looks/XHandMat", (0.11, 0.12, 0.14), roughness=0.36, metallic=0.28)
    mat_arm   = _make_pbr_mat(stage, "/World/Looks/ArmMat", (0.86, 0.88, 0.90), roughness=0.30, metallic=0.45)

    # Workbench tabletop
    tb = UsdGeom.Mesh.Define(stage, "/World/Table")
    tb.CreatePointsAttr([(-1.4, 0.0, -1.0), (1.4, 0.0, -1.0), (1.4, 0.0, 1.0), (-1.4, 0.0, 1.0),
                         (-1.4, -0.04, -1.0), (1.4, -0.04, -1.0), (1.4, -0.04, 1.0), (-1.4, -0.04, 1.0)])
    tb.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    tb.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 1, 2, 6, 5, 3, 0, 4, 7])
    _bind_mat(tb.GetPrim(), mat_table)

    # Subtle reference mat markings on table (start zone x=-0.18..+0.18)
    mat_zone = _make_pbr_mat(stage, "/World/Looks/ZoneMat", (0.68, 0.72, 0.78), roughness=0.78, metallic=0.0)
    zm = UsdGeom.Mesh.Define(stage, "/World/StartZonePad")
    zm.CreatePointsAttr([(-0.185, 0.0004, 0.035), (0.185, 0.0004, 0.035), (0.185, 0.0004, 0.265), (-0.185, 0.0004, 0.265)])
    zm.CreateFaceVertexCountsAttr([4])
    zm.CreateFaceVertexIndicesAttr([0, 3, 2, 1])
    _bind_mat(zm.GetPrim(), mat_zone)

    # Export each cloth sheet as its own mesh with distinct smooth rainbow color (bot -> top)
    cmap = plt.get_cmap("turbo")
    base_f = (faces[:nf_per]).reshape(-1).tolist()
    f_counts = [3] * nf_per
    for k in range(n_layers):
        t_col = 0.08 + 0.84 * (k / max(n_layers - 1, 1))
        r, g, b, _ = cmap(t_col)
        # Slightly desaturate & brighten for natural studio cotton appearance
        rgb = (float(0.12 + 0.78 * r), float(0.12 + 0.78 * g), float(0.12 + 0.78 * b))
        mat_k = _make_pbr_mat(stage, f"/World/Looks/LayerMat_{k:02d}", rgb, roughness=0.90, metallic=0.0)
        mesh = UsdGeom.Mesh.Define(stage, f"/World/ClothStack/Layer_{k:02d}")
        mesh.CreateFaceVertexCountsAttr(f_counts)
        mesh.CreateFaceVertexIndicesAttr(base_f)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr().Set(True)
        pts_attr = mesh.CreatePointsAttr()
        v0, v1 = k * nv_per, (k + 1) * nv_per
        for fi in range(n_fr):
            pts_attr.Set(cloth[fi, v0:v1].tolist(), time=fi)
        _bind_mat(mesh.GetPrim(), mat_k)

    # Left XHand visual mesh
    hm = UsdGeom.Mesh.Define(stage, "/World/LeftXHand")
    hm.CreateFaceVertexCountsAttr([3] * len(l_xhand.vis_packed_faces))
    hm.CreateFaceVertexIndicesAttr(l_xhand.vis_packed_faces.reshape(-1).tolist())
    hm.CreateSubdivisionSchemeAttr("none")
    hm.CreateDoubleSidedAttr().Set(True)
    h_pts = hm.CreatePointsAttr()
    for fi in range(n_fr):
        h_pts.Set(l_vis_frames[fi].tolist(), time=fi)
    _bind_mat(hm.GetPrim(), mat_xhand)

    # Arm links
    _define_capsule_link(stage, "/World/UpperArm", shoulder_pts, elbow_pts, 0.022, mat_arm)
    _define_capsule_link(stage, "/World/ForeArm", elbow_pts, wrist_pts, 0.018, mat_arm)

    stage.GetRootLayer().Save()
    print(f"Exported {usda_path} ({n_fr} frames, {n_layers} colored cloth layers)", flush=True)


if __name__ == "__main__":
    for n in (12, 14, 18):
        export_one(n)
