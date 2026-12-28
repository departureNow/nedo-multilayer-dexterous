"""100% Pure NeDO + Real XHand 12-DOF + DexGarmentLab GAM Keypoint-Guided Cloth Folding + USD Export.

Pipeline:
  1. Load single-component crew-neck long-sleeve TNLC_042 (true 3D rest) and gravity-drape flat via Pure NeDO.
  2. Run real DexGarmentLab PointNet++ GAM_Encapsulation("Tops_LongSleeve") on the settled garment mesh
     to extract exact 6 manipulation landmarks: [L_sleeve, R_chest, R_sleeve, L_chest, L_hem, R_hem].
  3. Plan 3-step high-lift bimanual folding strictly from GAM keypoints with tightened XHand 2-finger pinch
     and native unilateral separation law in nedo/energy/kernels.py (Fn=0 => Ft=0, zero sticking!).
  4. Export time-sampled USD scene (tnlc042_gam_fold.usda) + rollout_tnlc042_gam.npz for Isaac Sim RTX PathTracing + DLSS.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from paths import DEX_ROOT, GAM_ROOT, NEDO_ROOT, WORK_ROOT

for p in (str(NEDO_ROOT), str(WORK_ROOT), str(DEX_ROOT), str(GAM_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nedo.config import Material, PhysicsConfig, SolverConfig, resolve_device
from nedo.model import ModelBuilder
from nedo.warp_utils import from_torch, warp_stream
from contact_aware_nedo import DEFAULT_PRETRAINED, PureContactAwareNeDOSolver
from eval_contact_aware_xhand import load_garment_true_3d
from rigid_body import make_box_rigid_body
from run_dexterous_cloth_fold import smoothstep5, solve_2link_ik
from xhand_kinematics import XHandModel

GARMENT_USD = DEX_ROOT / "Assets/Garment/Tops/NoCollar_Lsleeve_FrontClose/TNLC_042/TNLC_042_obj.usd"
OUT_DIR = WORK_ROOT / "outputs" / "gam_pathtrace"
OUT_NPZ = OUT_DIR / "rollout_tnlc042_gam.npz"
OUT_USDA = OUT_DIR / "tnlc042_gam_fold.usda"


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _reset_step_accum_kernel(fn_4: wp.array[float], step_pen_vcount: wp.array[int]):
    fn_4[0] = 0.0
    fn_4[1] = 0.0
    fn_4[2] = 0.0
    fn_4[3] = 0.0
    step_pen_vcount[0] = 0


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _eval_hand_metrics_kernel(
    pos: wp.array[wp.vec3],
    bc_pts: wp.array2d[wp.vec3],
    bc_nrm: wp.array2d[wp.vec3],
    rt_end: int,
    rf_end: int,
    lt_end: int,
    body_radius: float,
    k_body: float,
    col_margin: float,
    ph: int,
    fn_4: wp.array[float],
    step_pen_vcount: wp.array[int],
    max_deep_pen_mm: wp.array[float],
    ph_max_y: wp.array[float],
):
    """Per-vertex deduplicated 4-channel normal force sensor: [R_Thumb, R_Fingers, L_Thumb, L_Fingers].

    Taking max_c within each opposing surface eliminates multi-link Top-K overcounting and allows
    computing the true opposing-jaw pinch force F_pinch = min(F_thumb, F_fingers).
    """
    i = wp.tid()
    p = pos[i]
    if ph >= 1 and ph <= 3:
        wp.atomic_max(ph_max_y, ph, p[1])

    n_comp = bc_pts.shape[1]
    f_rt = float(0.0)
    f_rf = float(0.0)
    f_lt = float(0.0)
    f_lf = float(0.0)
    pen_any = int(0)
    deep_mm = float(0.0)
    for c in range(1, n_comp):
        pt = bc_pts[i, c]
        n = bc_nrm[i, c]
        if pt[1] > 0.005 and wp.length_sq(n) > 0.25:
            gap = wp.dot(p - pt, n)
            if gap < body_radius:
                pen = body_radius - gap
                # Exact NeDO quadratic contact force matching nedo/energy/contact.py:13: k * (pen / r) * pen
                fn = k_body * (pen / wp.max(body_radius, 1.0e-6)) * pen
                if c < rt_end:
                    if fn > f_rt:
                        f_rt = fn
                elif c < rf_end:
                    if fn > f_rf:
                        f_rf = fn
                elif c < lt_end:
                    if fn > f_lt:
                        f_lt = fn
                else:
                    if fn > f_lf:
                        f_lf = fn
                gap_vis = gap + col_margin
                if gap_vis < -0.0005:
                    pen_any = 1
                    dmm = -gap_vis * 1000.0
                    if dmm > deep_mm:
                        deep_mm = dmm
    if f_rt > 0.0:
        wp.atomic_add(fn_4, 0, f_rt)
    if f_rf > 0.0:
        wp.atomic_add(fn_4, 1, f_rf)
    if f_lt > 0.0:
        wp.atomic_add(fn_4, 2, f_lt)
    if f_lf > 0.0:
        wp.atomic_add(fn_4, 3, f_lf)
    if pen_any != 0:
        wp.atomic_add(step_pen_vcount, 0, 1)
        wp.atomic_max(max_deep_pen_mm, 0, deep_mm)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _update_pinch_and_mu_kernel(
    step_idx: int,
    r_cmd_arr: wp.array[float],
    l_cmd_arr: wp.array[float],
    fn_limit: float,
    mu_pinch: float,
    rf_end: int,
    n_comp: int,
    fn_4: wp.array[float],
    pinch_act: wp.array[float],
    body_mu: wp.array[float],
    step_pen_vcount: wp.array[int],
    max_pen_vcount: wp.array[int],
    fn_hist: wp.array[float],
    fn_pinch_hist: wp.array2d[float],
    pinch_hist: wp.array2d[float],
):
    """P0 Bidirectional Closed-Loop Admittance Pinch Controller using exact NeDO quadratic
    opposing-jaw force F_pinch = min(F_thumb, F_fingers):
      - Automatically re-tightens in mid-air if thick multi-layer cloth thins under gravity;
      - Smoothly backs off if single-hand load exceeds safety cap;
      - Releases immediately when r_cmd / l_cmd opens (0.0N zero sticking).
    """
    pv = step_pen_vcount[0]
    if pv > max_pen_vcount[0]:
        max_pen_vcount[0] = pv

    fn_r_tot = fn_4[0] + fn_4[1]
    fn_l_tot = fn_4[2] + fn_4[3]
    fn_r_pinch = wp.min(fn_4[0], fn_4[1])
    fn_l_pinch = wp.min(fn_4[2], fn_4[3])
    fn_r_max = wp.max(fn_4[0], fn_4[1])
    fn_l_max = wp.max(fn_4[2], fn_4[3])

    if step_idx > 0:
        fn_hist[step_idx - 1] = fn_r_tot + fn_l_tot
        fn_pinch_hist[step_idx - 1, 0] = fn_r_pinch
        fn_pinch_hist[step_idx - 1, 1] = fn_l_pinch

    r_cmd = r_cmd_arr[step_idx]
    l_cmd = l_cmd_arr[step_idx]
    rp = pinch_act[0]
    lp = pinch_act[1]
    if fn_limit > 0.0:
        f_tgt = 0.90 * fn_limit               # Target per-hand true opposing pinch force (N)
        f_hold = wp.max(5.50 * f_tgt, 24.0)   # Halt closing only on true 1-sided jam (99N at fn=20N, never blocks 8-12L tabletop scoop!)
        f_safe = wp.max(7.00 * f_tgt, 40.0)   # Gentle relief cap (126N at fn=20N) without ever dropping thick stacks
        rt_tgt = wp.sqrt(wp.max(f_tgt, 0.25))
        inv_rt = 1.0 / rt_tgt

        # Right hand feedback-linearized bidirectional admittance + 1-sided anti-wedge guard
        if r_cmd <= 0.05 or r_cmd < rp - 0.02:
            rp = r_cmd
        elif fn_r_tot > f_safe:
            rp = wp.max(0.55, rp - 0.003)
        else:
            err_r = rt_tgt - wp.sqrt(wp.max(fn_r_pinch, 0.0))
            dp_r = wp.clamp(0.012 * err_r * inv_rt, -0.003, 0.012)
            if dp_r > 0.0 and fn_r_max > f_hold:
                dp_r = 0.0
            rp = wp.clamp(rp + dp_r, 0.0, r_cmd)

        # Left hand feedback-linearized bidirectional admittance + 1-sided anti-wedge guard
        if l_cmd <= 0.05 or l_cmd < lp - 0.02:
            lp = l_cmd
        elif fn_l_tot > f_safe:
            lp = wp.max(0.55, lp - 0.003)
        else:
            err_l = rt_tgt - wp.sqrt(wp.max(fn_l_pinch, 0.0))
            dp_l = wp.clamp(0.012 * err_l * inv_rt, -0.003, 0.012)
            if dp_l > 0.0 and fn_l_max > f_hold:
                dp_l = 0.0
            lp = wp.clamp(lp + dp_l, 0.0, l_cmd)
    else:
        rp = r_cmd
        lp = l_cmd

    pinch_act[0] = rp
    pinch_act[1] = lp
    pinch_hist[step_idx, 0] = rp
    pinch_hist[step_idx, 1] = lp

    mu_r = mu_pinch if rp > 0.30 else 0.15
    mu_l = mu_pinch if lp > 0.30 else 0.15
    for c in range(1, n_comp):
        if c < rf_end:
            body_mu[c] = mu_r
        else:
            body_mu[c] = mu_l


def _infer_garment_spec(usd_path: Path, fold_type: str, gam_category: str, rot_y: float | None):
    """Infer fold_type, GAM checkpoint category, and initial tabletop Y-rotation from asset path."""
    s = str(usd_path).lower()
    if fold_type == "auto":
        if "/trousers/" in s or "pants" in s or "/pl_" in s:
            fold_type = "trousers"
        elif "/dress/" in s or "dress" in s:
            fold_type = "dress"
        elif "nosleeve" in s or "/tcnc_" in s or "/tnnc_" in s or "vest" in s:
            fold_type = "nosleeve"
        else:
            fold_type = "tops"

    if gam_category == "auto":
        if fold_type == "trousers":
            gam_category = "Trousers"
        elif fold_type == "dress":
            gam_category = "Dress_LongSleeve"
        elif fold_type == "nosleeve":
            gam_category = "Tops_NoSleeve"
        elif "frontopen" in s or "/tclo_" in s or "/tnlo_" in s:
            gam_category = "Tops_FrontOpen"
        else:
            gam_category = "Tops_LongSleeve"

    if rot_y is None:
        rot_y = 90.0 if fold_type == "trousers" else 0.0
    return fold_type, gam_category, float(rot_y)


def _rotate_yup_y(verts: np.ndarray, deg: float) -> np.ndarray:
    """Rotate Y-up points counter-clockwise around +Y by deg degrees."""
    if abs(deg) < 1e-6:
        return verts
    rad = np.deg2rad(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    out = verts.copy()
    x, z = verts[:, 0], verts[:, 2]
    out[:, 0] = c * x + s * z
    out[:, 2] = -s * x + c * z
    return out


def _nearest_vertex(verts: np.ndarray, target_xz: tuple[float, float], mask: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    if mask is not None and mask.any():
        cand = np.where(mask)[0]
    else:
        cand = np.arange(len(verts))
    d2 = (verts[cand, 0] - target_xz[0]) ** 2 + (verts[cand, 2] - target_xz[1]) ** 2
    vid = int(cand[int(np.argmin(d2))])
    return vid, verts[vid].astype(np.float64).copy()


def extract_gam_keypoints(
    settled_verts_yup: np.ndarray,
    seed: int = 0,
    gam_category: str = "Tops_LongSleeve",
    fold_type: str = "tops",
    rot_y_deg: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Run real DexGarmentLab PointNet++ GAM model on settled garment vertices (Y-up -> Z-up -> Y-up)."""
    if seed >= 0:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    if "termcolor" not in sys.modules:
        tc = types.ModuleType("termcolor")
        tc.cprint = lambda *a, **k: None
        sys.modules["termcolor"] = tc

    gam_specs = {
        "Tops_LongSleeve": ([957, 501, 1902, 448, 1196, 422], ["L_sleeve", "R_chest", "R_sleeve", "L_chest", "L_hem", "R_hem"]),
        "Tops_FrontOpen":  ([674, 287, 304, 383, 414, 903],   ["L_sleeve", "R_chest", "R_sleeve", "L_chest", "L_hem", "R_hem"]),
        "Dress_LongSleeve":([939, 1102, 257, 1488, 850, 1428],["L_sleeve", "R_chest", "R_sleeve", "L_chest", "L_hem", "R_hem"]),
        "Tops_NoSleeve":   ([133, 1453, 1442, 1677],          ["L_shoulder", "R_shoulder", "L_hem", "R_hem"]),
        "Trousers":        ([983, 521, 1801, 471, 1170, 214], ["L_waist", "L_cuff", "R_waist", "R_cuff", "R_cuff_mid", "R_waist_mid"]),
    }
    index_list, names = gam_specs[gam_category]

    # Undo tabletop Y-rotation before feeding into GAM so point cloud matches canonical demo orientation
    v_canon = _rotate_yup_y(settled_verts_yup, -rot_y_deg)
    old_cwd = os.getcwd()
    try:
        os.chdir(str(GAM_ROOT))
        from Model_HALO.GAM.GAM_Encapsulation import GAM_Encapsulation
        pcd_zup = np.stack([v_canon[:, 0], v_canon[:, 2], v_canon[:, 1]], axis=-1)
        gam = GAM_Encapsulation(catogory=gam_category)
        _, idxs, _ = gam.get_manipulation_points(input_pcd=pcd_zup, index_list=index_list)
    finally:
        os.chdir(old_cwd)

    pts = {nm: settled_verts_yup[int(idx)].astype(np.float64).copy() for nm, idx in zip(names, idxs)}
    vids = {nm: int(idx) for nm, idx in zip(names, idxs)}

    # Lightweight semantic sanity guard for cross-category edge cases (never alters well-behaved TNLC_042)
    z_min, z_max = float(settled_verts_yup[:, 2].min()), float(settled_verts_yup[:, 2].max())
    x_min, x_max = float(settled_verts_yup[:, 0].min()), float(settled_verts_yup[:, 0].max())
    z_span = max(z_max - z_min, 1e-3)
    if fold_type in ("tops", "dress"):
        if pts["L_sleeve"][0] > -0.10 or (pts["L_sleeve"][0] - x_min) > 0.13:
            vids["L_sleeve"], pts["L_sleeve"] = _nearest_vertex(settled_verts_yup, (x_min + 0.025, pts["L_sleeve"][2]), settled_verts_yup[:, 0] < 0.0)
        if pts["R_sleeve"][0] < +0.10 or (x_max - pts["R_sleeve"][0]) > 0.13:
            vids["R_sleeve"], pts["R_sleeve"] = _nearest_vertex(settled_verts_yup, (x_max - 0.025, pts["R_sleeve"][2]), settled_verts_yup[:, 0] > 0.0)
        chest_z_ref = z_min + 0.75 * z_span
        if pts["L_chest"][0] > 0.0 or pts["L_chest"][0] < -0.23 or pts["L_chest"][2] < z_min + 0.58 * z_span:
            vids["L_chest"], pts["L_chest"] = _nearest_vertex(settled_verts_yup, (-0.13, chest_z_ref), (settled_verts_yup[:, 0] < -0.04) & (settled_verts_yup[:, 0] > -0.22) & (settled_verts_yup[:, 2] > z_min + 0.58 * z_span))
        if pts["R_chest"][0] < 0.0 or pts["R_chest"][0] > +0.23 or pts["R_chest"][2] < z_min + 0.58 * z_span:
            vids["R_chest"], pts["R_chest"] = _nearest_vertex(settled_verts_yup, (+0.13, chest_z_ref), (settled_verts_yup[:, 0] > +0.04) & (settled_verts_yup[:, 0] < +0.22) & (settled_verts_yup[:, 2] > z_min + 0.58 * z_span))
        hem_band = settled_verts_yup[:, 2] < (z_min + 0.18 * z_span)
        if hem_band.any():
            hb_x = settled_verts_yup[hem_band, 0]
            hx_l = float(np.percentile(hb_x[hb_x < 0.0], 15)) if (hb_x < 0.0).any() else -0.14
            hx_r = float(np.percentile(hb_x[hb_x > 0.0], 85)) if (hb_x > 0.0).any() else +0.14
            if fold_type == "dress" or pts["L_hem"][0] > -0.04 or pts["L_hem"][2] > z_min + 0.22 * z_span:
                vids["L_hem"], pts["L_hem"] = _nearest_vertex(settled_verts_yup, (hx_l, z_min + 0.03), hem_band & (settled_verts_yup[:, 0] < 0.0))
            if fold_type == "dress" or pts["R_hem"][0] < +0.04 or pts["R_hem"][2] > z_min + 0.22 * z_span:
                vids["R_hem"], pts["R_hem"] = _nearest_vertex(settled_verts_yup, (hx_r, z_min + 0.03), hem_band & (settled_verts_yup[:, 0] > 0.0))
    elif fold_type == "nosleeve":
        hem_band = settled_verts_yup[:, 2] < (z_min + 0.18 * z_span)
        top_band = settled_verts_yup[:, 2] > (z_max - 0.20 * z_span)
        if pts["L_hem"][0] > -0.03 or pts["L_hem"][2] > z_min + 0.25 * z_span:
            vids["L_hem"], pts["L_hem"] = _nearest_vertex(settled_verts_yup, (x_min + 0.04, z_min + 0.03), hem_band & (settled_verts_yup[:, 0] < 0.0))
        if pts["R_hem"][0] < +0.03 or pts["R_hem"][2] > z_min + 0.25 * z_span:
            vids["R_hem"], pts["R_hem"] = _nearest_vertex(settled_verts_yup, (x_max - 0.04, z_min + 0.03), hem_band & (settled_verts_yup[:, 0] > 0.0))
        if pts["L_shoulder"][0] > -0.02 or pts["L_shoulder"][2] < z_max - 0.30 * z_span:
            vids["L_shoulder"], pts["L_shoulder"] = _nearest_vertex(settled_verts_yup, (x_min + 0.06, z_max - 0.04), top_band & (settled_verts_yup[:, 0] < 0.0))
        if pts["R_shoulder"][0] < +0.02 or pts["R_shoulder"][2] < z_max - 0.30 * z_span:
            vids["R_shoulder"], pts["R_shoulder"] = _nearest_vertex(settled_verts_yup, (x_max - 0.06, z_max - 0.04), top_band & (settled_verts_yup[:, 0] > 0.0))
    elif fold_type == "trousers":
        # Guard against PointNet++ drifting a cuff keypoint >4.5cm inward along the trouser leg
        x_span = max(x_max - x_min, 1e-3)
        if x_span > z_span:
            cuff_x_avg = 0.5 * (pts["L_cuff"][0] + pts["R_cuff"][0])
            waist_x_avg = 0.5 * (pts["L_waist"][0] + pts["R_waist"][0])
            cuff_on_neg_x = cuff_x_avg < waist_x_avg
            for nm in ("L_cuff", "R_cuff"):
                half_mask = (settled_verts_yup[:, 2] >= 0.0) if pts[nm][2] >= 0.0 else (settled_verts_yup[:, 2] < 0.0)
                if cuff_on_neg_x and (pts[nm][0] - x_min) > 0.045:
                    band = half_mask & (settled_verts_yup[:, 0] < x_min + 0.040)
                    vids[nm], pts[nm] = _nearest_vertex(settled_verts_yup, (x_min + 0.020, pts[nm][2]), band if band.any() else half_mask)
                elif (not cuff_on_neg_x) and (x_max - pts[nm][0]) > 0.045:
                    band = half_mask & (settled_verts_yup[:, 0] > x_max - 0.040)
                    vids[nm], pts[nm] = _nearest_vertex(settled_verts_yup, (x_max - 0.020, pts[nm][2]), band if band.any() else half_mask)

    return pts, vids


def _eval_fold_segment(
    tau: float,
    ready,
    app,
    touch,
    peel,
    up,
    over,
    lift_release: bool = False,
    touch_close=None,
    carry_dur: float = 1.00,
):
    tc = touch if touch_close is None else touch_close
    t_carry_end = 1.45 + carry_dur
    t_rel_end = t_carry_end + 0.30
    if tau < 0.40:
        u = smoothstep5(tau / 0.40)
        return (1 - u) * ready + u * app, 0.0
    elif tau < 0.70:
        u = smoothstep5((tau - 0.40) / 0.30)
        return (1 - u) * app + u * touch, 0.0
    elif tau < 1.05:
        u = smoothstep5((tau - 0.70) / 0.35)
        return (1 - u) * touch + u * tc, u
    elif tau < 1.45:
        u = smoothstep5((tau - 1.05) / 0.40)
        return (1 - u) * tc + u * peel, 1.0
    elif tau < t_carry_end:
        u = smoothstep5((tau - 1.45) / carry_dur)
        p = ((1 - u) ** 2) * peel + (2 * u * (1 - u)) * up + (u ** 2) * over
        return p, 1.0
    elif tau < t_rel_end:
        u = smoothstep5((tau - t_carry_end) / 0.30)
        if lift_release:
            # For thick 4-layer stacks: open fingers cleanly in place while lifting vertically (+4cm), zero lateral snag!
            return over + np.array([0.0, 0.040 * u, 0.0]), 1.0 - u
        # Open fingers cleanly AT over height + gentle outward horizontal slide (4.5cm)
        out_dir = ready - over
        out_dir[1] = 0.0
        n_od = float(np.linalg.norm(out_dir))
        slide = (0.045 * u) * (out_dir / n_od) if n_od > 1e-4 else np.zeros(3)
        return over + slide + np.array([0.0, 0.018 * u, 0.0]), 1.0 - u
    else:
        # Lift straight up +14cm from released position, then glide smoothly to ready (zero corner snag!)
        u = smoothstep5(min(1.0, (tau - t_rel_end) / 0.75))
        if lift_release:
            p_start = over + np.array([0.0, 0.040, 0.0])
        else:
            out_dir = ready - over
            out_dir[1] = 0.0
            n_od = float(np.linalg.norm(out_dir))
            slide = 0.045 * (out_dir / n_od) if n_od > 1e-4 else np.zeros(3)
            p_start = over + slide + np.array([0.0, 0.018, 0.0])
        p_hi = p_start + np.array([0.0, 0.14, 0.0])
        p = ((1 - u) ** 2) * p_start + (2 * u * (1 - u)) * p_hi + (u ** 2) * ready
        return p, 0.0


def plan_gam_trajectories(
    gam_pts: dict[str, np.ndarray],
    dt: float,
    fold_type: str = "tops",
    settled_np: np.ndarray | None = None,
):
    """Plan smooth C2 bimanual folding trajectories directly from DexGarmentLab GAM landmarks for any garment category."""
    R_ready = np.array([+0.42, 0.28, +0.34], dtype=np.float64)
    L_ready = np.array([-0.42, 0.28, +0.34], dtype=np.float64)

    if fold_type in ("tops", "dress"):
        total_time = 11.8
        n_steps = int(round(total_time / dt))
        p_ls = gam_pts["L_sleeve"]
        p_rs = gam_pts["R_sleeve"]
        p_lc = gam_pts["L_chest"]
        p_rc = gam_pts["R_chest"]
        p_lh = gam_pts["L_hem"]
        p_rh = gam_pts["R_hem"]

        r_reach = abs(float(p_rs[0])) - abs(float(p_rh[0]))
        l_reach = abs(float(p_ls[0])) - abs(float(p_lh[0]))
        r_inset_x = min(0.055, max(0.030, 0.30 * max(r_reach, 0.08)))
        l_inset_x = min(0.055, max(0.030, 0.30 * max(l_reach, 0.08)))
        z_mid = 0.5 * (float(p_lc[2]) + float(p_lh[2]))
        rs_x = float(p_rs[0]) - r_inset_x
        rs_z = float(p_rs[2]) + (0.025 if float(p_rs[2]) <= z_mid + 0.05 else -0.025)
        ls_x = float(p_ls[0]) + l_inset_x
        ls_z = float(p_ls[2]) + (0.025 if float(p_ls[2]) <= z_mid + 0.05 else -0.025)

        r_over_z = 0.02 if (fold_type == "tops" and rs_z < 0.0) else float(np.clip(0.5 * (rs_z + z_mid), -0.05, 0.14))
        l_over_z = 0.02 if (fold_type == "tops" and ls_z < 0.0) else float(np.clip(0.5 * (ls_z + z_mid), -0.05, 0.14))
        r_over_x = float(p_lc[0]) * (0.35 if r_reach > 0.14 else 0.10)
        l_over_x = float(p_rc[0]) * (0.35 if l_reach > 0.14 else 0.10)

        R_app1   = np.array([rs_x, 0.160, rs_z])
        R_touch1 = np.array([rs_x, 0.013, rs_z])
        R_peel1  = np.array([rs_x, 0.115, rs_z])
        R_up1    = np.array([0.40 * rs_x, 0.190, 0.5 * (rs_z + r_over_z)])
        R_over1  = np.array([r_over_x, 0.120, r_over_z])

        L_app2   = np.array([ls_x, 0.160, ls_z])
        L_touch2 = np.array([ls_x, 0.013, ls_z])
        L_peel2  = np.array([ls_x, 0.115, ls_z])
        L_up2    = np.array([0.40 * ls_x, 0.190, 0.5 * (ls_z + l_over_z)])
        L_over2  = np.array([l_over_x, 0.120, l_over_z])

        hem_inset_x = 0.04 if abs(float(p_rh[0]) - float(p_lh[0])) > 0.22 else 0.025
        rh_x, rh_z = float(p_rh[0]) - hem_inset_x, float(p_rh[2]) + 0.045
        lh_x, lh_z = float(p_lh[0]) + hem_inset_x, float(p_lh[2]) + 0.045
        if fold_type == "dress":
            chest_z = 0.5 * (float(p_lc[2]) + float(p_rc[2])) * 0.92
            fold_dist = max(chest_z - 0.5 * (rh_z + lh_z), 0.25)
            up3_y = min(0.245, max(0.195, 0.12 + 0.22 * fold_dist))
        else:
            chest_z = 0.5 * (float(p_lc[2]) + float(p_rc[2])) * 0.85
            up3_y = 0.195

        R_app3   = np.array([rh_x, 0.160, rh_z])
        R_touch3 = np.array([rh_x, 0.013, rh_z])
        R_peel3  = np.array([rh_x, 0.115, rh_z])
        R_up3    = np.array([rh_x, up3_y, 0.5 * (rh_z + chest_z)])
        R_over3  = np.array([rh_x, 0.125, chest_z])

        L_app3   = np.array([lh_x, 0.160, lh_z])
        L_touch3 = np.array([lh_x, 0.013, lh_z])
        L_peel3  = np.array([lh_x, 0.115, lh_z])
        L_up3    = np.array([lh_x, up3_y, 0.5 * (lh_z + chest_z)])
        L_over3  = np.array([lh_x, 0.125, chest_z])

        R_pos = np.zeros((n_steps, 3), dtype=np.float64)
        L_pos = np.zeros((n_steps, 3), dtype=np.float64)
        R_pinch = np.zeros(n_steps, dtype=np.float64)
        L_pinch = np.zeros(n_steps, dtype=np.float64)
        R_yaw = np.zeros(n_steps, dtype=np.float64)
        L_yaw = np.zeros(n_steps, dtype=np.float64)
        phase = np.zeros(n_steps, dtype=np.int32)

        for s in range(n_steps):
            t = s * dt
            rp, rc, ry = R_ready.copy(), 0.0, 0.0
            lp, lc, ly = L_ready.copy(), 0.0, 0.0
            ph = 0
            if t < 0.4:
                ph = 0
            elif t < 3.9:
                rp, rc = _eval_fold_segment(t - 0.4, R_ready, R_app1, R_touch1, R_peel1, R_up1, R_over1)
                ry = 0.22
                ph = 1
            elif t < 7.4:
                lp, lc = _eval_fold_segment(t - 3.9, L_ready, L_app2, L_touch2, L_peel2, L_up2, L_over2)
                ly = -0.22
                ph = 2
            elif t < 10.9:
                rp, rc = _eval_fold_segment(t - 7.4, R_ready, R_app3, R_touch3, R_peel3, R_up3, R_over3)
                lp, lc = _eval_fold_segment(t - 7.4, L_ready, L_app3, L_touch3, L_peel3, L_up3, L_over3)
                ph = 3
            else:
                ph = 4
            rp[1] = max(rp[1], 0.014 + 0.026 * (1.0 - rc))
            lp[1] = max(lp[1], 0.014 + 0.026 * (1.0 - lc))
            R_pos[s], L_pos[s] = rp, lp
            R_pinch[s], L_pinch[s] = rc, lc
            R_yaw[s], L_yaw[s] = ry, ly
            phase[s] = ph
        return R_pos, L_pos, R_pinch, L_pinch, R_yaw, L_yaw, phase, total_time, [1, 2, 3]

    elif fold_type == "nosleeve":
        total_time = 8.3
        n_steps = int(round(total_time / dt))
        p_ls, p_rs = gam_pts["L_shoulder"], gam_pts["R_shoulder"]
        p_lh, p_rh = gam_pts["L_hem"], gam_pts["R_hem"]

        lh_x, lh_z = float(p_lh[0]) + 0.030, float(p_lh[2]) + 0.040
        rh_x, rh_z = float(p_rh[0]) - 0.030, float(p_rh[2]) + 0.040
        top_z = 0.5 * (float(p_ls[2]) + float(p_rs[2])) * 0.90

        R_app1   = np.array([rh_x, 0.160, rh_z])
        R_touch1 = np.array([rh_x, 0.013, rh_z])
        R_peel1  = np.array([rh_x, 0.115, rh_z])
        R_up1    = np.array([rh_x, 0.195, 0.5 * (rh_z + top_z)])
        R_over1  = np.array([rh_x, 0.125, top_z])

        L_app1   = np.array([lh_x, 0.160, lh_z])
        L_touch1 = np.array([lh_x, 0.013, lh_z])
        L_peel1  = np.array([lh_x, 0.115, lh_z])
        L_up1    = np.array([lh_x, 0.195, 0.5 * (lh_z + top_z)])
        L_over1  = np.array([lh_x, 0.125, top_z])

        # Phase 2: Right hand grips the solid folded waist-crease edge (z ≈ +0.068, safely inside the folded
        # lower edge [0.048..0.268] and strictly below the open armhole loop!) and folds cleanly over left half.
        right_body_x = min(float(settled_np[:, 0].max()) if settled_np is not None else float(p_rs[0]), max(float(p_rs[0]), float(p_rh[0])))
        left_body_x = max(float(settled_np[:, 0].min()) if settled_np is not None else float(p_ls[0]), min(float(p_ls[0]), float(p_lh[0])))
        z_fold_mid = 0.068
        r2_x = right_body_x - 0.030
        r2_dst_x = left_body_x + 0.020
        R_app2   = np.array([r2_x, 0.165, z_fold_mid])
        R_touch2 = np.array([r2_x, 0.015, z_fold_mid])
        R_peel2  = np.array([r2_x, 0.125, z_fold_mid])
        R_up2    = np.array([0.5 * (r2_x + r2_dst_x), 0.205, z_fold_mid])
        R_over2  = np.array([r2_dst_x, 0.125, z_fold_mid])

        R_pos = np.zeros((n_steps, 3), dtype=np.float64)
        L_pos = np.zeros((n_steps, 3), dtype=np.float64)
        R_pinch = np.zeros(n_steps, dtype=np.float64)
        L_pinch = np.zeros(n_steps, dtype=np.float64)
        R_yaw = np.zeros(n_steps, dtype=np.float64)
        L_yaw = np.zeros(n_steps, dtype=np.float64)
        phase = np.zeros(n_steps, dtype=np.int32)

        for s in range(n_steps):
            t = s * dt
            rp, rc, ry = R_ready.copy(), 0.0, 0.0
            lp, lc, ly = L_ready.copy(), 0.0, 0.0
            ph = 0
            if t < 0.4:
                ph = 0
            elif t < 3.9:
                rp, rc = _eval_fold_segment(t - 0.4, R_ready, R_app1, R_touch1, R_peel1, R_up1, R_over1)
                lp, lc = _eval_fold_segment(t - 0.4, L_ready, L_app1, L_touch1, L_peel1, L_up1, L_over1)
                ph = 1
            elif t < 7.4:
                rp, rc = _eval_fold_segment(t - 3.9, R_ready, R_app2, R_touch2, R_peel2, R_up2, R_over2, lift_release=True)
                ry = 0.25
                ph = 2
            else:
                ph = 4
            rp[1] = max(rp[1], 0.014 + 0.026 * (1.0 - rc))
            lp[1] = max(lp[1], 0.014 + 0.026 * (1.0 - lc))
            R_pos[s], L_pos[s] = rp, lp
            R_pinch[s], L_pinch[s] = rc, lc
            R_yaw[s], L_yaw[s] = ry, ly
            phase[s] = ph
        return R_pos, L_pos, R_pinch, L_pinch, R_yaw, L_yaw, phase, total_time, [1, 2]

    elif fold_type == "trousers":
        # 2-phase DexGarmentLab standard trousers fold (trousers laid horizontally along X after rot_y=90):
        #   Phase 1: Bimanual fold front leg (-Z side: front_waist + front_cuff) onto back leg (+Z side) [0.4..3.9s]
        #   Phase 2: Single-hand fold stacked 4-layer cuffs over 0.73m to waist with carry_dur=1.80s [3.9..8.2s]
        #            so peak horizontal hand speed stays <= 0.76 m/s (3.8mm/step < 4.5mm body_contact_radius, zero tunneling!)
        p2_carry_dur = 1.80
        p2_end = 3.9 + 2.50 + p2_carry_dur  # 8.2s
        total_time = p2_end + 0.90          # 9.1s
        n_steps = int(round(total_time / dt))
        p_lw, p_lc = gam_pts["L_waist"], gam_pts["L_cuff"]
        p_rw, p_rc = gam_pts["R_waist"], gam_pts["R_cuff"]

        if 0.5 * (p_lw[2] + p_lc[2]) <= 0.5 * (p_rw[2] + p_rc[2]):
            front_w, front_c = p_lw, p_lc
            back_w, back_c = p_rw, p_rc
        else:
            front_w, front_c = p_rw, p_rc
            back_w, back_c = p_lw, p_lc

        if front_w[0] <= front_c[0]:
            f_left, f_right = front_w, front_c
            b_left, b_right = back_w, back_c
            cuff_is_right = True
        else:
            f_left, f_right = front_c, front_w
            b_left, b_right = back_c, back_w
            cuff_is_right = False

        fl_x, fl_z = float(f_left[0]) + 0.055, float(f_left[2]) + 0.035
        fr_x, fr_z = float(f_right[0]) - 0.055, float(f_right[2]) + 0.035
        bl_x, bl_z = float(b_left[0]) + 0.055, float(b_left[2]) - 0.055
        br_x, br_z = float(b_right[0]) - 0.055, float(b_right[2]) - 0.055
        leg_sep_z = max(abs(bl_z - fl_z), 0.14)
        up1_y = min(0.22, max(0.17, 0.11 + 0.35 * leg_sep_z))

        L_app1   = np.array([fl_x, 0.165, fl_z])
        L_touch1 = np.array([fl_x, 0.013, fl_z])
        L_peel1  = np.array([fl_x, 0.115, fl_z])
        L_up1    = np.array([0.5 * (fl_x + bl_x), up1_y, 0.5 * (fl_z + bl_z)])
        L_over1  = np.array([bl_x, 0.120, bl_z])

        R_app1   = np.array([fr_x, 0.165, fr_z])
        R_touch1 = np.array([fr_x, 0.013, fr_z])
        R_peel1  = np.array([fr_x, 0.115, fr_z])
        R_up1    = np.array([0.5 * (fr_x + br_x), up1_y, 0.5 * (fr_z + br_z)])
        R_over1  = np.array([br_x, 0.120, br_z])

        # Phase 2: Single-hand outside-descend + inward-scoop-close across the 4-layer free cuff boundary (yaw = ±pi/2):
        # 1) Descend open at p2_touch_x = edge ± 4mm so open 4 fingers land 2.0cm OUTSIDE all 4 stacked layers on the
        #    bare tabletop (never squashing overhanging front_leg!), while thumb rests 3.2cm inside as an anvil.
        # 2) Glide wrist 2.4cm inward during close (p2_touch_x -> p2_close_x = edge ± 28mm): 4 fingers sweep +4.6cm
        #    along the tabletop cleanly underneath ALL 4 layers to 2.7cm inside while thumb stays stationary (+3.2->+2.4cm)!
        z_back_outer = 0.5 * (float(b_left[2]) + float(b_right[2]))
        z_back_mid = z_back_outer - 0.075
        leg_len = abs(br_x - bl_x)
        up2_y = min(0.32, max(0.26, 0.16 + 0.28 * leg_len))
        x_lo = float(settled_np[:, 0].min()) if settled_np is not None else min(float(b_left[0]), float(f_left[0]))
        x_hi = float(settled_np[:, 0].max()) if settled_np is not None else max(float(b_right[0]), float(f_right[0]))
        if cuff_is_right:
            p2_touch_x = x_hi - 0.004
            p2_close_x = x_hi - 0.028
            p2_dst_x = float(b_left[0]) + 0.025
        else:
            p2_touch_x = x_lo + 0.004
            p2_close_x = x_lo + 0.028
            p2_dst_x = float(b_right[0]) - 0.025

        H_app2   = np.array([p2_touch_x, 0.180, z_back_mid])
        H_touch2 = np.array([p2_touch_x, 0.013, z_back_mid])
        H_close2 = np.array([p2_close_x, 0.013, z_back_mid])
        H_peel2  = np.array([p2_close_x, 0.165, z_back_mid])
        H_up2    = np.array([0.5 * (p2_close_x + p2_dst_x), up2_y, z_back_mid])
        H_over2  = np.array([p2_dst_x, 0.145, z_back_mid])

        R_pos = np.zeros((n_steps, 3), dtype=np.float64)
        L_pos = np.zeros((n_steps, 3), dtype=np.float64)
        R_pinch = np.zeros(n_steps, dtype=np.float64)
        L_pinch = np.zeros(n_steps, dtype=np.float64)
        R_yaw = np.zeros(n_steps, dtype=np.float64)
        L_yaw = np.zeros(n_steps, dtype=np.float64)
        phase = np.zeros(n_steps, dtype=np.int32)

        for s in range(n_steps):
            t = s * dt
            rp, rc, ry = R_ready.copy(), 0.0, 0.0
            lp, lc, ly = L_ready.copy(), 0.0, 0.0
            ph = 0
            if t < 0.4:
                ph = 0
            elif t < 3.9:
                lp, lc = _eval_fold_segment(t - 0.4, L_ready, L_app1, L_touch1, L_peel1, L_up1, L_over1, lift_release=True)
                rp, rc = _eval_fold_segment(t - 0.4, R_ready, R_app1, R_touch1, R_peel1, R_up1, R_over1, lift_release=True)
                ph = 1
            elif t < p2_end:
                if cuff_is_right:
                    rp, rc = _eval_fold_segment(
                        t - 3.9, R_ready, H_app2, H_touch2, H_peel2, H_up2, H_over2,
                        lift_release=True, touch_close=H_close2, carry_dur=p2_carry_dur,
                    )
                    ry = -0.5 * np.pi
                else:
                    lp, lc = _eval_fold_segment(
                        t - 3.9, L_ready, H_app2, H_touch2, H_peel2, H_up2, H_over2,
                        lift_release=True, touch_close=H_close2, carry_dur=p2_carry_dur,
                    )
                    ly = +0.5 * np.pi
                ph = 2
            else:
                ph = 4
            rp[1] = max(rp[1], 0.013 + 0.006 * (1.0 - rc))
            lp[1] = max(lp[1], 0.013 + 0.006 * (1.0 - lc))
            R_pos[s], L_pos[s] = rp, lp
            R_pinch[s], L_pinch[s] = rc, lc
            R_yaw[s], L_yaw[s] = ry, ly
            phase[s] = ph
        return R_pos, L_pos, R_pinch, L_pinch, R_yaw, L_yaw, phase, total_time, [1, 2]

    raise ValueError(f"Unsupported fold_type: {fold_type}")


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


def export_pathtrace_usd(
    usda_path: Path,
    cloth_frames: np.ndarray,
    cloth_faces: np.ndarray,
    r_vis_frames: np.ndarray,
    r_faces: np.ndarray,
    l_vis_frames: np.ndarray,
    l_faces: np.ndarray,
    r_wr_frames: np.ndarray,
    l_wr_frames: np.ndarray,
    gam_pts_yup: dict[str, np.ndarray],
    fps: float = 30.0,
    cloth_color: tuple[float, float, float] = (0.82, 0.34, 0.14),
):
    """Export time-sampled Y-up USD scene for Isaac Sim RTX PathTracing + DLSS."""
    n_fr = len(cloth_frames)
    stage = Usd.Stage.CreateNew(str(usda_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_fr - 1)
    stage.SetTimeCodesPerSecond(fps)

    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Looks")

    # Realistic PBR materials
    mat_table = _make_pbr_mat(stage, "/World/Looks/TableMat", (0.78, 0.80, 0.82), roughness=0.72, metallic=0.0)
    mat_cloth = _make_pbr_mat(stage, "/World/Looks/CottonMat", cloth_color, roughness=0.92, metallic=0.0)
    mat_xhand = _make_pbr_mat(stage, "/World/Looks/XHandMat", (0.12, 0.13, 0.15), roughness=0.38, metallic=0.25)
    mat_arm   = _make_pbr_mat(stage, "/World/Looks/ArmMat", (0.86, 0.88, 0.90), roughness=0.32, metallic=0.45)
    mat_joint = _make_pbr_mat(stage, "/World/Looks/JointMat", (0.20, 0.42, 0.68), roughness=0.35, metallic=0.55)
    mat_gam   = _make_pbr_mat(stage, "/World/Looks/GAMMarkerMat", (0.10, 0.85, 0.45), roughness=0.30, metallic=0.0)

    # Workbench tabletop (clean matte light studio surface)
    tb = UsdGeom.Mesh.Define(stage, "/World/Table")
    tb.CreatePointsAttr([(-1.4, 0.0, -1.0), (1.4, 0.0, -1.0), (1.4, 0.0, 1.0), (-1.4, 0.0, 1.0),
                         (-1.4, -0.04, -1.0), (1.4, -0.04, -1.0), (1.4, -0.04, 1.0), (-1.4, -0.04, 1.0)])
    tb.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    tb.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 1, 2, 6, 5, 3, 0, 4, 7])
    _bind_mat(tb.GetPrim(), mat_table)

    # Helper for time-sampled animated triangle mesh
    def define_anim_mesh(path: str, frames_np: np.ndarray, faces_np: np.ndarray, mat):
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreateFaceVertexCountsAttr([3] * len(faces_np))
        mesh.CreateFaceVertexIndicesAttr(faces_np.reshape(-1).tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr().Set(True)
        pts_attr = mesh.CreatePointsAttr()
        for fi in range(n_fr):
            pts_attr.Set(frames_np[fi].tolist(), time=fi)
        _bind_mat(mesh.GetPrim(), mat)
        return mesh

    define_anim_mesh("/World/Garment", cloth_frames, cloth_faces, mat_cloth)
    define_anim_mesh("/World/RightXHand", r_vis_frames, r_faces, mat_xhand)
    define_anim_mesh("/World/LeftXHand", l_vis_frames, l_faces, mat_xhand)

    # Animated 2-link robot arms (cylinders + elbow spheres)
    R_sh = np.array([+0.38, 0.36, +0.62], dtype=np.float64)
    L_sh = np.array([-0.38, 0.36, +0.62], dtype=np.float64)

    def make_cyl_xf(prim_path: str, radius: float, mat):
        c = UsdGeom.Cylinder.Define(stage, prim_path)
        c.CreateAxisAttr("Y")
        c.CreateHeightAttr(1.0)
        c.CreateRadiusAttr(radius)
        _bind_mat(c.GetPrim(), mat)
        xf = UsdGeom.Xformable(c.GetPrim())
        t_op = xf.AddTranslateOp()
        r_op = xf.AddOrientOp()
        s_op = xf.AddScaleOp()
        return t_op, r_op, s_op

    def seg_trs(p0: np.ndarray, p1: np.ndarray):
        mid = 0.5 * (p0 + p1)
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            return Gf.Vec3d(*mid), Gf.Quatf(1.0, 0.0, 0.0, 0.0), Gf.Vec3f(1.0, 0.001, 1.0)
        u = d / L
        y_ax = np.array([0.0, 1.0, 0.0])
        c = np.cross(y_ax, u)
        dot = float(np.clip(np.dot(y_ax, u), -1.0, 1.0))
        if np.linalg.norm(c) < 1e-6:
            q = Gf.Quatf(1.0, 0.0, 0.0, 0.0) if dot > 0 else Gf.Quatf(0.0, 1.0, 0.0, 0.0)
        else:
            ang = np.arccos(dot)
            ax = c / np.linalg.norm(c)
            q = Gf.Quatf(float(np.cos(ang / 2)), float(ax[0] * np.sin(ang / 2)), float(ax[1] * np.sin(ang / 2)), float(ax[2] * np.sin(ang / 2)))
        return Gf.Vec3d(*mid), q, Gf.Vec3f(1.0, L, 1.0)

    r_u = make_cyl_xf("/World/RightArmUpper", 0.028, mat_arm)
    r_f = make_cyl_xf("/World/RightArmFore", 0.022, mat_arm)
    l_u = make_cyl_xf("/World/LeftArmUpper", 0.028, mat_arm)
    l_f = make_cyl_xf("/World/LeftArmFore", 0.022, mat_arm)

    r_el = UsdGeom.Sphere.Define(stage, "/World/RightElbow"); r_el.CreateRadiusAttr(0.032); _bind_mat(r_el.GetPrim(), mat_joint)
    l_el = UsdGeom.Sphere.Define(stage, "/World/LeftElbow");  l_el.CreateRadiusAttr(0.032); _bind_mat(l_el.GetPrim(), mat_joint)
    r_el_t = UsdGeom.Xformable(r_el.GetPrim()).AddTranslateOp()
    l_el_t = UsdGeom.Xformable(l_el.GetPrim()).AddTranslateOp()

    for fi in range(n_fr):
        rw = r_wr_frames[fi].astype(np.float64)
        lw = l_wr_frames[fi].astype(np.float64)
        re = solve_2link_ik(R_sh, rw, 0.44, 0.42, np.array([+0.55, 0.65, 0.20]))
        le = solve_2link_ik(L_sh, lw, 0.44, 0.42, np.array([-0.55, 0.65, 0.20]))
        for ops, p0, p1 in ((r_u, R_sh, re), (r_f, re, rw), (l_u, L_sh, le), (l_f, le, lw)):
            t_v, q_v, s_v = seg_trs(p0, p1)
            ops[0].Set(t_v, time=fi); ops[1].Set(q_v, time=fi); ops[2].Set(s_v, time=fi)
        r_el_t.Set(Gf.Vec3d(*re), time=fi)
        l_el_t.Set(Gf.Vec3d(*le), time=fi)

    # GAM Keypoint markers (visible during Phase 0 [frames 0..15] then scaled to 0 during folding!)
    for nm, pt in gam_pts_yup.items():
        sp = UsdGeom.Sphere.Define(stage, f"/World/GAM_{nm}")
        sp.CreateRadiusAttr(0.011)
        _bind_mat(sp.GetPrim(), mat_gam)
        xf = UsdGeom.Xformable(sp.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(float(pt[0]), float(pt[1]) + 0.014, float(pt[2])))
        sc = xf.AddScaleOp()
        for fi in range(n_fr):
            s_val = 1.0 if fi < 16 else 0.0001
            sc.Set(Gf.Vec3f(s_val, s_val, s_val), time=fi)

    stage.GetRootLayer().Save()
    print(f"Exported Isaac Sim PathTracing USD: {usda_path} ({n_fr} frames @ {fps:.0f} fps)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="100% Pure NeDO + Real XHand + GAM Keypoints Fold")
    parser.add_argument("--preset", choices=["official", "fast"], default="official")
    parser.add_argument("--hz", type=int, default=0, help="Override simulation frequency (e.g. 300, 240, 180)")
    parser.add_argument("--iters", type=int, default=0, help="Override NeDO iterations per step")
    parser.add_argument("--refresh-every", type=int, default=0, help="Override intra-iteration contact refresh stride")
    parser.add_argument("--mu-pinch", type=float, default=0.0, help="Override active pinch friction coefficient")
    parser.add_argument("--wide-pinch", action="store_true", default=None)
    parser.add_argument("--five-finger", action="store_true", help="Enable Mode A: 5-finger coplanar wide pinch")
    parser.add_argument("--fn-limit", type=float, default=0.0, help="Force-limited opposing pinch target per hand in Newtons (0=off)")
    parser.add_argument("--k-body", type=float, default=0.0, help="Override body_contact_stiffness N/m (0=preset default)")
    parser.add_argument("--k-cloth", type=float, default=0.0, help="Override cloth_contact_stiffness N/m (0=auto proportional to k_body)")
    parser.add_argument("--body-radius", type=float, default=0.0, help="Override body_contact_radius in meters (0=preset default)")
    parser.add_argument("--fast-gpu", action="store_true", help="Enable zero-sync GPU FK + 5-group BVH + static table + GPU metrics")
    parser.add_argument("--iters-low", type=int, default=0, help="Adaptive low-iteration CUDA graph count during non-contact phases (0=off)")
    parser.add_argument("--no-body-ccd", action="store_true", help="Disable intra-iteration body ray-cast CCD for ablation")
    parser.add_argument("--gam-seed", type=int, default=0, help="Deterministic seed for PointNet++ GAM sampling (-1=unseeded)")
    parser.add_argument("--no-usd", action="store_true", help="Skip USD export for fast benchmarking")
    parser.add_argument("--tag", type=str, default="", help="Optional output tag")
    parser.add_argument("--garment-usd", type=str, default="", help="Path to DexGarmentLab garment USD (default: TNLC_042)")
    parser.add_argument("--fold-type", choices=["auto", "tops", "dress", "nosleeve", "trousers"], default="auto")
    parser.add_argument("--gam-category", choices=["auto", "Tops_LongSleeve", "Tops_FrontOpen", "Tops_NoSleeve", "Trousers", "Dress_LongSleeve"], default="auto")
    parser.add_argument("--rot-y", type=float, default=None, help="Initial tabletop Y-rotation in degrees (default: 90 for trousers, 0 otherwise)")
    parser.add_argument("--scale", type=float, default=0.0072, help="Garment USD scale factor")
    parser.add_argument("--out-dir", type=str, default="", help="Optional output directory for USD/NPZ")
    parser.add_argument("--cloth-color", type=str, default="0.82,0.34,0.14", help="RGB cloth color for USD export")
    parser.add_argument("--summary-json", type=str, default="", help="Optional path to dump JSON summary metrics")
    args = parser.parse_args()

    garment_usd = Path(args.garment_usd) if args.garment_usd else GARMENT_USD
    garment_name = garment_usd.parent.name
    fold_type, gam_category, rot_y_deg = _infer_garment_spec(garment_usd, args.fold_type, args.gam_category, args.rot_y)
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.garment_usd or args.out_dir:
        stem = args.tag or garment_name.lower()
        out_npz = out_dir / f"rollout_{stem}.npz"
        out_usda = out_dir / f"{stem}_fold.usda"
    else:
        out_npz = OUT_NPZ
        out_usda = OUT_USDA
    cloth_color = tuple(float(c) for c in args.cloth_color.split(","))

    device = resolve_device()
    verts, faces = load_garment_true_3d(str(garment_usd), scale=args.scale, y0=0.004)
    if abs(rot_y_deg) > 1e-6:
        verts = _rotate_yup_y(verts, rot_y_deg)
        verts[:, 0] -= 0.5 * (verts[:, 0].min() + verts[:, 0].max())
        verts[:, 2] -= 0.5 * (verts[:, 2].min() + verts[:, 2].max())
    col_margin = 0.0022 if args.five_finger else 0.0028
    r_xhand = XHandModel("right", col_target_faces=110, watertight_hull=True, col_margin=col_margin)
    l_xhand = XHandModel("left", col_target_faces=110, watertight_hull=True, col_margin=col_margin)

    if args.preset == "official":
        hz = args.hz or 300
        iters = args.iters or 30
        refresh_every = args.refresh_every or 6
        mu_pinch = args.mu_pinch or (3.5 if args.five_finger else 4.5)
        wide_pinch = True if args.wide_pinch is None else args.wide_pinch
        five_finger = bool(args.five_finger)
        fn_limit = args.fn_limit
        mat = Material(density=0.28, tri_ke=22.0, tri_ka=38.0, edge_ke=2.0e-3, friction=mu_pinch, cloth_friction=0.60)
        kb_eff = args.k_body if args.k_body > 0 else 900.0
        kc_eff = args.k_cloth if args.k_cloth > 0 else (300.0 * (kb_eff / 900.0))
        phys = PhysicsConfig(
            dt=1.0 / hz, gravity=9.81, damping_rate=10.0,
            body_contact_radius=args.body_radius if args.body_radius > 0 else 0.0045,
            body_contact_stiffness=kb_eff,
            cloth_contact_radius=0.0022, cloth_contact_stiffness=kc_eff,
            friction_eps=0.010,
        )
        solv = SolverConfig(iterations=iters, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.014, dat_gamma=0.85, filter_rings=2)
    else:
        hz = args.hz or 180
        iters = args.iters or 20
        refresh_every = args.refresh_every or 5
        mu_pinch = args.mu_pinch or 14.0
        wide_pinch = False if args.wide_pinch is None else args.wide_pinch
        five_finger = bool(args.five_finger)
        fn_limit = args.fn_limit
        mat = Material(density=0.35, tri_ke=65.0, tri_ka=120.0, edge_ke=6.0e-3, friction=mu_pinch, cloth_friction=0.50)
        phys = PhysicsConfig(
            dt=1.0 / hz, gravity=9.81, damping_rate=12.0,
            body_contact_radius=args.body_radius if args.body_radius > 0 else 0.0045,
            body_contact_stiffness=args.k_body if args.k_body > 0 else 550.0,
            cloth_contact_radius=0.0022, cloth_contact_stiffness=75.0,
            friction_eps=0.010,
        )
        solv = SolverConfig(iterations=iters, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.012, dat_gamma=0.85, filter_rings=2)

    dt = 1.0 / hz
    tag = args.tag or f"{garment_name}_{args.preset}_{hz}hz_{iters}it{'_5f' if five_finger else ''}{'_gpu' if args.fast_gpu else ''}"
    print(
        f"[CONFIG {tag}] garment={garment_name} fold_type={fold_type} gam={gam_category} rot_y={rot_y_deg:.0f}deg | "
        f"dt=1/{hz}s iters={iters} iters_low={args.iters_low} refresh={refresh_every} "
        f"mu_pinch={mu_pinch} five_finger={five_finger} fn_limit={fn_limit} fast_gpu={args.fast_gpu} "
        f"body_ccd={not args.no_body_ccd} col_margin={col_margin*1000:.1f}mm tri_ke={mat.tri_ke} "
        f"k_body={phys.body_contact_stiffness} k_cloth={phys.cloth_contact_stiffness}",
        flush=True,
    )

    model = ModelBuilder(torch.as_tensor(verts, device=device), torch.as_tensor(faces, device=device)).build(mat, phys, filter_rings=2)

    table_rb = make_box_rigid_body("table", (2.00, 0.04, 1.60), (0.0, -0.02, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device)
    table_v = table_rb.world_vertices().detach().cpu().numpy()
    table_f = table_rb.faces.detach().cpu().numpy().astype(np.int32)
    n_tv = len(table_v)
    n_rv = sum(len(r_xhand.col_verts[k]) for k in r_xhand.col_link_order)
    all_faces_np = np.vstack([table_f, r_xhand.col_packed_faces + n_tv, l_xhand.col_packed_faces + n_tv + n_rv]).astype(np.int32)
    body_faces_t = torch.as_tensor(all_faces_np, dtype=torch.int32, device=device)

    if args.fast_gpu:
        # 5 coarse broadphase groups -> 27 independent watertight single-hull BVHs emitting 7 compact slots:
        # [0]=Table, [1]=R_Thumb(Top-1), [2..3]=R_FingersPalm(Top-2), [4]=L_Thumb(Top-1), [5..6]=L_FingersPalm(Top-2).
        # Cuts per-iteration vertex_gradient slot bandwidth by 36% while preserving zero-sticking simultaneous
        # crevice planes and exact P0 opposing-jaw F_pinch = min(F_thumb, F_fingers)!
        r_thumb_f, r_other_f = r_xhand.group_collision_faces()
        l_thumb_f, l_other_f = l_xhand.group_collision_faces()
        comp_groups = [
            torch.as_tensor(table_f, dtype=torch.int32, device=device),
            torch.as_tensor(r_thumb_f + n_tv, dtype=torch.int32, device=device),
            torch.as_tensor(r_other_f + n_tv, dtype=torch.int32, device=device),
            torch.as_tensor(l_thumb_f + n_tv + n_rv, dtype=torch.int32, device=device),
            torch.as_tensor(l_other_f + n_tv + n_rv, dtype=torch.int32, device=device),
        ]
        group_slots = [1, 2, 4, 2, 4]
        static_comps = {0}
        body_mu = [1.0, mu_pinch, mu_pinch, mu_pinch, mu_pinch]
    else:
        comp_groups = None
        group_slots = None
        static_comps = None
        n_rcomp = len(r_xhand.col_link_order)
        n_comp = 1 + n_rcomp + len(l_xhand.col_link_order)
        body_mu = [1.0] + [mu_pinch] * (n_comp - 1)

    use_capstan = bool(five_finger)
    solver = PureContactAwareNeDOSolver(
        model, body_faces_t, weights_path=DEFAULT_PRETRAINED, solver_config=solv,
        body_mu=body_mu, refresh_every=refresh_every, body_ccd=(not args.no_body_ccd), lagged_load=True,
        component_groups=comp_groups, group_slots=group_slots, static_components=static_comps,
        analytic_ground_y=(0.0 if args.fast_gpu else None),
        iterations_low=args.iters_low,
        pinch_cloth_boost=True,
        pinch_k_scale=3.0,
        pinch_mu_scale=2.0,
    )
    if args.fast_gpu:
        so = solver.body_query._slot_offsets_list
        rt_end, rf_end, lt_end = so[2], so[3], so[4]
        n_comp = solver.body_query.num_slots

    # Park hands high & gravity-drape TNLC_042 flat onto table (2.0s)
    Tr0 = r_xhand.wrist_tf_for_pinch(np.array([+0.42, 0.28, +0.34]))
    Tl0 = l_xhand.wrist_tf_for_pinch(np.array([-0.42, 0.28, +0.34]))
    b0_np = np.vstack([
        table_v,
        r_xhand.packed_vertices(Tr0, r_xhand.pinch_joints(0.0, tight=True, wide=wide_pinch), collision=True),
        l_xhand.packed_vertices(Tl0, l_xhand.pinch_joints(0.0, tight=True, wide=wide_pinch), collision=True),
    ]).astype(np.float32)
    body_pos = torch.as_tensor(b0_np, dtype=torch.float32, device=device)
    for _ in range(int(round(2.0 * hz))):
        solver.step(body_pos, body_pos)
    p_pre = solver.state.positions
    p_pre[:, 0].sub_(0.5 * (p_pre[:, 0].min() + p_pre[:, 0].max()))
    p_pre[:, 2].sub_(0.5 * (p_pre[:, 2].min() + p_pre[:, 2].max()))
    solver.state.velocity.zero_()
    solver.state.history = None
    solver.state.collision_snapshot = None

    settled_np = p_pre.detach().cpu().numpy()
    print(f"{garment_name} settled: {len(verts)}V/{len(faces)}F | span={settled_np[:,0].max()-settled_np[:,0].min():.3f}x{settled_np[:,2].max()-settled_np[:,2].min():.3f}m | max_y={settled_np[:,1].max()*100:.2f}cm", flush=True)

    # Extract real DexGarmentLab PointNet++ GAM keypoints on settled garment!
    gam_pts, gam_vids = extract_gam_keypoints(
        settled_np, seed=args.gam_seed, gam_category=gam_category, fold_type=fold_type, rot_y_deg=rot_y_deg
    )
    print(f"DexGarmentLab GAM ({gam_category}) Keypoints (Y-up meters):", flush=True)
    for nm, pt in gam_pts.items():
        print(f"  {nm:12s} (vid={gam_vids[nm]:5d}): ({pt[0]:+.3f}, {pt[1]:+.3f}, {pt[2]:+.3f})", flush=True)

    R_pos, L_pos, R_pinch, L_pinch, R_yaw, L_yaw, phase, total_time, active_phases = plan_gam_trajectories(
        gam_pts, dt, fold_type=fold_type, settled_np=settled_np
    )
    n_steps = len(phase)
    save_stride = max(1, hz // 30)  # 30 fps

    # Precompute zero-sync contact/near-cloth mask for Dual CUDA Graph adaptive iterations
    near_raw = (R_pos[:, 1] < 0.115) | (L_pos[:, 1] < 0.115) | (R_pinch > 0.0) | (L_pinch > 0.0)
    pad_pre = int(round(0.10 * hz))
    pad_post = int(round(0.25 * hz))
    near_cloth = np.zeros(n_steps, dtype=bool)
    if near_raw.any():
        csum = np.concatenate([[0], np.cumsum(near_raw.astype(np.int32))])
        lo_idx = np.clip(np.arange(n_steps) - pad_post, 0, n_steps)
        hi_idx = np.clip(np.arange(n_steps) + pad_pre + 1, 0, n_steps)
        near_cloth = (csum[hi_idx] - csum[lo_idx]) > 0

    if args.fast_gpu:
        r_gpu_fk = r_xhand.build_gpu_fk(device, tight=False, wide=wide_pinch, five_finger=five_finger, capstan_curl=use_capstan)
        l_gpu_fk = l_xhand.build_gpu_fk(device, tight=False, wide=wide_pinch, five_finger=five_finger, capstan_curl=use_capstan)
        wp_dev = wp.get_device(str(device))

        R_pos_wp = wp.array(R_pos.astype(np.float32), dtype=wp.vec3, device=wp_dev)
        L_pos_wp = wp.array(L_pos.astype(np.float32), dtype=wp.vec3, device=wp_dev)
        R_yaw_wp = wp.array(R_yaw.astype(np.float32), dtype=float, device=wp_dev)
        L_yaw_wp = wp.array(L_yaw.astype(np.float32), dtype=float, device=wp_dev)
        R_pinch_wp = wp.array(R_pinch.astype(np.float32), dtype=float, device=wp_dev)
        L_pinch_wp = wp.array(L_pinch.astype(np.float32), dtype=float, device=wp_dev)

        fn_4_t = torch.zeros(4, dtype=torch.float32, device=device)
        pinch_act_t = torch.zeros(2, dtype=torch.float32, device=device)
        step_pen_vc_t = torch.zeros(1, dtype=torch.int32, device=device)
        max_pen_vc_t = torch.zeros(1, dtype=torch.int32, device=device)
        max_deep_pen_t = torch.zeros(1, dtype=torch.float32, device=device)
        ph_max_y_t = torch.zeros(5, dtype=torch.float32, device=device)
        fn_hist_t = torch.zeros(n_steps, dtype=torch.float32, device=device)
        fn_pinch_hist_t = torch.zeros((n_steps, 2), dtype=torch.float32, device=device)
        pinch_hist_t = torch.zeros((n_steps, 2), dtype=torch.float32, device=device)

        fn_4_wp = from_torch(fn_4_t)
        pinch_act_wp = from_torch(pinch_act_t)
        step_pen_vc_wp = from_torch(step_pen_vc_t)
        max_pen_vc_wp = from_torch(max_pen_vc_t)
        max_deep_pen_wp = from_torch(max_deep_pen_t)
        ph_max_y_wp = from_torch(ph_max_y_t)
        fn_hist_wp = from_torch(fn_hist_t)
        fn_pinch_hist_wp = from_torch(fn_pinch_hist_t)
        pinch_hist_wp = from_torch(pinch_hist_t)
        body_mu_wp = from_torch(solver._body_mu_t)

        # Double-buffered GPU body positions (static table stays intact at [:n_tv])
        body_bufs = [body_pos.clone(), body_pos.clone()]
        body_bufs_wp = [from_torch(body_bufs[0], dtype=wp.vec3), from_torch(body_bufs[1], dtype=wp.vec3)]
        cur_idx = 0

        save_steps = sorted(set([min(n_steps - 1, int(round(k * hz / 30.0))) for k in range(int(round(total_time * 30.0)))] + [n_steps - 1]))
        save_step_set = set(save_steps)
        saved_cloth_gpu = torch.empty((len(save_steps), len(verts), 3), dtype=torch.float32, device=device)
        save_ptr = 0
        step_ms_list = []

        # Warmup dual CUDA graph capture outside wall clock? No, include in wall clock or warmup 1 step?
        # Keep timing strictly identical to baseline (starts right before loop, ends right after loop + sync).
        torch.cuda.synchronize()
        t_wall0 = time.perf_counter()
        low_steps = 0
        for s in range(n_steps):
            nxt_idx = 1 - cur_idx
            with wp.ScopedStream(warp_stream(device), sync_enter=False, sync_exit=False):
                wp.launch(
                    _update_pinch_and_mu_kernel, dim=1,
                    inputs=[
                        int(s), R_pinch_wp, L_pinch_wp, float(fn_limit), float(mu_pinch),
                        int(rf_end), int(n_comp),
                        fn_4_wp, pinch_act_wp, body_mu_wp,
                        step_pen_vc_wp, max_pen_vc_wp, fn_hist_wp, fn_pinch_hist_wp, pinch_hist_wp,
                    ],
                    device=wp_dev,
                )
                r_gpu_fk.update_into(R_pos_wp, R_yaw_wp, s, pinch_act_wp, 0, body_bufs_wp[nxt_idx], n_tv)
                l_gpu_fk.update_into(L_pos_wp, L_yaw_wp, s, pinch_act_wp, 1, body_bufs_wp[nxt_idx], n_tv + n_rv)

            use_low = (args.iters_low > 0) and (not bool(near_cloth[s]))
            if use_low:
                low_steps += 1
            info = solver.step(body_bufs[cur_idx], body_bufs[nxt_idx], use_low_iters=use_low)
            cur_idx = nxt_idx

            bc = solver.state.body_contact
            ph = int(phase[s])
            with wp.ScopedStream(warp_stream(device), sync_enter=False, sync_exit=False):
                wp.launch(_reset_step_accum_kernel, dim=1, inputs=[fn_4_wp, step_pen_vc_wp], device=wp_dev)
                wp.launch(
                    _eval_hand_metrics_kernel, dim=len(verts),
                    inputs=[
                        from_torch(solver.state.positions, dtype=wp.vec3),
                        from_torch(bc.collision_points, dtype=wp.vec3),
                        from_torch(bc.collision_normals, dtype=wp.vec3),
                        int(rt_end), int(rf_end), int(lt_end), float(phys.body_contact_radius),
                        float(phys.body_contact_stiffness), float(col_margin), int(ph),
                        fn_4_wp, step_pen_vc_wp, max_deep_pen_wp, ph_max_y_wp,
                    ],
                    device=wp_dev,
                )

            if s >= 5:
                step_ms_list.append(float(info["step_ms"]))
            if s in save_step_set:
                saved_cloth_gpu[save_ptr].copy_(solver.state.positions)
                save_ptr += 1

        # Record final step's Fn & pen_vcount
        with wp.ScopedStream(warp_stream(device), sync_enter=False, sync_exit=False):
            fn_hist_t[n_steps - 1] = fn_4_t[0] + fn_4_t[1] + fn_4_t[2] + fn_4_t[3]
            fn_pinch_hist_t[n_steps - 1, 0] = torch.minimum(fn_4_t[0], fn_4_t[1])
            fn_pinch_hist_t[n_steps - 1, 1] = torch.minimum(fn_4_t[2], fn_4_t[3])
            max_pen_vc_t[0] = torch.maximum(max_pen_vc_t[0], step_pen_vc_t[0])
        torch.cuda.synchronize()
        sim_wall_s = time.perf_counter() - t_wall0

        arr_c = saved_cloth_gpu.detach().cpu().numpy()
        fn_hist_np = fn_hist_t.detach().cpu().numpy()
        fn_pinch_hist_np = fn_pinch_hist_t.detach().cpu().numpy()
        pinch_hist_np = pinch_hist_t.detach().cpu().numpy()
        ph_my_np = ph_max_y_t.detach().cpu().numpy()
        ph_my = {1: float(ph_my_np[1]), 2: float(ph_my_np[2]), 3: float(ph_my_np[3])}
        max_pen_vcount = int(max_pen_vc_t.item())
        max_deep_pen_mm = float(max_deep_pen_t.item())
        saved_ph = [int(phase[s]) for s in save_steps]
        saved_fn_tot = [float(fn_hist_np[s]) for s in save_steps]
        saved_fn_pinch = fn_pinch_hist_np[save_steps].astype(np.float32)  # (F, 2): [R_pinch, L_pinch]
        saved_fn = [float(max(saved_fn_pinch[k, 0], saved_fn_pinch[k, 1])) for k in range(len(save_steps))]
        active_r = fn_pinch_hist_np[:, 0][fn_pinch_hist_np[:, 0] > 0.2]
        active_l = fn_pinch_hist_np[:, 1][fn_pinch_hist_np[:, 1] > 0.2]
        med_pinch_r = float(np.median(active_r)) if len(active_r) else 0.0
        med_pinch_l = float(np.median(active_l)) if len(active_l) else 0.0
        peak_pinch_r = float(fn_pinch_hist_np[:, 0].max())
        peak_pinch_l = float(fn_pinch_hist_np[:, 1].max())
        peak_tot_4ch = float(fn_hist_np.max())
        mean_ms = (sim_wall_s * 1000.0) / max(n_steps, 1)
        mean_fps = 1000.0 / max(mean_ms, 1e-3)
        saved_fps = [mean_fps] * len(save_steps)

        if not args.no_usd:
            saved_r_vis, saved_l_vis, saved_r_wr, saved_l_wr = [], [], [], []
            for s in save_steps:
                Tr = r_xhand.wrist_tf_for_pinch(R_pos[s], yaw=R_yaw[s])
                Tl = l_xhand.wrist_tf_for_pinch(L_pos[s], yaw=L_yaw[s])
                qr = r_xhand.pinch_joints(float(pinch_hist_np[s, 0]), tight=False, wide=wide_pinch, five_finger=five_finger, capstan_curl=use_capstan)
                ql = l_xhand.pinch_joints(float(pinch_hist_np[s, 1]), tight=False, wide=wide_pinch, five_finger=five_finger, capstan_curl=use_capstan)
                saved_r_vis.append(r_xhand.packed_vertices(Tr, qr, collision=False).astype(np.float32))
                saved_l_vis.append(l_xhand.packed_vertices(Tl, ql, collision=False).astype(np.float32))
                saved_r_wr.append(Tr[:3, 3].astype(np.float32))
                saved_l_wr.append(Tl[:3, 3].astype(np.float32))

        settle_acc = np.linalg.norm(arr_c[-10:] - 2.0 * arr_c[-11:-1] + arr_c[-12:-2], axis=-1) * 1000.0
        er_end = model.edge_ratios(solver.state.positions)
        shatter_end = int(((er_end > 2.0) | (er_end < 0.35)).sum().item())
        rt_factor = total_time / max(sim_wall_s, 1e-6)
        vid_fps = (total_time * 30.0) / max(sim_wall_s, 1e-6)
        sx0 = float(arr_c[0, :, 0].max() - arr_c[0, :, 0].min())
        sz0 = float(arr_c[0, :, 2].max() - arr_c[0, :, 2].min())
        sx1 = float(arr_c[-1, :, 0].max() - arr_c[-1, :, 0].min())
        sz1 = float(arr_c[-1, :, 2].max() - arr_c[-1, :, 2].min())
        area_reduce_pct = (1.0 - (sx1 * sz1) / max(sx0 * sz0, 1e-6)) * 100.0
        final_max_y_cm = float(arr_c[-1, :, 1].max() * 100.0)
        jitter_mm = float(settle_acc.mean())
        lift_str = " ".join(f"P{p}={ph_my[p]*100:.1f}cm" for p in active_phases)
        # Audit release-tail contact force across every active phase (last 0.55s of each phase, after opening completes!)
        rel_tail_max_fn = 0.0
        for p_idx in active_phases:
            p_mask = np.where(phase == p_idx)[0]
            if len(p_mask) > 0:
                s_end = int(p_mask[-1]) + 1
                s_a = max(int(p_mask[0]), s_end - int(round(0.60 * hz)))
                s_b = max(s_a + 1, s_end - int(round(0.05 * hz)))
                rel_tail_max_fn = max(rel_tail_max_fn, float(fn_hist_np[s_a:s_b].max()))
        # Strict anti-false-green acceptance gate:
        #   - Trousers MUST converge on BOTH X (4-layer cuff fold) and Z (2-leg fold), preventing bottom-leg drop!
        #   - Strict release-tail (<1.0 N), visual penetration (<=5v & <4.5mm), and anti-jamming cap (<80 N 4ch).
        if fold_type == "trousers":
            fold_ok = (sx1 / max(sx0, 1e-6) <= 0.70) and (sz1 / max(sz0, 1e-6) <= 0.88) and (area_reduce_pct >= 55.0)
        else:
            fold_ok = area_reduce_pct >= 35.0
        jam_cap = max(10.0 * fn_limit, 80.0) if fn_limit > 0.0 else 400.0
        passed = (
            shatter_end == 0
            and saved_fn_tot[-1] < 0.05
            and rel_tail_max_fn < 1.0
            and peak_tot_4ch < jam_cap
            and all(ph_my[p] >= 0.08 for p in active_phases)
            and fold_ok
            and final_max_y_cm < 14.0
            and max_pen_vcount <= 5
            and max_deep_pen_mm < 4.5
        )
        print(
            f"[SUMMARY {tag}] PASS={passed} | Wall={sim_wall_s:.2f}s | StepFPS={mean_fps:.1f} ({mean_ms:.2f}ms/step, low={low_steps}/{n_steps}) | "
            f"RealTime={rt_factor:.2f}x ({vid_fps:.1f} sim-fps@30Hz) | "
            f"Span {sx0:.3f}x{sz0:.3f}m -> {sx1:.3f}x{sz1:.3f}m (Area-{area_reduce_pct:.1f}%) | "
            f"LiftMaxY {lift_str} | "
            f"PinchFn Med(R/L)={med_pinch_r:.2f}/{med_pinch_l:.2f}N Peak(R/L)={peak_pinch_r:.2f}/{peak_pinch_l:.2f}N (Tot4chMax={peak_tot_4ch:.1f}N) | "
            f"FinalMaxY={final_max_y_cm:.1f}cm | FinalFn={saved_fn_tot[-1]:.2f}N | RelTailFn={rel_tail_max_fn:.2f}N | Jitter={jitter_mm:.3f}mm | "
            f"EndShatter={shatter_end} | VisPen(>0.5mm)={max_pen_vcount}v/{max_deep_pen_mm:.2f}mm",
            flush=True,
        )
        if args.summary_json:
            summary_obj = {
                "tag": tag,
                "garment": garment_name,
                "garment_usd": str(garment_usd),
                "fold_type": fold_type,
                "gam_category": gam_category,
                "n_verts": int(len(verts)),
                "n_faces": int(len(faces)),
                "total_time_s": float(total_time),
                "wall_s": float(sim_wall_s),
                "step_fps": float(mean_fps),
                "ms_per_step": float(mean_ms),
                "rt_factor": float(rt_factor),
                "sim_fps_30hz": float(vid_fps),
                "span0_x": sx0, "span0_z": sz0,
                "span1_x": sx1, "span1_z": sz1,
                "area_reduce_pct": float(area_reduce_pct),
                "lift_max_y_cm": {f"P{p}": float(ph_my[p] * 100.0) for p in active_phases},
                "final_max_y_cm": final_max_y_cm,
                "pinch_fn_med_r_n": med_pinch_r,
                "pinch_fn_med_l_n": med_pinch_l,
                "pinch_fn_peak_r_n": peak_pinch_r,
                "pinch_fn_peak_l_n": peak_pinch_l,
                "tot_4ch_peak_fn_n": peak_tot_4ch,
                "final_fn_n": float(saved_fn_tot[-1]),
                "rel_tail_max_fn_n": float(rel_tail_max_fn),
                "jitter_mm": jitter_mm,
                "end_shatter": shatter_end,
                "vis_pen_verts": max_pen_vcount,
                "vis_pen_max_mm": max_deep_pen_mm,
                "passed": bool(passed),
            }
            Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.summary_json).write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
        if args.no_usd:
            return
        np.savez_compressed(
            out_npz,
            cloth=arr_c,
            phase=np.asarray(saved_ph, dtype=np.int32),
            fn=np.asarray(saved_fn, dtype=np.float32),
            fn_pinch=saved_fn_pinch,
            fn_tot_4ch=np.asarray(saved_fn_tot, dtype=np.float32),
            fps=np.asarray(saved_fps, dtype=np.float32),
            mean_fps=np.float32(mean_fps),
            total_time=np.float32(total_time),
            gam_names=np.asarray(list(gam_pts.keys())),
            gam_pts=np.stack(list(gam_pts.values()), axis=0).astype(np.float32),
            garment_name=np.asarray(garment_name),
            fold_type=np.asarray(fold_type),
        )
        export_pathtrace_usd(
            out_usda,
            arr_c, faces.astype(np.int32),
            np.stack(saved_r_vis, axis=0), r_xhand.vis_packed_faces.astype(np.int32),
            np.stack(saved_l_vis, axis=0), l_xhand.vis_packed_faces.astype(np.int32),
            np.stack(saved_r_wr, axis=0), np.stack(saved_l_wr, axis=0),
            gam_pts, fps=30.0, cloth_color=cloth_color,
        )
        return

    def pack_body_col(step_idx: int, r_p: float, l_p: float):
        Tr = r_xhand.wrist_tf_for_pinch(R_pos[step_idx], yaw=R_yaw[step_idx])
        Tl = l_xhand.wrist_tf_for_pinch(L_pos[step_idx], yaw=L_yaw[step_idx])
        qr = r_xhand.pinch_joints(r_p, tight=False, wide=wide_pinch, five_finger=five_finger)
        ql = l_xhand.pinch_joints(l_p, tight=False, wide=wide_pinch, five_finger=five_finger)
        vr = r_xhand.packed_vertices(Tr, qr, collision=True)
        vl = l_xhand.packed_vertices(Tl, ql, collision=True)
        return np.vstack([table_v, vr, vl]).astype(np.float32), Tr, Tl, qr, ql

    saved_cloth, saved_r_vis, saved_l_vis, saved_r_wr, saved_l_wr, saved_ph, saved_fn, saved_fps = [], [], [], [], [], [], [], []
    step_ms_list = []
    ph_my = {1: 0.0, 2: 0.0, 3: 0.0}

    t_wall0 = time.perf_counter()
    n_rlinks = len(r_xhand.col_link_order)
    max_deep_pen_mm = 0.0
    max_pen_vcount = 0
    r_pinch_act, l_pinch_act = 0.0, 0.0
    fn_r_prev, fn_l_prev = 0.0, 0.0
    for s in range(n_steps):
        t = s * dt
        # Force-controlled pinch stop: halt finger over-closure once per-hand normal load reaches fn_limit!
        r_cmd, l_cmd = float(R_pinch[s]), float(L_pinch[s])
        if fn_limit > 0.0:
            if r_cmd < r_pinch_act:
                r_pinch_act = r_cmd
            elif fn_r_prev < fn_limit:
                r_pinch_act = min(r_cmd, r_pinch_act + 0.015)
            if l_cmd < l_pinch_act:
                l_pinch_act = l_cmd
            elif fn_l_prev < fn_limit:
                l_pinch_act = min(l_cmd, l_pinch_act + 0.015)
        else:
            r_pinch_act, l_pinch_act = r_cmd, l_cmd

        # Physically distinct grip vs open-hand smooth shell: active silicone pinch vs open release (mu=0.15)
        solver._body_mu_t[1 : 1 + n_rlinks].fill_(mu_pinch if r_pinch_act > 0.30 else 0.15)
        solver._body_mu_t[1 + n_rlinks :].fill_(mu_pinch if l_pinch_act > 0.30 else 0.15)
        bn_np, Tr, Tl, qr, ql = pack_body_col(s, r_pinch_act, l_pinch_act)
        b_next = torch.as_tensor(bn_np, dtype=torch.float32, device=device)
        info = solver.step(body_pos, b_next)
        body_pos = b_next

        bc = solver.state.body_contact
        pts, nrms = bc.collision_points, bc.collision_normals
        gap = ((solver.state.positions.unsqueeze(1) - pts) * nrms).sum(dim=-1)
        hand_mask = (pts[:, :, 1] > 0.005) & (nrms.norm(dim=-1) > 0.5)
        is_hand = hand_mask & (gap < phys.body_contact_radius)
        pen = (phys.body_contact_radius - gap).clamp_min(0.0)
        # Exact NeDO quadratic contact force matching nedo/energy/contact.py:13
        fn_elem = phys.body_contact_stiffness * (pen / max(phys.body_contact_radius, 1e-6)) * pen * is_hand.float()
        # Per-vertex deduplicated 4-channel opposing pinch force
        f_rt = fn_elem[:, 1:rt_end].max(dim=1).values.sum() if rt_end > 1 else torch.tensor(0.0, device=device)
        f_rf = fn_elem[:, rt_end:rf_end].max(dim=1).values.sum() if rf_end > rt_end else torch.tensor(0.0, device=device)
        f_lt = fn_elem[:, rf_end:lt_end].max(dim=1).values.sum() if lt_end > rf_end else torch.tensor(0.0, device=device)
        f_lf = fn_elem[:, lt_end:].max(dim=1).values.sum() if fn_elem.shape[1] > lt_end else torch.tensor(0.0, device=device)
        fn_r_prev = float(torch.minimum(f_rt, f_rf).item())
        fn_l_prev = float(torch.minimum(f_lt, f_lf).item())
        fn_hands = max(fn_r_prev, fn_l_prev)
        # True visual-surface penetration: col_verts sits +col_margin outside vis_verts, so gap_vis = gap + col_margin
        gap_vis = gap + col_margin
        pen_vis = is_hand & (gap_vis < -0.0005)
        if pen_vis.any():
            max_pen_vcount = max(max_pen_vcount, int(pen_vis.any(dim=-1).sum().item()))
            max_deep_pen_mm = max(max_deep_pen_mm, float((-gap_vis[pen_vis]).max().item() * 1000.0))

        ph = int(phase[s])
        if ph in ph_my:
            ph_my[ph] = max(ph_my[ph], float(solver.state.positions[:, 1].max().item()))
        if s >= 5:
            step_ms_list.append(float(info["step_ms"]))
        if s % save_stride == 0 or s == n_steps - 1:
            saved_cloth.append(solver.state.positions.detach().cpu().numpy().astype(np.float32))
            saved_r_vis.append(r_xhand.packed_vertices(Tr, qr, collision=False).astype(np.float32))
            saved_l_vis.append(l_xhand.packed_vertices(Tl, ql, collision=False).astype(np.float32))
            saved_r_wr.append(Tr[:3, 3].astype(np.float32))
            saved_l_wr.append(Tl[:3, 3].astype(np.float32))
            saved_ph.append(ph)
            saved_fn.append(fn_hands)
            rec = float(np.mean(step_ms_list[-save_stride:])) if step_ms_list else float(info["step_ms"])
            saved_fps.append(1000.0 / max(rec, 1e-3))

        if s % hz == 0 or s == n_steps - 1:
            cp = solver.state.positions.detach().cpu().numpy()
            print(
                f"  t={t:5.2f}s (P{ph}) | span X={cp[:,0].max()-cp[:,0].min():.3f}m Z={cp[:,2].max()-cp[:,2].min():.3f}m | "
                f"com=({cp[:,0].mean():+.2f},{cp[:,2].mean():+.2f}) max_y={cp[:,1].max():.3f}m | Fn={fn_hands:5.1f}N | {info['step_ms']:.2f}ms",
                flush=True,
            )

    mean_ms = float(np.mean(step_ms_list))
    mean_fps = 1000.0 / max(mean_ms, 1e-3)
    arr_c = np.stack(saved_cloth, axis=0)
    settle_acc = np.linalg.norm(arr_c[-10:] - 2.0 * arr_c[-11:-1] + arr_c[-12:-2], axis=-1) * 1000.0
    er_end = model.edge_ratios(solver.state.positions)
    shatter_end = int(((er_end > 2.0) | (er_end < 0.35)).sum().item())

    sim_wall_s = time.perf_counter() - t_wall0
    rt_factor = total_time / max(sim_wall_s, 1e-6)
    vid_fps = (total_time * 30.0) / max(sim_wall_s, 1e-6)
    print(
        f"[SUMMARY {tag}] StepFPS={mean_fps:.1f} ({mean_ms:.2f}ms/step) | RealTime={rt_factor:.2f}x ({vid_fps:.1f} sim-fps@30Hz) | "
        f"Span {arr_c[0,:,0].max()-arr_c[0,:,0].min():.3f}x{arr_c[0,:,2].max()-arr_c[0,:,2].min():.3f}m -> "
        f"{arr_c[-1,:,0].max()-arr_c[-1,:,0].min():.3f}x{arr_c[-1,:,2].max()-arr_c[-1,:,2].min():.3f}m | "
        f"LiftMaxY P1={ph_my[1]*100:.1f}cm P2={ph_my[2]*100:.1f}cm P3={ph_my[3]*100:.1f}cm | "
        f"FinalMaxY={arr_c[-1,:,1].max()*100:.1f}cm | FinalFn={saved_fn[-1]:.2f}N | Jitter={float(settle_acc.mean()):.3f}mm | EndShatter={shatter_end} | VisPen(>0.5mm)={max_pen_vcount}v/{max_deep_pen_mm:.2f}mm",
        flush=True,
    )

    if args.no_usd:
        return

    np.savez_compressed(
        OUT_NPZ,
        cloth=arr_c,
        phase=np.asarray(saved_ph, dtype=np.int32),
        fn=np.asarray(saved_fn, dtype=np.float32),
        fps=np.asarray(saved_fps, dtype=np.float32),
        mean_fps=np.float32(mean_fps),
        total_time=np.float32(total_time),
        gam_names=np.asarray(list(gam_pts.keys())),
        gam_pts=np.stack(list(gam_pts.values()), axis=0).astype(np.float32),
    )
    export_pathtrace_usd(
        OUT_USDA,
        arr_c, faces.astype(np.int32),
        np.stack(saved_r_vis, axis=0), r_xhand.vis_packed_faces.astype(np.int32),
        np.stack(saved_l_vis, axis=0), l_xhand.vis_packed_faces.astype(np.int32),
        np.stack(saved_r_wr, axis=0), np.stack(saved_l_wr, axis=0),
        gam_pts, fps=30.0,
    )


if __name__ == "__main__":
    main()
