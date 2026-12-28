"""Stage 29 Controlled A/B Benchmark in 100% Pure NeDO:
Comparing three safety-domain truncation mechanisms under identical Pure NeDO physics & network:
  1. Iso-OGC       : Isotropic safety ball ||d_i|| <= gamma * d_min(i)
  2. Iso-DAT       : Original NeDO scalar ray truncation d_i = (min_j t_ij) * dx_i
  3. Aniso-PolyDAT : GPU lightweight polyhedral half-space projection P_i = {n_ij^T d <= gamma s_ij} cap B(0, R_broad)
                     with infeasible safety fallback & certified overflow pass.

Three benchmark scenes (all audited by exact_intersection_audit.py):
  Scene 1: Zero-friction tight-pinch high-speed tangential pull (exposes Tangential Locking / Artificial Sticking)
           - S1a: Single sheet, 0.6 mm pinch gap (0.3 mm per side), 2.0 m/s pull, mu=0
           - S1b: Single sheet, 0.3 mm tight pinch (0.15 mm per side), 3.0 m/s pull, mu=0
           - S1c: Double-layer cloth sandwich pinch (0.9 mm total gap -> 0.3 mm/gap), 2.0 m/s top-sheet pull, mu=0
  Scene 2: Fast-moving dressed human (kick 1x/1.5x/2x & sprint 5/10/20 m/s)
  Scene 3: Extreme cloth crumpling + release (filter_rings=1, 50x50 fine sheet & real 3D T-shirt TNLC_042)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from paths import NEDO_ROOT, WORK_ROOT
sys.path.insert(0, str(NEDO_ROOT))
sys.path.insert(0, str(WORK_ROOT))

from nedo import LearnedOptimizer, ModelBuilder, Solver, State
from nedo.collision.joint import JointBodyConfig
from nedo.config import Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint
from nedo.energy import StitchEnergy
from nedo.solver.joint_body import JointBody
from nedo.state import Control
from infer import load_plan_and_scene, reorder_scene, weld_scene_stitches, with_scene_constraints

from exact_intersection_audit import ExactIntersectionAuditor
from bench_fast_human_and_crumple import (
    SixWallCrumpler,
    TSHIRT_USD,
    WEIGHTS_PATH,
    edge_strain_stats,
    hash_buffer_stats,
    load_network,
    load_usd_garment,
    make_grid_cloth,
    make_subdivided_box,
)

OUT_DIR = WORK_ROOT / "outputs/polydat_ablation"
MODES = ("iso_ogc", "iso_dat", "aniso_polydat")


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


# ===========================================================================
# SCENE 1: Zero-Friction Tight-Pinch High-Speed Tangential Pull
# ===========================================================================

def _build_flat_grid(nx: int, ny: int, sx: float, sz: float, y0: float):
    xs = np.linspace(-sx * 0.5, sx * 0.5, nx, dtype=np.float32)
    zs = np.linspace(-sz * 0.5, sz * 0.5, ny, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    pts = np.stack([gx, np.full_like(gx, y0), gz], axis=-1).reshape(-1, 3)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = i * ny + (j + 1)
            d = (i + 1) * ny + (j + 1)
            if (i + j) % 2 == 0:
                faces.append([a, c, d])
                faces.append([a, d, b])
            else:
                faces.append([a, c, b])
                faces.append([b, c, d])
    return pts, np.asarray(faces, dtype=np.int64)


class DoublePinchPlates:
    """Two watertight subdivided parallel rigid plates that close to an exact vertical clearance `end_gap`
    and then hold stationary while the cloth is pulled tangentially along +X at high speed."""

    def __init__(
        self,
        *,
        x_min: float = -0.15,
        x_max: float = 0.08,
        sz: float = 0.34,
        thickness: float = 0.025,
        center_y: float = 0.15,
        start_gap: float = 0.006,
        end_gap: float = 0.0006,
        t_close: float = 0.12,
    ):
        sx = x_max - x_min
        self.cx = 0.5 * (x_min + x_max)
        self.cy = center_y
        self.thick = thickness
        self.start_gap = start_gap
        self.end_gap = end_gap
        self.t_close = t_close

        v0, f0 = make_subdivided_box(sx, thickness, sz)
        self.local_v = v0
        self.nv_plate = len(v0)
        self.body_faces = np.concatenate([f0, f0 + self.nv_plate], axis=0).astype(np.int64)

    def body_at(self, t: float) -> np.ndarray:
        s = _smoothstep(t / max(self.t_close, 1e-6))
        gap = self.start_gap + (self.end_gap - self.start_gap) * s
        ht = self.thick * 0.5
        bot = self.local_v + np.array([self.cx, self.cy - 0.5 * gap - ht, 0.0], dtype=np.float32)
        top = self.local_v + np.array([self.cx, self.cy + 0.5 * gap + ht, 0.0], dtype=np.float32)
        return np.concatenate([bot, top], axis=0)


def _measure_step_tangent_retention(joint_body: JointBody):
    """Wrap joint_body.joint.dat.project to passively accumulate per-iteration tangential (XZ) displacement
    retention on clipped cloth vertices without altering physics."""
    dat = joint_body.joint.dat
    nv = joint_body.joint.nv
    orig_project = dat.project
    stats = {"tan_in_sum": 0.0, "tan_out_sum": 0.0, "clipped_samples": 0, "total_calls": 0}

    def wrapped_project(snapshot, proposed, current, **kwargs):
        res = orig_project(snapshot, proposed, current, **kwargs)
        # Only measure cloth-side projections (when cloth actually proposes motion)
        d_in = proposed[:nv] - current[:nv]
        d_out = res.positions[:nv] - current[:nv]
        diff = (d_in - d_out).norm(dim=-1)
        in_norm = d_in.norm(dim=-1)
        clipped = (diff > 1e-7) & (in_norm > 1e-6)
        if clipped.any():
            tan_in = d_in[clipped][:, [0, 2]].norm(dim=-1)
            tan_out = d_out[clipped][:, [0, 2]].norm(dim=-1)
            stats["tan_in_sum"] += float(tan_in.sum().item())
            stats["tan_out_sum"] += float(tan_out.sum().item())
            stats["clipped_samples"] += int(clipped.sum().item())
        stats["total_calls"] += 1
        return res

    dat.project = wrapped_project
    return stats


def run_scene1_pinch_pull(
    case_id: str,
    mode: str,
    network: LearnedOptimizer,
    *,
    double_layer: bool = False,
    end_gap: float = 0.0004,
    contact_radius: float = 0.00022,
    gravity_n: float = 60.0,
    v_pull: float = 2.5,
    pull_dist: float = 0.26,
    t_close: float = 0.03,
    init_mode: str = "gravity",
    dt: float = 1.0 / 300.0,
    iterations: int = 20,
    audit_every: int = 4,
    snapshot_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda")
    cy = 0.15
    sx, sz = 0.24, 0.20

    if not double_layer:
        nx, ny = 21, 17
        pts, faces = _build_flat_grid(nx, ny, sx, sz, cy)
        pin_mask = np.zeros(len(pts), dtype=bool)
        pull_ids = np.where(pts[:, 0] > (sx * 0.5 - 1e-4))[0]
        pin_mask[pull_ids] = True
        pinched_free_mask = (~pin_mask) & (pts[:, 0] <= 0.07)
    else:
        nx, ny = 19, 15
        init_sep = 0.0003
        pts_bot, faces_bot = _build_flat_grid(nx, ny, sx, sz, cy - 0.5 * init_sep)
        pts_top, faces_top = _build_flat_grid(nx, ny, sx, sz, cy + 0.5 * init_sep)
        n_one = len(pts_bot)
        pts = np.concatenate([pts_bot, pts_top], axis=0)
        faces = np.concatenate([faces_bot, faces_top + n_one], axis=0)
        pin_mask = np.zeros(len(pts), dtype=bool)
        anchor_ids = np.where(pts_bot[:, 0] < (-sx * 0.5 + 1e-4))[0]
        pull_ids = n_one + np.where(pts_top[:, 0] > (sx * 0.5 - 1e-4))[0]
        pin_mask[anchor_ids] = True
        pin_mask[pull_ids] = True
        pinched_free_mask = np.zeros(len(pts), dtype=bool)
        pinched_free_mask[n_one:] = True
        pinched_free_mask[pull_ids] = False
        pinched_free_mask &= (pts[:, 0] <= 0.07)

    plates = DoublePinchPlates(
        x_min=-0.15,
        x_max=0.075,
        sz=0.30,
        center_y=cy,
        start_gap=end_gap + 0.0004,
        end_gap=end_gap,
        t_close=t_close,
    )

    rest_t = torch.as_tensor(pts, dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(faces, dtype=torch.long, device=device)
    pin_mask_t = torch.as_tensor(pin_mask, dtype=torch.bool, device=device)
    body_faces_t = torch.as_tensor(plates.body_faces, dtype=torch.long, device=device)

    # STRICT ZERO FRICTION: mu_body = 0, mu_cloth = 0!
    mat = Material(
        density=0.2,
        tri_ke=25.0,
        tri_ka=40.0,
        edge_ke=1.5e-3,
        friction=0.0,
        cloth_friction=0.0,
    )
    phys = PhysicsConfig(
        dt=dt,
        gravity=gravity_n,
        body_contact_radius=contact_radius,
        body_contact_stiffness=600.0,
        cloth_contact_radius=contact_radius,
        cloth_contact_stiffness=600.0,
        friction_eps=0.01,
    )
    scfg = SolverConfig(
        iterations=iterations,
        cuda_graph=False,
        reuse_contacts=True,
        dat=True,
        dat_mode=mode,
        query_radius=0.02,
        dat_gamma=0.85,
        initialization=init_mode,
        filter_rings=1,
        vt_buffer_size=None,
        ee_buffer_size=None,
    )

    model = ModelBuilder(rest_t, faces_t, pinned=pin_mask_t).build(mat, phys, filter_rings=1)
    solver = Solver(model, network, body_faces_t, config=scfg, prescribe_pins=False)

    prev_body = torch.as_tensor(plates.body_at(0.0), dtype=torch.float32, device=device)
    jb_cfg = JointBodyConfig(
        refresh_interval=None,
        pair_contact_stiffness=600.0,
        pair_contact_radius=contact_radius,
        non_tearing=True,
        body_strain_limit=0.0,
        dat_mode=mode,
    )
    joint_body = JointBody(solver, prev_body, body_faces_t, jb_cfg)
    tan_stats = _measure_step_tangent_retention(joint_body)

    state = State(rest_t.clone(), torch.zeros_like(rest_t))
    auditor = ExactIntersectionAuditor(faces_t, body_faces_t)

    t_ramp = 0.025
    t_pull_dur = (pull_dist - 0.5 * v_pull * t_ramp) / v_pull + t_ramp
    total_s = t_close + t_pull_dur + 0.02
    steps = int(round(total_s / dt))
    mid_step = int(round((t_close + 0.5 * t_pull_dur) / dt))

    pin_indices_np = solver.pin_indices.cpu().numpy()
    pin_is_pull = np.isin(pin_indices_np, pull_ids)
    pin_init = rest_t[solver.pin_indices].clone()
    pull_mask_pin = torch.as_tensor(pin_is_pull, dtype=torch.bool, device=device)
    init_free_x = float(pts[pinched_free_mask, 0].mean())

    def pull_dx_at(t: float) -> float:
        if t <= t_close:
            return 0.0
        tp = t - t_close
        if tp <= t_ramp:
            dx = 0.5 * (v_pull / t_ramp) * (tp ** 2)
        else:
            dx = 0.5 * v_pull * t_ramp + v_pull * (tp - t_ramp)
        return min(dx, pull_dist)

    history = []
    max_self_non_adj = 0
    max_self_sh1 = 0
    max_body_tri = 0
    max_inside_v = 0
    max_edge_strain = 1.0
    max_bad_edge = 0.0
    max_body_lag_mm = 0.0
    snap_mid = None
    snap_final = None
    nan_detected = False

    t_start = time.perf_counter()
    for frame in range(1, steps + 1):
        t = frame * dt
        target_body = torch.as_tensor(plates.body_at(t), dtype=torch.float32, device=device)
        dx_pull = pull_dx_at(t)
        pin_targets = pin_init.clone()
        pin_targets[pull_mask_pin, 0] += dx_pull
        ctrl = Control(prev_body, target_body, pin_targets, None)

        with torch.no_grad():
            joint_body.step(state, ctrl, compute_energy=False)
            actual_body = joint_body.positions
        prev_body = target_body

        if not torch.isfinite(state.positions).all():
            nan_detected = True
            print(f"[{case_id}_{mode}] NaN at frame {frame}!", flush=True)
            break

        if frame % audit_every == 0 or frame in (mid_step, steps):
            rs = auditor.audit_self(state.positions)
            rb = auditor.audit_body(state.positions, actual_body, check_parity=True)
            emax, ebad = edge_strain_stats(state.positions, model)
            lag_mm = float((actual_body - target_body).norm(dim=-1).max().item() * 1000.0)
            p_np = state.positions.cpu().numpy()
            dx_free = float(p_np[pinched_free_mask, 0].mean() - init_free_x)
            retain = (dx_free / dx_pull) if dx_pull > 1e-4 else 1.0
            slide_lag_mm = (dx_pull - dx_free) * 1000.0
            b_np = actual_body.cpu().numpy()
            actual_gap_mm = float((b_np[plates.nv_plate:, 1].min() - b_np[:plates.nv_plate, 1].max()) * 1000.0)

            max_self_non_adj = max(max_self_non_adj, rs["non_adj_pairs"])
            max_self_sh1 = max(max_self_sh1, rs["shared_vert_pairs"])
            max_body_tri = max(max_body_tri, rb["cloth_body_tri_pairs"])
            max_inside_v = max(max_inside_v, rb["inside_verts"])
            max_edge_strain = max(max_edge_strain, emax)
            max_bad_edge = max(max_bad_edge, ebad)
            max_body_lag_mm = max(max_body_lag_mm, lag_mm)

            history.append({
                "frame": frame,
                "t": round(t, 4),
                "dx_pull_mm": round(dx_pull * 1000.0, 2),
                "dx_free_mm": round(dx_free * 1000.0, 2),
                "slide_retention": round(retain, 4),
                "slide_lag_mm": round(slide_lag_mm, 2),
                "actual_gap_mm": round(actual_gap_mm, 3),
                "self_non_adj": rs["non_adj_pairs"],
                "self_sh1": rs["shared_vert_pairs"],
                "body_tri": rb["cloth_body_tri_pairs"],
                "inside_verts": rb["inside_verts"],
                "edge_max": round(emax, 3),
                "bad_edge": round(ebad, 5),
            })

            if snapshot_dir is not None and frame == mid_step:
                snap_mid = {
                    "frame": frame, "t": t, "dx_pull": dx_pull, "dx_free": dx_free,
                    "cloth_verts": p_np, "cloth_faces": faces,
                    "body_verts": b_np, "body_faces": plates.body_faces,
                    "self_face_flag": rs["face_flag"], "body_face_flag": rb["cloth_face_flag"],
                }
            if snapshot_dir is not None and frame == steps:
                snap_final = {
                    "frame": frame, "t": t, "dx_pull": dx_pull, "dx_free": dx_free,
                    "cloth_verts": p_np, "cloth_faces": faces,
                    "body_verts": b_np, "body_faces": plates.body_faces,
                    "self_face_flag": rs["face_flag"], "body_face_flag": rb["cloth_face_flag"],
                }

    elapsed = time.perf_counter() - t_start
    fps = state.frame / max(elapsed, 1e-6)
    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        if snap_mid is not None:
            np.savez_compressed(snapshot_dir / f"{case_id}_{mode}_mid.npz", **snap_mid)
        if snap_final is not None:
            np.savez_compressed(snapshot_dir / f"{case_id}_{mode}_final.npz", **snap_final)

    fin = history[-1] if history else {}
    mid_row = min(history, key=lambda r: abs(r["frame"] - mid_step)) if history else {}
    iter_tan_ret = tan_stats["tan_out_sum"] / max(tan_stats["tan_in_sum"], 1e-12) if tan_stats["tan_in_sum"] > 0 else 1.0
    poly_st = joint_body.joint.dat.get_poly_stats()

    summary = {
        "case": case_id,
        "kind": "pinch_pull",
        "mode": mode,
        "double_layer": double_layer,
        "end_gap_mm": round(end_gap * 1000.0, 2),
        "v_pull_ms": v_pull,
        "steps": state.frame,
        "mid_dx_pull_mm": mid_row.get("dx_pull_mm", 0.0),
        "mid_dx_free_mm": mid_row.get("dx_free_mm", 0.0),
        "mid_slide_retention": mid_row.get("slide_retention", 0.0),
        "final_dx_pull_mm": fin.get("dx_pull_mm", 0.0),
        "final_dx_free_mm": fin.get("dx_free_mm", 0.0),
        "final_slide_retention": fin.get("slide_retention", 0.0),
        "final_slide_lag_mm": fin.get("slide_lag_mm", 0.0),
        "iter_tangent_retention": round(iter_tan_ret, 4),
        "clipped_samples": tan_stats["clipped_samples"],
        "max_self_non_adj": max_self_non_adj,
        "max_self_sh1": max_self_sh1,
        "max_body_tri": max_body_tri,
        "max_inside_verts": max_inside_v,
        "max_edge_strain": round(max_edge_strain, 3),
        "max_bad_edge": round(max_bad_edge, 5),
        "max_body_lag_mm": round(max_body_lag_mm, 3),
        "poly_stats": poly_st,
        "nan": nan_detected,
        "fps": round(fps, 1),
        "elapsed_s": round(elapsed, 1),
        "history": history,
    }
    print(
        f"[SCENE 1] {case_id:18s} | {mode:13s} | "
        f"Free={summary['final_dx_free_mm']:6.1f}/{summary['final_dx_pull_mm']:5.1f}mm "
        f"(Ret={summary['final_slide_retention']*100:5.1f}%, Mid={summary['mid_slide_retention']*100:5.1f}%, "
        f"IterTan={summary['iter_tangent_retention']*100:5.1f}%) | "
        f"Str={summary['max_edge_strain']:5.2f}x | Self={summary['max_self_non_adj']}/{summary['max_self_sh1']} "
        f"Body={summary['max_body_tri']} InV={summary['max_inside_verts']} | FPS={summary['fps']:5.1f}",
        flush=True,
    )
    return summary


def run_scene1_pressed_glide(
    case_id: str,
    mode: str,
    network: LearnedOptimizer,
    *,
    v0: float = 2.0,
    gravity_n: float = 50.0,
    gap0: float = 0.00015,
    contact_radius: float = 0.0002,
    duration_s: float = 0.16,
    dt: float = 1.0 / 300.0,
    iterations: int = 20,
    query_radius: float = 0.02,
    audit_every: int = 3,
    snapshot_dir: Path | None = None,
) -> dict:
    """Newton's 1st Law frictionless pressed high-speed glide test (mu=0):
    Exact analytical solution: v_x(t) == v0, artificial friction mu_art == 0.0."""
    device = torch.device("cuda")
    bv, bf = make_subdivided_box(1.60, 0.03, 0.40)
    bv[:, 1] -= 0.015
    bv[:, 0] += 0.55
    pts, faces = _build_flat_grid(15, 15, 0.16, 0.16, gap0)

    rest_t = torch.as_tensor(pts, dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(faces, dtype=torch.long, device=device)
    bv_t = torch.as_tensor(bv, dtype=torch.float32, device=device)
    bf_t = torch.as_tensor(bf, dtype=torch.long, device=device)

    mat = Material(density=0.2, tri_ke=20.0, tri_ka=35.0, edge_ke=1.5e-3, friction=0.0, cloth_friction=0.0)
    phys = PhysicsConfig(
        dt=dt, gravity=gravity_n,
        body_contact_radius=contact_radius, body_contact_stiffness=400.0,
        cloth_contact_radius=0.0005, cloth_contact_stiffness=500.0, friction_eps=0.01,
    )
    scfg = SolverConfig(
        iterations=iterations, cuda_graph=False, reuse_contacts=True,
        dat=True, dat_mode=mode, query_radius=query_radius, dat_gamma=0.85,
        initialization="gravity", filter_rings=1, vt_buffer_size=None, ee_buffer_size=None,
    )
    model = ModelBuilder(rest_t, faces_t).build(mat, phys, filter_rings=1)
    solver = Solver(model, network, bf_t, config=scfg)
    jb_cfg = JointBodyConfig(
        refresh_interval=None, pair_contact_stiffness=400.0, pair_contact_radius=contact_radius,
        non_tearing=True, body_strain_limit=0.0, dat_mode=mode,
    )
    joint_body = JointBody(solver, bv_t.clone(), bf_t, jb_cfg)
    tan_stats = _measure_step_tangent_retention(joint_body)

    vel0 = torch.zeros_like(rest_t)
    vel0[:, 0] = v0
    state = State(rest_t.clone(), vel0)
    auditor = ExactIntersectionAuditor(faces_t, bf_t)

    steps = int(round(duration_s / dt))
    init_x = float(pts[:, 0].mean())
    history = []
    max_self_non_adj = 0
    max_self_sh1 = 0
    max_body_tri = 0
    max_inside_v = 0
    max_edge_strain = 1.0
    snap_final = None

    t_start = time.perf_counter()
    for frame in range(1, steps + 1):
        t = frame * dt
        with torch.no_grad():
            joint_body.step(state, Control(bv_t, bv_t, None, None), compute_energy=False)
        if frame % audit_every == 0 or frame == steps:
            rs = auditor.audit_self(state.positions)
            rb = auditor.audit_body(state.positions, joint_body.positions, check_parity=True)
            emax, _ = edge_strain_stats(state.positions, model)
            p_np = state.positions.cpu().numpy()
            dx_mm = float((p_np[:, 0].mean() - init_x) * 1000.0)
            dx_ideal_mm = v0 * t * 1000.0
            vx = float(state.velocity[:, 0].mean().item())
            mu_art = max(0.0, v0 - vx) / max(gravity_n * t, 1e-6)

            max_self_non_adj = max(max_self_non_adj, rs["non_adj_pairs"])
            max_self_sh1 = max(max_self_sh1, rs["shared_vert_pairs"])
            max_body_tri = max(max_body_tri, rb["cloth_body_tri_pairs"])
            max_inside_v = max(max_inside_v, rb["inside_verts"])
            max_edge_strain = max(max_edge_strain, emax)

            history.append({
                "frame": frame, "t": round(t, 4),
                "dx_pull_mm": round(dx_ideal_mm, 2),
                "dx_free_mm": round(dx_mm, 2),
                "slide_retention": round(dx_mm / max(dx_ideal_mm, 1e-6), 4),
                "vx_ms": round(vx, 3),
                "vel_retention": round(max(0.0, vx) / v0, 4),
                "mu_art": round(mu_art, 4),
                "self_non_adj": rs["non_adj_pairs"],
                "self_sh1": rs["shared_vert_pairs"],
                "body_tri": rb["cloth_body_tri_pairs"],
                "inside_verts": rb["inside_verts"],
                "edge_max": round(emax, 3),
            })
            if snapshot_dir is not None and frame == steps:
                snap_final = {
                    "frame": frame, "t": t, "dx_ideal": dx_ideal_mm * 1e-3, "dx_free": dx_mm * 1e-3,
                    "cloth_verts": p_np, "cloth_faces": faces,
                    "body_verts": joint_body.positions.cpu().numpy(), "body_faces": bf,
                    "self_face_flag": rs["face_flag"], "body_face_flag": rb["cloth_face_flag"],
                }

    elapsed = time.perf_counter() - t_start
    fps = state.frame / max(elapsed, 1e-6)
    if snapshot_dir is not None and snap_final is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(snapshot_dir / f"{case_id}_{mode}_final.npz", **snap_final)

    fin = history[-1] if history else {}
    iter_tan_ret = tan_stats["tan_out_sum"] / max(tan_stats["tan_in_sum"], 1e-12) if tan_stats["tan_in_sum"] > 0 else 1.0
    summary = {
        "case": case_id,
        "kind": "pressed_glide",
        "mode": mode,
        "v0_ms": v0,
        "gravity_n": gravity_n,
        "steps": state.frame,
        "final_dx_pull_mm": fin.get("dx_pull_mm", 0.0),
        "final_dx_free_mm": fin.get("dx_free_mm", 0.0),
        "final_slide_retention": fin.get("slide_retention", 0.0),
        "final_vx_ms": fin.get("vx_ms", 0.0),
        "final_vel_retention": fin.get("vel_retention", 0.0),
        "mu_artificial": fin.get("mu_art", 0.0),
        "iter_tangent_retention": round(iter_tan_ret, 4),
        "max_self_non_adj": max_self_non_adj,
        "max_self_sh1": max_self_sh1,
        "max_body_tri": max_body_tri,
        "max_inside_verts": max_inside_v,
        "max_edge_strain": round(max_edge_strain, 3),
        "poly_stats": joint_body.joint.dat.get_poly_stats(),
        "fps": round(fps, 1),
        "elapsed_s": round(elapsed, 1),
        "history": history,
    }
    print(
        f"[SCENE 1] {case_id:18s} | {mode:13s} | "
        f"Glide={summary['final_dx_free_mm']:6.1f}/{summary['final_dx_pull_mm']:5.1f}mm "
        f"({summary['final_slide_retention']*100:5.1f}%) | vx={summary['final_vx_ms']:4.2f}/{v0:.1f}m/s | "
        f"mu_art={summary['mu_artificial']:.4f} | IterTan={summary['iter_tangent_retention']*100:5.1f}% | "
        f"Self={summary['max_self_non_adj']}/{summary['max_self_sh1']} Body={summary['max_body_tri']} InV={summary['max_inside_verts']} | FPS={summary['fps']:5.1f}",
        flush=True,
    )
    return summary


def run_scene1_capstan(
    case_id: str,
    mode: str,
    network: LearnedOptimizer,
    *,
    radius_m: float = 0.06,
    gap0: float = 0.0003,
    v_pull: float = 2.0,
    duration_s: float = 0.16,
    dt: float = 1.0 / 300.0,
    iterations: int = 20,
    audit_every: int = 4,
    snapshot_dir: Path | None = None,
) -> dict:
    """Frictionless tight Capstan wrap around a smooth rigid cylinder (162 deg wrap, mu=0).
    Curvature induces continuous centripetal normal pressure T/R while pulling rapidly."""
    import trimesh

    device = torch.device("cuda")
    cyl = trimesh.creation.cylinder(radius=radius_m, height=0.34, sections=48)
    bv = np.asarray(cyl.vertices, dtype=np.float32)
    bf = np.asarray(cyl.faces, dtype=np.int64)
    while True:
        e0 = np.linalg.norm(bv[bf[:, 1]] - bv[bf[:, 0]], axis=-1).max()
        e1 = np.linalg.norm(bv[bf[:, 2]] - bv[bf[:, 1]], axis=-1).max()
        e2 = np.linalg.norm(bv[bf[:, 0]] - bv[bf[:, 2]], axis=-1).max()
        if max(e0, e1, e2) <= 0.06:
            break
        cyl = cyl.subdivide()
        bv = np.asarray(cyl.vertices, dtype=np.float32)
        bf = np.asarray(cyl.faces, dtype=np.int64)

    n_s, n_z = 36, 13
    r_c = radius_m + gap0
    thetas = np.linspace(math.pi * 0.95, math.pi * 0.05, n_s, dtype=np.float32)
    zs = np.linspace(-0.10, 0.10, n_z, dtype=np.float32)
    pts = np.zeros((n_s, n_z, 3), dtype=np.float32)
    for i, th in enumerate(thetas):
        pts[i, :, 0] = r_c * math.cos(th)
        pts[i, :, 1] = r_c * math.sin(th)
        pts[i, :, 2] = zs
    s_coords = np.linspace(0.0, r_c * (math.pi * 0.90), n_s, dtype=np.float32)
    rest_np = np.zeros_like(pts)
    for i, sc in enumerate(s_coords):
        rest_np[i, :, 0] = sc
        rest_np[i, :, 2] = zs
    pts_flat = pts.reshape(-1, 3)
    rest_flat = rest_np.reshape(-1, 3)
    faces = []
    for i in range(n_s - 1):
        for j in range(n_z - 1):
            a, b = i * n_z + j, (i + 1) * n_z + j
            c, d = i * n_z + j + 1, (i + 1) * n_z + j + 1
            faces.extend([[a, c, d], [a, d, b]])
    faces_np = np.asarray(faces, dtype=np.int64)
    pin_mask = np.zeros(len(pts_flat), dtype=bool)
    pull_ids = np.arange((n_s - 1) * n_z, n_s * n_z)
    pin_mask[pull_ids] = True
    free_mask = ~pin_mask
    tail_ids = np.arange(0, n_z)

    rest_t = torch.as_tensor(rest_flat, dtype=torch.float32, device=device)
    init_t = torch.as_tensor(pts_flat, dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(faces_np, dtype=torch.long, device=device)
    pin_t = torch.as_tensor(pin_mask, dtype=torch.bool, device=device)
    bv_t = torch.as_tensor(bv, dtype=torch.float32, device=device)
    bf_t = torch.as_tensor(bf, dtype=torch.long, device=device)

    mat = Material(density=0.2, tri_ke=25.0, tri_ka=40.0, edge_ke=1.5e-3, friction=0.0, cloth_friction=0.0)
    phys = PhysicsConfig(
        dt=dt, gravity=9.81,
        body_contact_radius=0.00025, body_contact_stiffness=800.0,
        cloth_contact_radius=0.0005, cloth_contact_stiffness=800.0, friction_eps=0.01,
    )
    scfg = SolverConfig(
        iterations=iterations, cuda_graph=False, reuse_contacts=True,
        dat=True, dat_mode=mode, query_radius=0.015, dat_gamma=0.85,
        initialization="adaptive", filter_rings=1, vt_buffer_size=None, ee_buffer_size=None,
    )
    model = ModelBuilder(rest_t, faces_t, pinned=pin_t).build(mat, phys, filter_rings=1)
    solver = Solver(model, network, bf_t, config=scfg)
    jb_cfg = JointBodyConfig(
        refresh_interval=None, pair_contact_stiffness=800.0, pair_contact_radius=0.00025,
        non_tearing=True, body_strain_limit=0.0, dat_mode=mode,
    )
    joint_body = JointBody(solver, bv_t.clone(), bf_t, jb_cfg)
    tan_stats = _measure_step_tangent_retention(joint_body)

    state = State(init_t.clone(), torch.zeros_like(init_t))
    auditor = ExactIntersectionAuditor(faces_t, bf_t)
    pin_init = init_t[solver.pin_indices].clone()
    steps = int(round(duration_s / dt))
    mid_step = steps // 2

    history = []
    max_self_non_adj = 0
    max_self_sh1 = 0
    max_body_tri = 0
    max_inside_v = 0
    max_edge_strain = 1.0
    snap_mid = None
    snap_final = None

    t_start = time.perf_counter()
    for frame in range(1, steps + 1):
        t = frame * dt
        dy = v_pull * t
        pt = pin_init.clone()
        pt[:, 1] -= dy
        with torch.no_grad():
            joint_body.step(state, Control(bv_t, bv_t, pt, None), compute_energy=False)
        if frame % audit_every == 0 or frame in (mid_step, steps):
            rs = auditor.audit_self(state.positions)
            rb = auditor.audit_body(state.positions, joint_body.positions, check_parity=True)
            emax, _ = edge_strain_stats(state.positions, model)
            p_np = state.positions.cpu().numpy()
            mean_free_mm = float(np.linalg.norm(p_np[free_mask] - pts_flat[free_mask], axis=-1).mean() * 1000.0)
            tail_mm = float(np.linalg.norm(p_np[tail_ids] - pts_flat[tail_ids], axis=-1).mean() * 1000.0)
            pull_mm = dy * 1000.0

            max_self_non_adj = max(max_self_non_adj, rs["non_adj_pairs"])
            max_self_sh1 = max(max_self_sh1, rs["shared_vert_pairs"])
            max_body_tri = max(max_body_tri, rb["cloth_body_tri_pairs"])
            max_inside_v = max(max_inside_v, rb["inside_verts"])
            max_edge_strain = max(max_edge_strain, emax)

            history.append({
                "frame": frame, "t": round(t, 4),
                "dx_pull_mm": round(pull_mm, 2),
                "dx_free_mm": round(mean_free_mm, 2),
                "tail_mm": round(tail_mm, 2),
                "slide_retention": round(mean_free_mm / max(pull_mm, 1e-6), 4),
                "self_non_adj": rs["non_adj_pairs"],
                "self_sh1": rs["shared_vert_pairs"],
                "body_tri": rb["cloth_body_tri_pairs"],
                "inside_verts": rb["inside_verts"],
                "edge_max": round(emax, 3),
            })
            if snapshot_dir is not None and frame == mid_step:
                snap_mid = {
                    "frame": frame, "t": t, "pull_mm": pull_mm, "free_mm": mean_free_mm,
                    "cloth_verts": p_np, "cloth_faces": faces_np,
                    "body_verts": joint_body.positions.cpu().numpy(), "body_faces": bf,
                    "self_face_flag": rs["face_flag"], "body_face_flag": rb["cloth_face_flag"],
                }
            if snapshot_dir is not None and frame == steps:
                snap_final = {
                    "frame": frame, "t": t, "pull_mm": pull_mm, "free_mm": mean_free_mm,
                    "cloth_verts": p_np, "cloth_faces": faces_np,
                    "body_verts": joint_body.positions.cpu().numpy(), "body_faces": bf,
                    "self_face_flag": rs["face_flag"], "body_face_flag": rb["cloth_face_flag"],
                }

    elapsed = time.perf_counter() - t_start
    fps = state.frame / max(elapsed, 1e-6)
    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        if snap_mid is not None:
            np.savez_compressed(snapshot_dir / f"{case_id}_{mode}_mid.npz", **snap_mid)
        if snap_final is not None:
            np.savez_compressed(snapshot_dir / f"{case_id}_{mode}_final.npz", **snap_final)

    fin = history[-1] if history else {}
    summary = {
        "case": case_id,
        "kind": "capstan",
        "mode": mode,
        "v_pull_ms": v_pull,
        "steps": state.frame,
        "final_dx_pull_mm": fin.get("dx_pull_mm", 0.0),
        "final_dx_free_mm": fin.get("dx_free_mm", 0.0),
        "final_tail_mm": fin.get("tail_mm", 0.0),
        "final_slide_retention": fin.get("slide_retention", 0.0),
        "max_self_non_adj": max_self_non_adj,
        "max_self_sh1": max_self_sh1,
        "max_body_tri": max_body_tri,
        "max_inside_verts": max_inside_v,
        "max_edge_strain": round(max_edge_strain, 3),
        "poly_stats": joint_body.joint.dat.get_poly_stats(),
        "fps": round(fps, 1),
        "elapsed_s": round(elapsed, 1),
        "history": history,
    }
    print(
        f"[SCENE 1] {case_id:18s} | {mode:13s} | "
        f"Free={summary['final_dx_free_mm']:6.1f}/{summary['final_dx_pull_mm']:5.1f}mm "
        f"(Ret={summary['final_slide_retention']*100:5.1f}%, Tail={summary['final_tail_mm']:5.1f}mm) | "
        f"Str={summary['max_edge_strain']:5.2f}x | Self={summary['max_self_non_adj']}/{summary['max_self_sh1']} "
        f"Body={summary['max_body_tri']} InV={summary['max_inside_verts']} | FPS={summary['fps']:5.1f}",
        flush=True,
    )
    return summary


# ===========================================================================
# SCENE 2: Fast-Moving Dressed Human (kick 1x/1.5x/2x & sprint 5/10/20 m/s)
# ===========================================================================

def run_scene2_case(
    case_id: str,
    mode: str,
    config_yaml: Path,
    network: LearnedOptimizer,
    *,
    speed_scale: float = 1.0,
    sprint_vmax: float = 0.0,
    duration_s: float | None = None,
    non_tearing: bool = True,
    comoving_frame: bool = True,
    max_local_body_step: float = 0.008,
    max_substeps: int = 8,
    body_strain_limit: float = 0.15,
    filter_rings_override: int | None = None,
    include_hands: bool = False,
    weld_stitches: bool = True,
    audit_every: int = 30,
    snapshot_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda")
    plan, config, scene = load_plan_and_scene(config_yaml, device)
    fr = filter_rings_override if filter_rings_override is not None else config.solver.filter_rings
    config = replace(config, solver=replace(config.solver, dat_mode=mode, filter_rings=fr))

    if weld_stitches and scene.stitch_indices.numel():
        weld_scene_stitches(scene)

    orig_faces = scene.faces
    perm, inv_perm = reorder_scene(scene)
    if (not include_hands) and plan.get("exclude_hand_contact") and scene.body_faces_without_hands is not None:
        collision_faces = scene.body_faces_without_hands
    else:
        collision_faces = scene.body_faces

    model = ModelBuilder(
        scene.rest,
        scene.faces,
        pinned=scene.pin_mask,
        stitches=(scene.stitch_indices, scene.stitch_ratios),
        rest_triangles=getattr(scene, "rest_triangles", None),
    ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)

    solver = Solver(
        model,
        network,
        collision_faces,
        config=config.solver,
        prescribe_pins=scene.prescribe_before_step,
    )
    solver.energy = with_scene_constraints(solver.energy, scene, plan)
    has_att = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0

    def body_at_modified(t_sim: float) -> torch.Tensor:
        t_seq = min(t_sim * speed_scale, float(scene.times[-1]))
        b = scene.body_at(t_seq)
        if sprint_vmax > 0.0:
            t1, t2, t3 = 0.45, 0.95, 1.05
            if t_sim <= t1:
                dx = 0.5 * (sprint_vmax / t1) * (t_sim ** 2)
            elif t_sim <= t2:
                dx = 0.5 * sprint_vmax * t1 + sprint_vmax * (t_sim - t1)
            elif t_sim <= t3:
                dt_b = t_sim - t2
                tb = t3 - t2
                dx = (
                    0.5 * sprint_vmax * t1
                    + sprint_vmax * (t2 - t1)
                    + sprint_vmax * dt_b
                    - 0.5 * (sprint_vmax / tb) * (dt_b ** 2)
                )
            else:
                dx = 0.5 * sprint_vmax * t1 + sprint_vmax * (t2 - t1) + 0.5 * sprint_vmax * (t3 - t2)
            b = b.clone()
            b[:, 0] += dx
        return b

    previous_body = body_at_modified(0.0)
    jb_cfg_dict = dict(plan.get("body_motion") or {})
    if not jb_cfg_dict:
        jb_cfg_dict = {"refresh_interval": None, "pair_contact_stiffness": 1000.0, "pair_contact_radius": 0.002}
    jb_cfg = JointBodyConfig(
        **jb_cfg_dict,
        non_tearing=non_tearing,
        comoving_frame=comoving_frame,
        body_strain_limit=body_strain_limit,
        max_local_body_step=max_local_body_step,
        max_substeps=max_substeps,
        dat_mode=mode,
    )
    joint_body = JointBody(
        solver,
        previous_body,
        collision_faces,
        jb_cfg,
        scene.targets if has_att else None,
    )

    # Track body mesh distortion (max edge stretch relative to target body) to audit zero-spike non-tearing
    body_edges_i32 = joint_body.joint._body_edges_i32.long()

    dt = config.physics.dt
    max_t = float(scene.times[-1] - scene.times[0]) / speed_scale
    if duration_s is not None:
        max_t = min(max_t, duration_s)
    steps = int(math.floor(max_t / dt + 1e-7))

    state = State(scene.positions.clone(), scene.velocity.clone())
    auditor = ExactIntersectionAuditor(orig_faces, collision_faces)

    def to_orig(pos: torch.Tensor) -> torch.Tensor:
        return pos[inv_perm] if inv_perm is not None else pos

    s0 = auditor.audit_self(to_orig(state.positions))
    b0 = auditor.audit_body(to_orig(state.positions), previous_body, check_parity=True)

    history = []
    worst_snap = None
    worst_score = -1
    t_start = time.perf_counter()
    nan_detected = False

    max_body_v = 0.0
    max_body_lag_mm = 0.0
    max_body_edge_strain = 1.0
    max_self_non_adj = s0["non_adj_pairs"]
    max_self_sh1 = s0["shared_vert_pairs"]
    max_body_tri = b0["cloth_body_tri_pairs"]
    max_inside_v = b0["inside_verts"]
    max_inside_mm = b0["max_inside_depth_mm"]
    max_edge_strain = 1.0
    max_bad_edge = 0.0

    for frame in range(1, steps + 1):
        t = frame * dt
        target_body = body_at_modified(t)
        step_v = float((target_body - previous_body).norm(dim=-1).max().item() / dt)
        if step_v > max_body_v:
            max_body_v = step_v

        pins = scene.pins_at(min(t * speed_scale, float(scene.times[-1]))).to(device) if solver.has_pins else None
        ctrl = Control(previous_body, target_body, pins, None)

        with torch.no_grad():
            joint_body.step(state, ctrl, compute_energy=False)
            actual_body = joint_body.positions
        previous_body = target_body

        if not torch.isfinite(state.positions).all() or not torch.isfinite(actual_body).all():
            nan_detected = True
            print(f"[{case_id}_{mode}] NaN at frame {frame} (t={t:.3f}s)!", flush=True)
            break

        if frame % audit_every == 0 or frame == steps:
            orig_pos = to_orig(state.positions)
            rs = auditor.audit_self(orig_pos)
            rb = auditor.audit_body(orig_pos, actual_body, check_parity=True)
            lag_mm = float((actual_body - target_body).norm(dim=-1).max().item() * 1000.0)
            emax, ebad = edge_strain_stats(state.positions, model)
            # Body edge strain vs target_body
            if len(body_edges_i32) > 0:
                l_act = (actual_body[body_edges_i32[:, 0]] - actual_body[body_edges_i32[:, 1]]).norm(dim=-1)
                l_tgt = (target_body[body_edges_i32[:, 0]] - target_body[body_edges_i32[:, 1]]).norm(dim=-1).clamp_min(1e-6)
                b_strain = float((l_act / l_tgt).max().item())
            else:
                b_strain = 1.0

            max_body_lag_mm = max(max_body_lag_mm, lag_mm)
            max_body_edge_strain = max(max_body_edge_strain, b_strain)
            max_self_non_adj = max(max_self_non_adj, rs["non_adj_pairs"])
            max_self_sh1 = max(max_self_sh1, rs["shared_vert_pairs"])
            max_body_tri = max(max_body_tri, rb["cloth_body_tri_pairs"])
            max_inside_v = max(max_inside_v, rb["inside_verts"])
            max_inside_mm = max(max_inside_mm, rb["max_inside_depth_mm"])
            max_edge_strain = max(max_edge_strain, emax)
            max_bad_edge = max(max_bad_edge, ebad)

            history.append({
                "frame": frame,
                "t": round(t, 4),
                "body_v": round(step_v, 2),
                "self_non_adj": rs["non_adj_pairs"],
                "self_sh1": rs["shared_vert_pairs"],
                "body_tri": rb["cloth_body_tri_pairs"],
                "inside_verts": rb["inside_verts"],
                "inside_mm": round(rb["max_inside_depth_mm"], 2),
                "body_lag_mm": round(lag_mm, 2),
                "body_edge_strain": round(b_strain, 3),
                "edge_max": round(emax, 3),
                "bad_edge": round(ebad, 5),
            })

            score = rb["cloth_body_tri_pairs"] * 2 + rs["non_adj_pairs"] * 2 + int(lag_mm * 10) + int(emax * 100)
            if snapshot_dir is not None and score > worst_score:
                worst_score = score
                worst_snap = {
                    "frame": frame, "t": t,
                    "cloth_verts": orig_pos.cpu().numpy(),
                    "cloth_faces": orig_faces.cpu().numpy(),
                    "body_verts": actual_body.cpu().numpy(),
                    "target_body_verts": target_body.cpu().numpy(),
                    "body_faces": collision_faces.cpu().numpy(),
                    "self_face_flag": rs["face_flag"],
                    "body_face_flag": rb["cloth_face_flag"],
                }

    elapsed = time.perf_counter() - t_start
    fps = state.frame / max(elapsed, 1e-6)
    if snapshot_dir is not None and worst_snap is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(snapshot_dir / f"{case_id}_{mode}_worst.npz", **worst_snap)

    poly_st = joint_body.joint.dat.get_poly_stats()
    summary = {
        "case": case_id,
        "mode": mode,
        "speed_scale": speed_scale,
        "sprint_vmax": sprint_vmax,
        "steps": state.frame,
        "peak_body_v_ms": round(max_body_v, 2),
        "max_self_non_adj": max_self_non_adj,
        "max_self_sh1": max_self_sh1,
        "final_self_non_adj": history[-1]["self_non_adj"] if history else s0["non_adj_pairs"],
        "max_body_tri": max_body_tri,
        "final_body_tri": history[-1]["body_tri"] if history else b0["cloth_body_tri_pairs"],
        "max_inside_verts": max_inside_v,
        "max_inside_mm": round(max_inside_mm, 2),
        "max_body_lag_mm": round(max_body_lag_mm, 2),
        "final_body_lag_mm": history[-1]["body_lag_mm"] if history else 0.0,
        "max_body_edge_strain": round(max_body_edge_strain, 3),
        "max_edge_strain": round(max_edge_strain, 3),
        "max_bad_edge": round(max_bad_edge, 5),
        "poly_stats": poly_st,
        "nan": nan_detected,
        "fps": round(fps, 1),
        "elapsed_s": round(elapsed, 1),
        "history": history,
    }
    print(
        f"[SCENE 2] {case_id:16s} | {mode:13s} | v={summary['peak_body_v_ms']:4.1f}m/s | "
        f"Self={summary['max_self_non_adj']:4d}/{summary['max_self_sh1']:3d} | "
        f"BodyTri={summary['max_body_tri']:4d} InV={summary['max_inside_verts']:3d}({summary['max_inside_mm']:4.1f}mm) | "
        f"Lag={summary['max_body_lag_mm']:6.1f}mm BStr={summary['max_body_edge_strain']:.2f} | "
        f"ClothStr={summary['max_edge_strain']:5.2f}x | FPS={summary['fps']:4.1f}",
        flush=True,
    )
    return summary


# ===========================================================================
# SCENE 3: Extreme Cloth Crumpling + Release (filter_rings=1)
# ===========================================================================

def _radius_of_gyration_cm(pts_np: np.ndarray) -> float:
    c = pts_np.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((pts_np - c) ** 2, axis=-1))) * 100.0)


def run_scene3_case(
    case_id: str,
    mode: str,
    rest_np: np.ndarray,
    init_np: np.ndarray,
    faces_np: np.ndarray,
    crumpler: SixWallCrumpler,
    network: LearnedOptimizer,
    *,
    dt: float = 1.0 / 300.0,
    iterations: int = 25,
    total_s: float = 1.85,
    audit_every: int = 15,
    snapshot_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda")
    rest_t = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    init_t = torch.as_tensor(init_np, dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(faces_np, dtype=torch.long, device=device)
    body_faces_t = torch.as_tensor(crumpler.body_faces, dtype=torch.long, device=device)

    mat = Material(
        density=0.2,
        tri_ke=15.0,
        tri_ka=25.0,
        edge_ke=1.5e-3,
        friction=0.5,
        cloth_friction=0.45,
    )
    phys = PhysicsConfig(
        dt=dt,
        gravity=9.81,
        body_contact_radius=0.0025,
        body_contact_stiffness=1500.0,
        cloth_contact_radius=0.002,
        cloth_contact_stiffness=1500.0,
        friction_eps=0.01,
    )
    scfg = SolverConfig(
        iterations=iterations,
        cuda_graph=False,
        reuse_contacts=True,
        dat=True,
        dat_mode=mode,
        query_radius=0.015,
        dat_gamma=0.85,
        initialization="adaptive",
        filter_rings=1,
        vt_buffer_size=None,
        ee_buffer_size=None,
    )

    model = ModelBuilder(rest_t, faces_t).build(mat, phys, filter_rings=1)
    solver = Solver(model, network, body_faces_t, config=scfg)

    prev_body = torch.as_tensor(crumpler.body_at(0.0), dtype=torch.float32, device=device)
    # Non-tearing uniform wall advancement guarantees flat rigid walls across all 3 modes (fair comparison!)
    jb_cfg = JointBodyConfig(
        refresh_interval=None,
        pair_contact_stiffness=1500.0,
        pair_contact_radius=0.0025,
        non_tearing=True,
        body_strain_limit=0.0,
        dat_mode=mode,
    )
    joint_body = JointBody(solver, prev_body, body_faces_t, jb_cfg)

    state = State(init_t.clone(), torch.zeros_like(init_t))
    auditor = ExactIntersectionAuditor(faces_t, body_faces_t)
    s0 = auditor.audit_self(state.positions)
    b0 = auditor.audit_body(state.positions, prev_body, check_parity=False)
    rg_init = _radius_of_gyration_cm(init_np)

    steps = int(round(total_s / dt))
    hold_step = int(round(crumpler.t_hold / dt))
    retract_step = int(round(crumpler.t_retract / dt))
    history = []
    snap_hold = None
    snap_midrel = None
    snap_final = None
    midrel_step = int(round((crumpler.t_retract + 0.35) / dt))

    t_start = time.perf_counter()
    nan_detected = False

    max_self_non_adj = s0["non_adj_pairs"]
    max_self_sh1 = s0["shared_vert_pairs"]
    max_body_tri = b0["cloth_body_tri_pairs"]
    max_body_lag_mm = 0.0
    max_edge_strain = 1.0
    max_bad_edge = 0.0
    max_vt_row = 0
    max_ee_row = 0

    for frame in range(1, steps + 1):
        t = frame * dt
        target_body = torch.as_tensor(crumpler.body_at(t), dtype=torch.float32, device=device)
        ctrl = Control(prev_body, target_body, None, None)
        with torch.no_grad():
            joint_body.step(state, ctrl, compute_energy=False)
            actual_body = joint_body.positions
        prev_body = target_body

        if not torch.isfinite(state.positions).all():
            nan_detected = True
            print(f"[{case_id}_{mode}] NaN at frame {frame}!", flush=True)
            break

        if frame % audit_every == 0 or frame in (hold_step, retract_step, midrel_step, steps):
            rs = auditor.audit_self(state.positions)
            rb = auditor.audit_body(state.positions, actual_body, check_parity=False)
            lag_mm = float((actual_body - target_body).norm(dim=-1).max().item() * 1000.0)
            emax, ebad = edge_strain_stats(state.positions, model)
            hstats = hash_buffer_stats(joint_body.joint.detector)
            p_np = state.positions.cpu().numpy()
            bbox_cm = ((p_np.max(axis=0) - p_np.min(axis=0)) * 100.0).tolist()
            rg_cm = _radius_of_gyration_cm(p_np)
            xz_span_cm = float(math.sqrt(max(bbox_cm[0] * bbox_cm[2], 0.0)))

            max_self_non_adj = max(max_self_non_adj, rs["non_adj_pairs"])
            max_self_sh1 = max(max_self_sh1, rs["shared_vert_pairs"])
            max_body_tri = max(max_body_tri, rb["cloth_body_tri_pairs"])
            max_body_lag_mm = max(max_body_lag_mm, lag_mm)
            max_edge_strain = max(max_edge_strain, emax)
            max_bad_edge = max(max_bad_edge, ebad)
            max_vt_row = max(max_vt_row, hstats["vt_max_row"])
            max_ee_row = max(max_ee_row, hstats["ee_max_row"])

            history.append({
                "frame": frame,
                "t": round(t, 4),
                "self_non_adj": rs["non_adj_pairs"],
                "self_sh1": rs["shared_vert_pairs"],
                "body_tri": rb["cloth_body_tri_pairs"],
                "body_lag_mm": round(lag_mm, 2),
                "edge_max": round(emax, 3),
                "bad_edge": round(ebad, 5),
                "rg_cm": round(rg_cm, 3),
                "rg_ratio": round(rg_cm / max(rg_init, 1e-6), 4),
                "xz_span_cm": round(xz_span_cm, 2),
                "bbox_cm": [round(x, 2) for x in bbox_cm],
                "vt_max_row": hstats["vt_max_row"],
                "ee_max_row": hstats["ee_max_row"],
            })

            if snapshot_dir is not None and frame == hold_step:
                snap_hold = {
                    "frame": frame, "t": t, "rg_cm": rg_cm,
                    "cloth_verts": p_np, "cloth_faces": faces_np,
                    "body_verts": actual_body.cpu().numpy(), "body_faces": crumpler.body_faces,
                    "self_face_flag": rs["face_flag"], "body_face_flag": rb["cloth_face_flag"],
                }
            if snapshot_dir is not None and frame == midrel_step:
                snap_midrel = {
                    "frame": frame, "t": t, "rg_cm": rg_cm,
                    "cloth_verts": p_np, "cloth_faces": faces_np,
                    "body_verts": actual_body.cpu().numpy(), "body_faces": crumpler.body_faces,
                    "self_face_flag": rs["face_flag"], "body_face_flag": rb["cloth_face_flag"],
                }
            if snapshot_dir is not None and frame == steps:
                snap_final = {
                    "frame": frame, "t": t, "rg_cm": rg_cm,
                    "cloth_verts": p_np, "cloth_faces": faces_np,
                    "body_verts": actual_body.cpu().numpy(), "body_faces": crumpler.body_faces,
                    "self_face_flag": rs["face_flag"], "body_face_flag": rb["cloth_face_flag"],
                }

    elapsed = time.perf_counter() - t_start
    fps = state.frame / max(elapsed, 1e-6)
    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        for tag, snap in (("hold", snap_hold), ("midrel", snap_midrel), ("final", snap_final)):
            if snap is not None:
                np.savez_compressed(snapshot_dir / f"{case_id}_{mode}_{tag}.npz", **snap)

    hold_row = min(history, key=lambda r: abs(r["frame"] - hold_step)) if history else {}
    midrel_row = min(history, key=lambda r: abs(r["frame"] - midrel_step)) if history else {}
    fin_row = history[-1] if history else {}
    dt_rel = max(fin_row.get("t", total_s) - hold_row.get("t", crumpler.t_hold), 1e-6)
    unfold_gain_cm = fin_row.get("rg_cm", 0.0) - hold_row.get("rg_cm", 0.0)
    unfold_speed_cms = unfold_gain_cm / dt_rel
    poly_st = joint_body.joint.dat.get_poly_stats()

    summary = {
        "case": case_id,
        "mode": mode,
        "filter_rings": 1,
        "steps": state.frame,
        "rg_init_cm": round(rg_init, 3),
        "rg_hold_cm": hold_row.get("rg_cm", 0.0),
        "rg_midrel_cm": midrel_row.get("rg_cm", 0.0),
        "rg_final_cm": fin_row.get("rg_cm", 0.0),
        "rg_recovery_pct": round(fin_row.get("rg_ratio", 0.0) * 100.0, 2),
        "unfold_gain_cm": round(unfold_gain_cm, 3),
        "unfold_speed_cms": round(unfold_speed_cms, 3),
        "hold_bbox_cm": hold_row.get("bbox_cm", []),
        "final_bbox_cm": fin_row.get("bbox_cm", []),
        "max_self_non_adj": max_self_non_adj,
        "hold_self_non_adj": hold_row.get("self_non_adj", -1),
        "final_self_non_adj": fin_row.get("self_non_adj", -1),
        "max_self_sh1": max_self_sh1,
        "max_body_tri": max_body_tri,
        "max_body_lag_mm": round(max_body_lag_mm, 2),
        "max_edge_strain": round(max_edge_strain, 3),
        "max_vt_row": max_vt_row,
        "max_ee_row": max_ee_row,
        "poly_stats": poly_st,
        "nan": nan_detected,
        "fps": round(fps, 1),
        "elapsed_s": round(elapsed, 1),
        "history": history,
    }
    print(
        f"[SCENE 3] {case_id:14s} | {mode:13s} | "
        f"Self(max/hold/fin)={summary['max_self_non_adj']}/{summary['hold_self_non_adj']}/{summary['final_self_non_adj']} "
        f"sh1={summary['max_self_sh1']} Body={summary['max_body_tri']} | "
        f"Rg(hold->mid->fin)={summary['rg_hold_cm']:.2f}->{summary['rg_midrel_cm']:.2f}->{summary['rg_final_cm']:.2f}cm "
        f"(+{summary['unfold_gain_cm']:.2f}cm, {summary['rg_recovery_pct']:.1f}%, {summary['unfold_speed_cms']:.2f}cm/s) | "
        f"Lag={summary['max_body_lag_mm']:4.1f}mm Str={summary['max_edge_strain']:.2f} | FPS={summary['fps']:4.1f}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    network = load_network(device)

    if args.scene in ("1", "all"):
        print("=" * 104, flush=True)
        print("SCENE 1: Zero-Friction Tight-Pinch High-Speed Tangential Pull (Tangential Locking Ablation)", flush=True)
        print("=" * 104, flush=True)
        s1_dir = OUT_DIR / "scene1_pinch_slide"
        s1_dir.mkdir(parents=True, exist_ok=True)
        s1_res = []
        # S1a: Tight double-plate pinch (gap 0.45mm -> 0.225mm/side) + high-speed 2.5 m/s pull, mu=0
        for mode in args.modes:
            s1_res.append(run_scene1_pinch_pull(
                "S1a_DoublePinch", mode, network,
                double_layer=False, end_gap=0.00045, contact_radius=0.00025, gravity_n=50.0,
                v_pull=2.5, pull_dist=0.26, snapshot_dir=s1_dir / "snapshots",
            ))
            (s1_dir / "results.json").write_text(json.dumps(s1_res, indent=2))

        # S1b: Newton's 1st Law frictionless pressed glide (v0=2.0 m/s, g_n=50 m/s^2, mu=0) -> measures mu_artificial
        for mode in args.modes:
            s1_res.append(run_scene1_pressed_glide(
                "S1b_PressedGlide", mode, network,
                v0=2.0, gravity_n=50.0, gap0=0.00015, contact_radius=0.0002,
                duration_s=0.16, query_radius=0.02, snapshot_dir=s1_dir / "snapshots",
            ))
            (s1_dir / "results.json").write_text(json.dumps(s1_res, indent=2))

        # S1c: Frictionless tight Capstan wrap around smooth cylinder (R=6cm, 162 deg wrap, 2.0 m/s, mu=0)
        for mode in args.modes:
            s1_res.append(run_scene1_capstan(
                "S1c_CapstanWrap", mode, network,
                radius_m=0.06, gap0=0.0003, v_pull=2.0, duration_s=0.16,
                snapshot_dir=s1_dir / "snapshots",
            ))
            (s1_dir / "results.json").write_text(json.dumps(s1_res, indent=2))

        # S1d: Double-layer cloth sandwich pinch (0.75mm gap -> 0.25mm/interface, top pulled at 2.0 m/s, mu=0)
        for mode in args.modes:
            s1_res.append(run_scene1_pinch_pull(
                "S1d_2LayerPinch", mode, network,
                double_layer=True, end_gap=0.00075, contact_radius=0.00025, gravity_n=30.0,
                v_pull=2.0, pull_dist=0.24, snapshot_dir=s1_dir / "snapshots",
            ))
            (s1_dir / "results.json").write_text(json.dumps(s1_res, indent=2))
        print(f"Saved Scene 1 results -> {s1_dir / 'results.json'}", flush=True)

    if args.scene in ("2", "all"):
        print("=" * 104, flush=True)
        print("SCENE 2: Fast-Moving Dressed Human (kick 1x/1.5x/2x & sprint 5/10/20 m/s)", flush=True)
        print("=" * 104, flush=True)
        s2_dir = OUT_DIR / "scene2_fast_human"
        s2_dir.mkdir(parents=True, exist_ok=True)
        s2_res = []
        kick_cfg = NEDO_ROOT / "examples/configs/kick.yaml"
        bball_cfg = NEDO_ROOT / "examples/configs/basketball.yaml"
        s2_cases = [
            ("S2_kick_1x",      kick_cfg,  dict(speed_scale=1.0, duration_s=3.6, audit_every=45)),
            ("S2_kick_1p5x",    kick_cfg,  dict(speed_scale=1.5, duration_s=2.4, audit_every=30)),
            ("S2_kick_2x",      kick_cfg,  dict(speed_scale=2.0, duration_s=1.8, audit_every=30)),
            ("S2_sprint_5ms",   bball_cfg, dict(sprint_vmax=5.0,  duration_s=1.4, audit_every=30)),
            ("S2_sprint_10ms",  bball_cfg, dict(sprint_vmax=10.0, duration_s=1.4, audit_every=30)),
            ("S2_sprint_20ms",  bball_cfg, dict(sprint_vmax=20.0, duration_s=1.4, audit_every=30)),
        ]
        for cid, cfg_p, kw in s2_cases:
            for mode in args.modes:
                s2_res.append(run_scene2_case(cid, mode, cfg_p, network, snapshot_dir=s2_dir / "snapshots", **kw))
                (s2_dir / "results.json").write_text(json.dumps(s2_res, indent=2))
        print(f"Saved Scene 2 results -> {s2_dir / 'results.json'}", flush=True)

    if args.scene in ("3", "all"):
        print("=" * 104, flush=True)
        print("SCENE 3: Extreme Cloth Crumpling + Release (filter_rings=1)", flush=True)
        print("=" * 104, flush=True)
        s3_dir = OUT_DIR / "scene3_crumple_release"
        s3_dir.mkdir(parents=True, exist_ok=True)
        s3_res = []

        rest_s, init_s, faces_s = make_grid_cloth(50, 50, size=0.50, center_y=0.30)
        crumpler_s = SixWallCrumpler(
            center_y=0.30, start_half_xz=0.30, start_half_y=0.22,
            end_half_xz=0.055, end_half_y=0.055,
            crush_end_s=0.65, hold_end_s=0.85, retract_end_s=1.05,
        )
        for mode in args.modes:
            s3_res.append(run_scene3_case("S3a_sheet50", mode, rest_s, init_s, faces_s, crumpler_s, network, total_s=1.85, snapshot_dir=s3_dir / "snapshots"))
            (s3_dir / "results.json").write_text(json.dumps(s3_res, indent=2))

        rest_t, init_t, faces_t = load_usd_garment(TSHIRT_USD, target_span=0.52, center_y=0.30)
        crumpler_t = SixWallCrumpler(
            center_y=0.30, start_half_xz=0.32, start_half_y=0.22,
            end_half_xz=0.065, end_half_y=0.065,
            crush_end_s=0.65, hold_end_s=0.85, retract_end_s=1.05,
        )
        for mode in args.modes:
            s3_res.append(run_scene3_case("S3b_tshirt", mode, rest_t, init_t, faces_t, crumpler_t, network, total_s=1.85, snapshot_dir=s3_dir / "snapshots"))
            (s3_dir / "results.json").write_text(json.dumps(s3_res, indent=2))
        print(f"Saved Scene 3 results -> {s3_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
