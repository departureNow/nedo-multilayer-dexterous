#!/usr/bin/env python3
"""Export three cinema-grade side-by-side binary OpenUSD (.usdc) stages + live GPU audit metadata
for NVIDIA Isaac Sim RTX + DLSS rendering of Stage 29 breakthroughs:
  1. sprint_20ms_compare.usdc   : 3-Layer Dressed Human 20 m/s Sprint + -20g Stop (Stage 28 JB vs Stage 29)
  2. kick_2x_compare.usdc       : 2x High-Dynamic Kick 33.0 m/s (Stage 28 JB vs Stage 29)
  3. crumple_tshirt_compare.usdc: Real 3D Double-Layer T-Shirt TNLC_042 Extreme Crumple + Release (DAT OFF vs Stage 29)
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from pxr import Gf, Usd, UsdGeom

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import paths as _paths
_paths.ensure_sys_paths()
ROOT = _paths.BUNDLE_ROOT.parent

from nedo import ModelBuilder, Solver, State
from nedo.collision.joint import JointBodyConfig
from nedo.collision.topology import mesh_topology
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy import StitchEnergy
from nedo.solver.joint_body import JointBody
from nedo.state import Control
from infer import load_plan_and_scene, reorder_scene, with_scene_constraints

from exact_intersection_audit import ExactIntersectionAuditor
from bench_fast_human_and_crumple import (
    OUT_DIR,
    TSHIRT_USD,
    SixWallCrumpler,
    body_edge_strain_max,
    edge_strain_stats,
    load_network,
    load_usd_garment,
)

S29_CFG = dict(
    comoving_frame=True,
    non_tearing=True,
    decoupled_sliding=True,
    body_strain_limit=0.25,
    body_relax_passes=48,
    max_local_body_step=0.025,
    max_substeps=4,
)


def _define_anim_mesh(
    stage: Usd.Stage,
    path: str,
    frames_verts: list[np.ndarray],
    faces: np.ndarray,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    double_sided: bool = True,
):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.astype(np.int32).ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(double_sided)
    pts_attr = mesh.CreatePointsAttr()
    ox, oy, oz = offset
    shift = np.array([ox, oy, oz], dtype=np.float32)
    for fi, v in enumerate(frames_verts):
        pts_attr.Set(v.astype(np.float32) + shift, time=fi)
    return mesh


def _define_static_mesh(
    stage: Usd.Stage,
    path: str,
    verts: np.ndarray,
    faces: np.ndarray,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    double_sided: bool = False,
):
    mesh = UsdGeom.Mesh.Define(stage, path)
    ox, oy, oz = offset
    pts = verts.astype(np.float32) + np.array([ox, oy, oz], dtype=np.float32)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.astype(np.int32).ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(double_sided)
    return mesh


def _add_sprint_runway(stage: Usd.Stage, prefix: str, offset_z: float, y_floor: float = -0.022):
    # Sleek studio runway slab spanning X=[-2.0, 24.0], Z=[-3.5, 3.5]
    x0, x1 = -2.0, 24.0
    z0, z1 = -3.5, 3.5
    v_floor = np.array([
        [x0, y_floor, z0], [x1, y_floor, z0], [x1, y_floor, z1], [x0, y_floor, z1],
        [x0, y_floor - 0.05, z0], [x1, y_floor - 0.05, z0], [x1, y_floor - 0.05, z1], [x0, y_floor - 0.05, z1],
    ], dtype=np.float32)
    f_floor = np.array([
        [0, 3, 2], [0, 2, 1],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)
    _define_static_mesh(stage, f"{prefix}/Runway", v_floor, f_floor, offset=(0.0, 0.0, offset_z))

    # Crisp 1-meter speed marker stripes across the runway so 20 m/s speed & -20g stop read viscerally
    sv, sf = [], []
    voff = 0
    ys = y_floor + 0.0015
    for xm in range(-1, 24):
        w = 0.09 if (xm % 5 == 0) else 0.045
        zl = -2.6 if (xm % 5 == 0) else -2.2
        zr = +2.6 if (xm % 5 == 0) else +2.2
        sv.append(np.array([
            [xm - w, ys, zl], [xm + w, ys, zl], [xm + w, ys, zr], [xm - w, ys, zr],
        ], dtype=np.float32))
        sf.append(np.array([[voff, voff + 3, voff + 2], [voff, voff + 2, voff + 1]], dtype=np.int32))
        voff += 4
    # Two longitudinal lane guide rails
    for z_rail in (-2.45, 2.45):
        sv.append(np.array([
            [x0, ys, z_rail - 0.03], [x1, ys, z_rail - 0.03],
            [x1, ys, z_rail + 0.03], [x0, ys, z_rail + 0.03],
        ], dtype=np.float32))
        sf.append(np.array([[voff, voff + 3, voff + 2], [voff, voff + 2, voff + 1]], dtype=np.int32))
        voff += 4
    _define_static_mesh(
        stage, f"{prefix}/TrackStripes",
        np.concatenate(sv, axis=0), np.concatenate(sf, axis=0),
        offset=(0.0, 0.0, offset_z),
    )


def rollout_human(
    cfg_path: Path,
    network,
    *,
    stage29: bool,
    speed_scale: float = 1.0,
    sprint_vmax: float = 0.0,
    duration_s: float = 1.4,
    sample_stride: int = 4,
):
    device = torch.device("cuda")
    plan, config, scene = load_plan_and_scene(cfg_path, device)
    if stage29:
        config = replace(config, solver=replace(config.solver, filter_rings=1))
    orig_faces = scene.faces
    orig_comps = scene.components.copy()
    perm, inv_perm = reorder_scene(scene)
    if plan.get("exclude_hand_contact") and scene.body_faces_without_hands is not None:
        collision_faces = scene.body_faces_without_hands
    else:
        collision_faces = scene.body_faces
    body_edges, _, _ = mesh_topology(collision_faces)

    model = ModelBuilder(
        scene.rest, scene.faces, pinned=scene.pin_mask,
        stitches=(scene.stitch_indices, scene.stitch_ratios),
    ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)

    solver = Solver(model, network, collision_faces, config=config.solver, prescribe_pins=scene.prescribe_before_step)
    solver.energy = with_scene_constraints(solver.energy, scene, plan)
    has_att = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0

    def body_at(t_sim: float) -> torch.Tensor:
        t_seq = min(t_sim * speed_scale, float(scene.times[-1]))
        b = scene.body_at(t_seq)
        if sprint_vmax > 0.0:
            t1, t2, t3 = 0.45, 0.95, 1.05
            if t_sim <= t1:
                dx = 0.5 * (sprint_vmax / t1) * (t_sim ** 2)
            elif t_sim <= t2:
                dx = 0.5 * sprint_vmax * t1 + sprint_vmax * (t_sim - t1)
            elif t_sim <= t3:
                dt_b = t_sim - t2; tb = t3 - t2
                dx = 0.5 * sprint_vmax * t1 + sprint_vmax * (t2 - t1) + sprint_vmax * dt_b - 0.5 * (sprint_vmax / tb) * (dt_b ** 2)
            else:
                dx = 0.5 * sprint_vmax * t1 + sprint_vmax * (t2 - t1) + 0.5 * sprint_vmax * (t3 - t2)
            b = b.clone()
            b[:, 0] += dx
        return b

    prev_b = body_at(0.0)
    jb_cfg_dict = dict(plan.get("body_motion") or {"refresh_interval": None, "pair_contact_stiffness": 1000.0, "pair_contact_radius": 0.002})
    if stage29:
        jb_cfg_dict.update(S29_CFG)
    jb = JointBody(solver, prev_b, collision_faces, JointBodyConfig(**jb_cfg_dict), scene.targets if has_att else None)

    dt = config.physics.dt
    max_t = min(float(scene.times[-1] - scene.times[0]) / speed_scale, duration_s)
    steps = int(math.floor(max_t / dt + 1e-7))
    state = State(scene.positions.clone(), scene.velocity.clone())
    auditor = ExactIntersectionAuditor(orig_faces, collision_faces)

    def to_orig(p: torch.Tensor) -> torch.Tensor:
        return p[inv_perm] if inv_perm is not None else p

    cloth_frames: list[np.ndarray] = []
    body_frames: list[np.ndarray] = []
    target_coms: list[list[float]] = []
    stats: list[dict] = []

    def record(t_cur: float, step_v: float, tb: torch.Tensor):
        op = to_orig(state.positions)
        rs = auditor.audit_self(op)
        rb = auditor.audit_body(op, jb.positions, check_parity=True)
        lag_v = (jb.positions - tb).norm(dim=-1) * 1000.0
        bstr = body_edge_strain_max(jb.positions, tb, body_edges)
        cstr, _ = edge_strain_stats(state.positions, model)
        cloth_frames.append(op.detach().cpu().numpy().astype(np.float32))
        body_frames.append(jb.positions.detach().cpu().numpy().astype(np.float32))
        # Target human center (exclude static floor slab y < -0.751 if present)
        tb_np = tb.detach().cpu().numpy()
        if len(tb_np) > 10000:
            hum = tb_np[tb_np[:, 1] > -0.751]
            ctr = (0.5 * (hum.max(axis=0) + hum.min(axis=0))).tolist() if len(hum) else tb_np.mean(axis=0).tolist()
        else:
            ctr = (0.5 * (tb_np.max(axis=0) + tb_np.min(axis=0))).tolist()
        target_coms.append([round(float(c), 4) for c in ctr])
        stats.append({
            "t": round(float(t_cur), 4),
            "v": round(float(step_v), 2),
            "self_non_adj": int(rs["non_adj_pairs"]),
            "self_sh1": int(rs["shared_vert_pairs"]),
            "body_tri": int(rb["cloth_body_tri_pairs"]),
            "inside_v": int(rb["inside_verts"]),
            "inside_mm": round(float(rb["max_inside_depth_mm"]), 2),
            "lag_mm": round(float(lag_v.max().item()), 2),
            "bstr": round(float(bstr), 2),
            "cstr": round(float(cstr), 2),
        })

    record(0.0, 0.0, prev_b)
    t_sim_only = 0.0
    for frame in range(1, steps + 1):
        t = frame * dt
        tb = body_at(t)
        step_v = float((tb - prev_b).norm(dim=-1).max().item() / dt)
        ctrl = Control(prev_b, tb, None, None)
        ts0 = time.perf_counter()
        with torch.no_grad():
            jb.step(state, ctrl, compute_energy=False)
        torch.cuda.synchronize()
        t_sim_only += time.perf_counter() - ts0
        prev_b = tb
        if frame % sample_stride == 0 or frame == steps:
            record(t, step_v, tb)

    step_fps = steps / max(t_sim_only, 1e-6)
    return {
        "cloth_frames": cloth_frames,
        "body_frames": body_frames,
        "cloth_faces": orig_faces.cpu().numpy().astype(np.int32),
        "cloth_components": orig_comps,
        "body_faces": collision_faces.cpu().numpy().astype(np.int32),
        "target_coms": target_coms,
        "stats": stats,
        "step_fps": round(float(step_fps), 1),
    }


def rollout_tshirt_crumple(network, *, stage29: bool, sample_stride: int = 5):
    device = torch.device("cuda")
    rest_np, init_np, faces_np = load_usd_garment(TSHIRT_USD, target_span=0.52, center_y=0.30)
    crumpler = SixWallCrumpler(
        center_y=0.30, start_half_xz=0.32, start_half_y=0.22,
        end_half_xz=0.065, end_half_y=0.065, crush_end_s=0.65, hold_end_s=0.85, retract_end_s=1.05,
    )
    rest_t = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    init_t = torch.as_tensor(init_np, dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(faces_np, dtype=torch.long, device=device)
    body_faces_t = torch.as_tensor(crumpler.body_faces, dtype=torch.long, device=device)

    mat = Material(density=0.2, tri_ke=15.0, tri_ka=25.0, edge_ke=1.5e-3, friction=0.5, cloth_friction=0.45)
    phys = PhysicsConfig(
        dt=1.0 / 300.0, gravity=9.81,
        body_contact_radius=0.0025, body_contact_stiffness=1500.0,
        cloth_contact_radius=0.002, cloth_contact_stiffness=1500.0, friction_eps=0.01,
    )
    scfg = SolverConfig(
        iterations=25, cuda_graph=not stage29, reuse_contacts=True, dat=stage29,
        query_radius=0.015, dat_gamma=0.85, initialization="adaptive",
        filter_rings=1 if stage29 else 2, vt_buffer_size=None, ee_buffer_size=None,
    )
    model = ModelBuilder(rest_t, faces_t).build(mat, phys, filter_rings=scfg.filter_rings)
    solver = Solver(model, network, body_faces_t, config=scfg)
    prev_b = torch.as_tensor(crumpler.body_at(0.0), dtype=torch.float32, device=device)
    jb = None
    if stage29:
        jb = JointBody(
            solver, prev_b, body_faces_t,
            JointBodyConfig(refresh_interval=None, pair_contact_stiffness=1500.0, pair_contact_radius=0.0025, **S29_CFG),
        )
    state = State(init_t.clone(), torch.zeros_like(init_t))
    auditor = ExactIntersectionAuditor(faces_t, body_faces_t)

    dt = phys.dt
    steps = int(round(1.45 / dt))
    cloth_frames, body_frames, stats = [], [], []

    # Plate index boundary: plates 0..4 are press walls, plate 5 is bottom release table
    n_verts_press = sum(len(lv) for lv in crumpler.local_verts[:5])
    bf_all = crumpler.body_faces
    press_mask = (bf_all[:, 0] < n_verts_press)
    press_faces = bf_all[press_mask].astype(np.int32)
    floor_faces = bf_all[~press_mask].astype(np.int32)

    def record(t_cur: float, actual_b: torch.Tensor):
        rs = auditor.audit_self(state.positions)
        rb = auditor.audit_body(state.positions, actual_b, check_parity=False)
        cstr, _ = edge_strain_stats(state.positions, model)
        p_np = state.positions.detach().cpu().numpy().astype(np.float32)
        span = (p_np.max(axis=0) - p_np.min(axis=0)) * 100.0
        cloth_frames.append(p_np)
        body_frames.append(actual_b.detach().cpu().numpy().astype(np.float32))
        stats.append({
            "t": round(float(t_cur), 4),
            "self_non_adj": int(rs["non_adj_pairs"]),
            "self_sh1": int(rs["shared_vert_pairs"]),
            "body_tri": int(rb["cloth_body_tri_pairs"]),
            "cstr": round(float(cstr), 2),
            "bbox_cm": [round(float(x), 1) for x in span],
        })

    record(0.0, prev_b)
    t_sim_only = 0.0
    for frame in range(1, steps + 1):
        t = frame * dt
        tb = torch.as_tensor(crumpler.body_at(t), dtype=torch.float32, device=device)
        ctrl = Control(prev_b, tb, None, None)
        ts0 = time.perf_counter()
        with torch.no_grad():
            if jb is None:
                solver.step(state, ctrl, compute_energy=False)
                act_b = tb
            else:
                jb.step(state, ctrl, compute_energy=False)
                act_b = jb.positions
        torch.cuda.synchronize()
        t_sim_only += time.perf_counter() - ts0
        prev_b = tb
        if frame % sample_stride == 0 or frame == steps:
            record(t, act_b)

    return {
        "cloth_frames": cloth_frames,
        "body_frames": body_frames,
        "cloth_faces": faces_np.astype(np.int32),
        "press_faces": press_faces,
        "floor_faces": floor_faces,
        "stats": stats,
        "step_fps": round(float(steps / max(t_sim_only, 1e-6)), 1),
    }


def export_sprint_20ms(network):
    print("=== [1/3] Simulating & Exporting Sprint 20 m/s (+ -20g Stop) Compare USD ===", flush=True)
    bball_cfg = _paths.NEDO_ROOT / "examples/configs/basketball.yaml"
    left = rollout_human(bball_cfg, network, stage29=False, sprint_vmax=20.0, duration_s=1.4, sample_stride=4)
    right = rollout_human(bball_cfg, network, stage29=True, sprint_vmax=20.0, duration_s=1.4, sample_stride=4)

    sep_z = 40.0  # Left at Z=-20m, Right at Z=+20m (both sprint freely along +X with zero cross-bleed)
    out_usd = OUT_DIR / "sprint_20ms_compare.usdc"
    out_meta = OUT_DIR / "sprint_20ms_compare_meta.json"
    if out_usd.exists():
        out_usd.unlink()
    n_fr = len(left["cloth_frames"])
    stage = Usd.Stage.CreateNew(str(out_usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_fr - 1)
    stage.SetTimeCodesPerSecond(30.0)
    stage.SetFramesPerSecond(30.0)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Looks")

    cf = left["cloth_faces"]
    comps = left["cloth_components"]
    face_comp = comps[cf[:, 0]]
    comp_ids = sorted(int(c) for c in np.unique(face_comp))

    for side, off_z, data in (("Left", -0.5 * sep_z, left), ("Right", +0.5 * sep_z, right)):
        UsdGeom.Xform.Define(stage, f"/World/{side}")
        _add_sprint_runway(stage, f"/World/{side}", off_z)
        _define_anim_mesh(stage, f"/World/{side}/Body", data["body_frames"], data["body_faces"], offset=(0.0, 0.0, off_z), double_sided=False)
        for cid in comp_ids:
            sub_f = cf[face_comp == cid]
            _define_anim_mesh(stage, f"/World/{side}/Cloth_{cid}", data["cloth_frames"], sub_f, offset=(0.0, 0.0, off_z), double_sided=True)

    stage.GetRootLayer().Save()
    meta = {
        "mode": "sprint_20ms",
        "sep_axis": "z",
        "sep_dist": sep_z,
        "n_frames": n_fr,
        "fps": 30,
        "slowmo": 0.4,
        "fps_l": left["step_fps"],
        "fps_r": right["step_fps"],
        "target_coms": right["target_coms"],
        "left_stats": left["stats"],
        "right_stats": right["stats"],
    }
    out_meta.write_text(json.dumps(meta, indent=2))
    print(f"Exported {out_usd} ({n_fr} frames) | L_FPS={left['step_fps']} R_FPS={right['step_fps']}", flush=True)


def export_kick_2x(network):
    print("=== [2/3] Simulating & Exporting Kick 2x (33.0 m/s) Compare USD ===", flush=True)
    kick_cfg = _paths.NEDO_ROOT / "examples/configs/kick.yaml"
    left = rollout_human(kick_cfg, network, stage29=False, speed_scale=2.0, duration_s=1.8, sample_stride=5)
    right = rollout_human(kick_cfg, network, stage29=True, speed_scale=2.0, duration_s=1.8, sample_stride=5)

    sep_x = 30.0  # Left at X=-15m, Right at X=+15m
    out_usd = OUT_DIR / "kick_2x_compare.usdc"
    out_meta = OUT_DIR / "kick_2x_compare_meta.json"
    if out_usd.exists():
        out_usd.unlink()
    n_fr = len(left["cloth_frames"])
    stage = Usd.Stage.CreateNew(str(out_usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_fr - 1)
    stage.SetTimeCodesPerSecond(30.0)
    stage.SetFramesPerSecond(30.0)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Looks")

    bf = left["body_faces"]
    bv0 = left["body_frames"][0]
    floor_mask = (bv0[bf[:, 0], 1] < -0.751) & (bv0[bf[:, 1], 1] < -0.751) & (bv0[bf[:, 2], 1] < -0.751)
    human_bf = bf[~floor_mask]
    floor_bf = bf[floor_mask]

    for side, off_x, data in (("Left", -0.5 * sep_x, left), ("Right", +0.5 * sep_x, right)):
        UsdGeom.Xform.Define(stage, f"/World/{side}")
        _define_static_mesh(stage, f"/World/{side}/StageFloor", data["body_frames"][0], floor_bf, offset=(off_x, 0.0, 0.0), double_sided=False)
        _define_anim_mesh(stage, f"/World/{side}/Body", data["body_frames"], human_bf, offset=(off_x, 0.0, 0.0), double_sided=False)
        _define_anim_mesh(stage, f"/World/{side}/Cloth_0", data["cloth_frames"], data["cloth_faces"], offset=(off_x, 0.0, 0.0), double_sided=True)

    stage.GetRootLayer().Save()
    meta = {
        "mode": "kick_2x",
        "sep_axis": "x",
        "sep_dist": sep_x,
        "n_frames": n_fr,
        "fps": 30,
        "slowmo": 0.5,
        "fps_l": left["step_fps"],
        "fps_r": right["step_fps"],
        "target_coms": right["target_coms"],
        "left_stats": left["stats"],
        "right_stats": right["stats"],
    }
    out_meta.write_text(json.dumps(meta, indent=2))
    print(f"Exported {out_usd} ({n_fr} frames) | L_FPS={left['step_fps']} R_FPS={right['step_fps']}", flush=True)


def export_tshirt_crumple(network):
    print("=== [3/3] Simulating & Exporting Real T-Shirt TNLC_042 Crumple + Release Compare USD ===", flush=True)
    left = rollout_tshirt_crumple(network, stage29=False, sample_stride=5)
    right = rollout_tshirt_crumple(network, stage29=True, sample_stride=5)

    sep_x = 12.0
    out_usd = OUT_DIR / "crumple_tshirt_compare.usdc"
    out_meta = OUT_DIR / "crumple_tshirt_compare_meta.json"
    if out_usd.exists():
        out_usd.unlink()
    n_fr = len(left["cloth_frames"])
    stage = Usd.Stage.CreateNew(str(out_usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n_fr - 1)
    stage.SetTimeCodesPerSecond(30.0)
    stage.SetFramesPerSecond(30.0)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Scope.Define(stage, "/World/Looks")

    for side, off_x, data in (("Left", -0.5 * sep_x, left), ("Right", +0.5 * sep_x, right)):
        UsdGeom.Xform.Define(stage, f"/World/{side}")
        _define_anim_mesh(stage, f"/World/{side}/StageFloor", data["body_frames"], data["floor_faces"], offset=(off_x, 0.0, 0.0), double_sided=False)
        _define_anim_mesh(stage, f"/World/{side}/PressWalls", data["body_frames"], data["press_faces"], offset=(off_x, 0.0, 0.0), double_sided=True)
        _define_anim_mesh(stage, f"/World/{side}/Cloth_0", data["cloth_frames"], data["cloth_faces"], offset=(off_x, 0.0, 0.0), double_sided=True)

    stage.GetRootLayer().Save()
    meta = {
        "mode": "crumple_tshirt",
        "sep_axis": "x",
        "sep_dist": sep_x,
        "n_frames": n_fr,
        "fps": 30,
        "slowmo": 0.5,
        "fps_l": left["step_fps"],
        "fps_r": right["step_fps"],
        "left_stats": left["stats"],
        "right_stats": right["stats"],
    }
    out_meta.write_text(json.dumps(meta, indent=2))
    print(f"Exported {out_usd} ({n_fr} frames) | L_FPS={left['step_fps']} R_FPS={right['step_fps']}", flush=True)


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    network = load_network(torch.device("cuda"))
    export_sprint_20ms(network)
    export_kick_2x(network)
    export_tshirt_crumple(network)
    print(f"All 3 Stage 29 OpenUSD stages exported in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
