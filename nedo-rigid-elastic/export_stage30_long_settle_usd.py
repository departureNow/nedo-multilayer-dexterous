#!/usr/bin/env python3
"""Export extended-duration OpenUSD (.usdc) stages specifically designed to inspect
long-horizon static settling / resting stability (v_rms, jitter, zero drift, zero piercing)
after violent dynamic motion:
  1. sprint_20ms_settle_compare.usdc   (3.50 s: 20 m/s sprint + -20g stop at 1.05s + 2.45s FULL STATIC HOLD)
  2. kick_2x_settle_compare.usdc       (3.60 s: 2x 33 m/s kick [0..1.80s] + 1.80s FULL STATIC HOLD)
  3. crumple_tshirt_settle_compare.usdc(3.20 s: crush+hold+retract [0..1.05s] + 2.15s FULL STATIC REST ON TABLE)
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
from pxr import Usd, UsdGeom

from paths import NEDO_ROOT
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(NEDO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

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
from export_stage29_usd import S29_CFG, _add_sprint_runway, _define_anim_mesh, _define_static_mesh


def rollout_human_settle(
    cfg_path: Path,
    network,
    *,
    stage29: bool,
    speed_scale: float = 1.0,
    sprint_vmax: float = 0.0,
    freeze_at_s: float = 1.05,
    total_s: float = 3.50,
    sample_stride: int = 10,  # 300Hz / 10 = 30fps real-time!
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
        # Clamp time at freeze_at_s so the human body becomes 100% completely stationary during the settling phase!
        t_eff = min(t_sim, freeze_at_s)
        t_seq = min(t_eff * speed_scale, float(scene.times[-1]))
        b = scene.body_at(t_seq)
        if sprint_vmax > 0.0:
            t1, t2, t3 = 0.45, 0.95, 1.05
            if t_eff <= t1:
                dx = 0.5 * (sprint_vmax / t1) * (t_eff ** 2)
            elif t_eff <= t2:
                dx = 0.5 * sprint_vmax * t1 + sprint_vmax * (t_eff - t1)
            elif t_eff <= t3:
                dt_b = t_eff - t2; tb = t3 - t2
                dx = 0.5 * sprint_vmax * t1 + sprint_vmax * (t2 - t1) + sprint_vmax * dt_b - 0.5 * (sprint_vmax / tb) * (dt_b ** 2)
            else:
                dx = 0.5 * sprint_vmax * t1 + sprint_vmax * (t2 - t1) + 0.5 * sprint_vmax * (t3 - t2)
            b = b.clone()
            b[:, 0] += dx
        return b

    prev_b = body_at(0.0)
    jb = None
    if stage29:
        jb_cfg_dict = dict(plan.get("body_motion") or {"refresh_interval": None, "pair_contact_stiffness": 1000.0, "pair_contact_radius": 0.002})
        jb_cfg_dict.update(S29_CFG)
        jb = JointBody(solver, prev_b, collision_faces, JointBodyConfig(**jb_cfg_dict), scene.targets if has_att else None)

    dt = config.physics.dt
    steps = int(round(total_s / dt))
    state = State(scene.positions.clone(), scene.velocity.clone())
    auditor = ExactIntersectionAuditor(orig_faces, collision_faces)

    def to_orig(p: torch.Tensor) -> torch.Tensor:
        return p[inv_perm] if inv_perm is not None else p

    cloth_frames, body_frames, target_coms, stats = [], [], [], []

    def record(t_cur: float, step_v: float, tb: torch.Tensor, act_b: torch.Tensor):
        op = to_orig(state.positions)
        rs = auditor.audit_self(op)
        rb = auditor.audit_body(op, act_b, check_parity=True)
        lag_v = (act_b - tb).norm(dim=-1) * 1000.0
        bstr = body_edge_strain_max(act_b, tb, body_edges) if jb is not None else 1.0
        cstr, _ = edge_strain_stats(state.positions, model)
        v_norm = state.velocity.norm(dim=-1)
        v_rms_mms = float(v_norm.square().mean().sqrt().item() * 1000.0)
        v_p95_mms = float(torch.quantile(v_norm, 0.95).item() * 1000.0)
        cloth_frames.append(op.detach().cpu().numpy().astype(np.float32))
        body_frames.append(act_b.detach().cpu().numpy().astype(np.float32))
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
            "v_rms_mms": round(v_rms_mms, 1),
            "v_p95_mms": round(v_p95_mms, 1),
        })

    record(0.0, 0.0, prev_b, prev_b)
    t_sim = 0.0
    for frame in range(1, steps + 1):
        t = frame * dt
        tb = body_at(t)
        step_v = float((tb - prev_b).norm(dim=-1).max().item() / dt)
        att = scene.targets(tb) if has_att and jb is None else None
        ctrl = Control(prev_b, tb, None, att)
        ts0 = time.perf_counter()
        with torch.no_grad():
            if jb is None:
                solver.step(state, ctrl, compute_energy=False)
                act_b = tb
            else:
                jb.step(state, ctrl, compute_energy=False)
                act_b = jb.positions
        torch.cuda.synchronize()
        t_sim += time.perf_counter() - ts0
        prev_b = tb
        if frame % sample_stride == 0 or frame == steps:
            record(t, step_v, tb, act_b)

    return {
        "cloth_frames": cloth_frames,
        "body_frames": body_frames,
        "cloth_faces": orig_faces.cpu().numpy().astype(np.int32),
        "cloth_components": orig_comps,
        "body_faces": collision_faces.cpu().numpy().astype(np.int32),
        "target_coms": target_coms,
        "stats": stats,
        "step_fps": round(float(steps / max(t_sim, 1e-6)), 1),
    }


def rollout_tshirt_settle(network, *, stage29: bool, total_s: float = 3.20, sample_stride: int = 10):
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
    steps = int(round(total_s / dt))
    cloth_frames, body_frames, stats = [], [], []
    n_verts_press = sum(len(lv) for lv in crumpler.local_verts[:5])
    bf_all = crumpler.body_faces
    press_mask = bf_all[:, 0] < n_verts_press
    press_faces = bf_all[press_mask].astype(np.int32)
    floor_faces = bf_all[~press_mask].astype(np.int32)

    def record(t_cur: float, act_b: torch.Tensor):
        rs = auditor.audit_self(state.positions)
        rb = auditor.audit_body(state.positions, act_b, check_parity=False)
        cstr, _ = edge_strain_stats(state.positions, model)
        v_norm = state.velocity.norm(dim=-1)
        v_rms_mms = float(v_norm.square().mean().sqrt().item() * 1000.0)
        p_np = state.positions.detach().cpu().numpy().astype(np.float32)
        span = (p_np.max(axis=0) - p_np.min(axis=0)) * 100.0
        cloth_frames.append(p_np)
        body_frames.append(act_b.detach().cpu().numpy().astype(np.float32))
        stats.append({
            "t": round(float(t_cur), 4),
            "self_non_adj": int(rs["non_adj_pairs"]),
            "self_sh1": int(rs["shared_vert_pairs"]),
            "body_tri": int(rb["cloth_body_tri_pairs"]),
            "cstr": round(float(cstr), 2),
            "v_rms_mms": round(v_rms_mms, 1),
            "bbox_cm": [round(float(x), 1) for x in span],
        })

    record(0.0, prev_b)
    t_sim = 0.0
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
        t_sim += time.perf_counter() - ts0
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
        "step_fps": round(float(steps / max(t_sim, 1e-6)), 1),
    }


def export_all():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    net = load_network(torch.device("cuda"))

    # 1. Sprint 20 m/s + -20g stop + 2.45s FULL STATIC HOLD (3.50s real-time @ 30fps = 106 frames)
    print("=== [1/3] Sprint 20 m/s + -20g Stop + 2.45s Static Settling (3.50s) ===", flush=True)
    bball = NEDO_ROOT / "examples/configs/basketball.yaml"
    left = rollout_human_settle(bball, net, stage29=False, sprint_vmax=20.0, freeze_at_s=1.05, total_s=3.50, sample_stride=10)
    right = rollout_human_settle(bball, net, stage29=True, sprint_vmax=20.0, freeze_at_s=1.05, total_s=3.50, sample_stride=10)
    sep_z = 40.0
    usd_p = OUT_DIR / "sprint_20ms_settle_compare.usdc"
    if usd_p.exists(): usd_p.unlink()
    n_fr = len(left["cloth_frames"])
    stage = Usd.Stage.CreateNew(str(usd_p))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(n_fr - 1); stage.SetTimeCodesPerSecond(30.0); stage.SetFramesPerSecond(30.0)
    UsdGeom.Xform.Define(stage, "/World"); UsdGeom.Scope.Define(stage, "/World/Looks")
    cf = left["cloth_faces"]; fc = left["cloth_components"][cf[:, 0]]
    cids = sorted(int(c) for c in np.unique(fc))
    for side, oz, data in (("Left", -0.5 * sep_z, left), ("Right", +0.5 * sep_z, right)):
        UsdGeom.Xform.Define(stage, f"/World/{side}")
        _add_sprint_runway(stage, f"/World/{side}", oz)
        _define_anim_mesh(stage, f"/World/{side}/Body", data["body_frames"], data["body_faces"], offset=(0.0, 0.0, oz), double_sided=False)
        for cid in cids:
            _define_anim_mesh(stage, f"/World/{side}/Cloth_{cid}", data["cloth_frames"], cf[fc == cid], offset=(0.0, 0.0, oz), double_sided=True)
    stage.GetRootLayer().Save()
    (OUT_DIR / "sprint_20ms_settle_compare_meta.json").write_text(json.dumps({
        "mode": "sprint_20ms", "sep_axis": "z", "sep_dist": sep_z, "n_frames": n_fr, "fps": 30,
        "freeze_at_s": 1.05, "fps_l": left["step_fps"], "fps_r": right["step_fps"],
        "target_coms": right["target_coms"], "left_stats": left["stats"], "right_stats": right["stats"],
    }, indent=2))
    rs = right["stats"]
    print(f"  Sprint S29 settle: t=1.05s v_rms={rs[31]['v_rms_mms']}mm/s -> t=2.0s v_rms={rs[60]['v_rms_mms']}mm/s -> t=3.5s v_rms={rs[-1]['v_rms_mms']}mm/s | finSelf={rs[-1]['self_non_adj']}/{rs[-1]['self_sh1']} finBodyTri={rs[-1]['body_tri']} finLag={rs[-1]['lag_mm']}mm finBStr={rs[-1]['bstr']}x", flush=True)

    # 2. Kick 2x (33 m/s) [0..1.80s] + 1.80s FULL STATIC HOLD (3.60s real-time @ 30fps = 109 frames)
    print("=== [2/3] Kick 2x (33 m/s) + 1.80s Static Settling (3.60s) ===", flush=True)
    kick = NEDO_ROOT / "examples/configs/kick.yaml"
    left_k = rollout_human_settle(kick, net, stage29=False, speed_scale=2.0, freeze_at_s=1.80, total_s=3.60, sample_stride=10)
    right_k = rollout_human_settle(kick, net, stage29=True, speed_scale=2.0, freeze_at_s=1.80, total_s=3.60, sample_stride=10)
    sep_x = 30.0
    usd_k = OUT_DIR / "kick_2x_settle_compare.usdc"
    if usd_k.exists(): usd_k.unlink()
    n_fk = len(left_k["cloth_frames"])
    stage = Usd.Stage.CreateNew(str(usd_k))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(n_fk - 1); stage.SetTimeCodesPerSecond(30.0); stage.SetFramesPerSecond(30.0)
    UsdGeom.Xform.Define(stage, "/World"); UsdGeom.Scope.Define(stage, "/World/Looks")
    bf = left_k["body_faces"]; bv0 = left_k["body_frames"][0]
    fmask = (bv0[bf[:, 0], 1] < -0.751) & (bv0[bf[:, 1], 1] < -0.751) & (bv0[bf[:, 2], 1] < -0.751)
    for side, ox, data in (("Left", -0.5 * sep_x, left_k), ("Right", +0.5 * sep_x, right_k)):
        UsdGeom.Xform.Define(stage, f"/World/{side}")
        _define_static_mesh(stage, f"/World/{side}/StageFloor", data["body_frames"][0], bf[fmask], offset=(ox, 0.0, 0.0), double_sided=False)
        _define_anim_mesh(stage, f"/World/{side}/Body", data["body_frames"], bf[~fmask], offset=(ox, 0.0, 0.0), double_sided=False)
        _define_anim_mesh(stage, f"/World/{side}/Cloth_0", data["cloth_frames"], data["cloth_faces"], offset=(ox, 0.0, 0.0), double_sided=True)
    stage.GetRootLayer().Save()
    (OUT_DIR / "kick_2x_settle_compare_meta.json").write_text(json.dumps({
        "mode": "kick_2x", "sep_axis": "x", "sep_dist": sep_x, "n_frames": n_fk, "fps": 30,
        "freeze_at_s": 1.80, "fps_l": left_k["step_fps"], "fps_r": right_k["step_fps"],
        "target_coms": right_k["target_coms"], "left_stats": left_k["stats"], "right_stats": right_k["stats"],
    }, indent=2))
    rk = right_k["stats"]
    print(f"  Kick 2x S29 settle: t=1.80s v_rms={rk[54]['v_rms_mms']}mm/s -> t=2.7s v_rms={rk[81]['v_rms_mms']}mm/s -> t=3.6s v_rms={rk[-1]['v_rms_mms']}mm/s | finSelf={rk[-1]['self_non_adj']}/{rk[-1]['self_sh1']} finBodyTri={rk[-1]['body_tri']} finLag={rk[-1]['lag_mm']}mm finBStr={rk[-1]['bstr']}x", flush=True)

    # 3. Real T-Shirt Crumple + 2.15s FULL STATIC REST ON TABLE (3.20s real-time @ 30fps = 97 frames)
    print("=== [3/3] Real T-Shirt TNLC_042 Crumple + 2.15s Static Rest (3.20s) ===", flush=True)
    left_c = rollout_tshirt_settle(net, stage29=False, total_s=3.20, sample_stride=10)
    right_c = rollout_tshirt_settle(net, stage29=True, total_s=3.20, sample_stride=10)
    sep_xc = 12.0
    usd_c = OUT_DIR / "crumple_tshirt_settle_compare.usdc"
    if usd_c.exists(): usd_c.unlink()
    n_fc = len(left_c["cloth_frames"])
    stage = Usd.Stage.CreateNew(str(usd_c))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(n_fc - 1); stage.SetTimeCodesPerSecond(30.0); stage.SetFramesPerSecond(30.0)
    UsdGeom.Xform.Define(stage, "/World"); UsdGeom.Scope.Define(stage, "/World/Looks")
    for side, ox, data in (("Left", -0.5 * sep_xc, left_c), ("Right", +0.5 * sep_xc, right_c)):
        UsdGeom.Xform.Define(stage, f"/World/{side}")
        _define_anim_mesh(stage, f"/World/{side}/StageFloor", data["body_frames"], data["floor_faces"], offset=(ox, 0.0, 0.0), double_sided=False)
        _define_anim_mesh(stage, f"/World/{side}/PressWalls", data["body_frames"], data["press_faces"], offset=(ox, 0.0, 0.0), double_sided=True)
        _define_anim_mesh(stage, f"/World/{side}/Cloth_0", data["cloth_frames"], data["cloth_faces"], offset=(ox, 0.0, 0.0), double_sided=True)
    stage.GetRootLayer().Save()
    (OUT_DIR / "crumple_tshirt_settle_compare_meta.json").write_text(json.dumps({
        "mode": "crumple_tshirt", "sep_axis": "x", "sep_dist": sep_xc, "n_frames": n_fc, "fps": 30,
        "freeze_at_s": 1.05, "fps_l": left_c["step_fps"], "fps_r": right_c["step_fps"],
        "left_stats": left_c["stats"], "right_stats": right_c["stats"],
    }, indent=2))
    rc = right_c["stats"]
    print(f"  T-Shirt S29 settle: t=1.05s v_rms={rc[31]['v_rms_mms']}mm/s -> t=2.0s v_rms={rc[60]['v_rms_mms']}mm/s -> t=3.2s v_rms={rc[-1]['v_rms_mms']}mm/s | finSelf={rc[-1]['self_non_adj']}/{rc[-1]['self_sh1']} finBodyTri={rc[-1]['body_tri']} finBox={rc[-1]['bbox_cm']}", flush=True)
    print(f"All 3 extended static-settling USD stages exported in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    export_all()
