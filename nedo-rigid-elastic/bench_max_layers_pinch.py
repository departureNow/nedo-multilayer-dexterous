#!/usr/bin/env python3
"""Multi-Layer Cloth Grasping Capacity Stress Test (100% Pure NeDO, Zero Pinning).

Tests how many stacked independent cloth sheets (N = 2, 4, 6, 8, 10, 12, 16...) our
Stage-25 pure-NeDO dexterous grasping stack can cleanly pick up, carry 25cm, hover 0.5s
under gravity, and release with 0.0 N sticking:
  - P0: Bidirectional closed-loop opposing-jaw admittance F_pinch = min(F_thumb, F_fingers)
  - P1: Distal phalanx Capstan curl form-closure + 68-deg parallel level-jaw kinematics
  - P2: Opposing-jaw pinch cavity C_pinch stiffness matching (k_c -> k_b) + IPC lagged friction
  - Edge-normal approach (yaw = +pi/2) anchored deterministically to the free cloth edge
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp

from paths import WORK_ROOT as SCRIPT_DIR, NEDO_ROOT
for p in (SCRIPT_DIR, NEDO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder
from nedo.warp_utils import from_torch, warp_stream
from rigid_body import make_box_rigid_body
from contact_aware_nedo import DEFAULT_PRETRAINED, PureContactAwareNeDOSolver
from xhand_kinematics import XHandModel
from run_gam_nedo_xhand_fold import (
    _eval_hand_metrics_kernel,
    _reset_step_accum_kernel,
    _update_pinch_and_mu_kernel,
    smoothstep5 as _smoothstep,
)

OUT_DIR = SCRIPT_DIR / "outputs" / "max_layers_bench"


def build_stacked_cloth_mesh(
    n_layers: int,
    length_x: float = 0.36,
    width_z: float = 0.22,
    nx: int = 31,
    nz: int = 19,
    layer_gap: float = 0.0026,
    center_z: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, list[slice]]:
    """Create N completely independent cloth sheets stacked vertically on the table (Y-up)."""
    xs = np.linspace(-0.5 * length_x, +0.5 * length_x, nx, dtype=np.float32)
    zs = np.linspace(center_z - 0.5 * width_z, center_z + 0.5 * width_z, nz, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")  # (nx, nz)
    base_xz = np.stack([gx.reshape(-1), gz.reshape(-1)], axis=-1)
    nv_per = nx * nz

    base_faces = []
    for i in range(nx - 1):
        for j in range(nz - 1):
            a = i * nz + j
            b = (i + 1) * nz + j
            c = (i + 1) * nz + (j + 1)
            d = i * nz + (j + 1)
            if (i + j) % 2 == 0:
                base_faces.append([a, b, c])
                base_faces.append([a, c, d])
            else:
                base_faces.append([a, b, d])
                base_faces.append([b, c, d])
    base_faces_np = np.asarray(base_faces, dtype=np.int32)

    all_v, all_f, slices = [], [], []
    for k in range(n_layers):
        y0 = 0.0035 + k * layer_gap
        v_k = np.empty((nv_per, 3), dtype=np.float32)
        v_k[:, 0] = base_xz[:, 0]
        v_k[:, 1] = y0
        v_k[:, 2] = base_xz[:, 1]
        all_v.append(v_k)
        all_f.append(base_faces_np + k * nv_per)
        slices.append(slice(k * nv_per, (k + 1) * nv_per))

    return np.vstack(all_v), np.vstack(all_f), slices


def plan_pick_carry_hover_release(
    dt: float,
    x_lo: float,
    center_z: float,
    touch_y: float = 0.007,
    carry_dx: float = 0.25,
    lift_y: float = 0.22,
    hover_y: float = 0.19,
):
    """Single-hand edge-normal pick, lift, carry 25cm, hover 0.5s, release & retract."""
    total_time = 4.6
    n_steps = int(round(total_time / dt))
    touch_x = x_lo + 0.006
    close_x = x_lo + 0.032
    dst_x = close_x + carry_dx
    z_mid = center_z - 0.030  # centers 4-finger centroid (+3.0cm in Z) on center_z

    R_ready = np.array([+0.55, 0.28, +0.34], dtype=np.float64)
    L_ready = np.array([touch_x - 0.06, 0.24, z_mid], dtype=np.float64)
    H_app   = np.array([touch_x, 0.17, z_mid], dtype=np.float64)
    H_touch = np.array([touch_x, touch_y, z_mid], dtype=np.float64)
    H_close = np.array([close_x, touch_y, z_mid], dtype=np.float64)
    H_peel  = np.array([close_x, lift_y, z_mid], dtype=np.float64)
    H_mid   = np.array([0.5 * (close_x + dst_x), lift_y + 0.04, z_mid], dtype=np.float64)
    H_hover = np.array([dst_x, hover_y, z_mid], dtype=np.float64)
    H_place = np.array([dst_x, 0.11, z_mid], dtype=np.float64)
    H_ret   = np.array([dst_x, 0.26, z_mid], dtype=np.float64)

    R_pos = np.tile(R_ready, (n_steps, 1))
    L_pos = np.zeros((n_steps, 3), dtype=np.float64)
    R_pinch = np.zeros(n_steps, dtype=np.float64)
    L_pinch = np.zeros(n_steps, dtype=np.float64)
    R_yaw = np.zeros(n_steps, dtype=np.float64)
    L_yaw = np.full(n_steps, +0.5 * np.pi, dtype=np.float64)
    phase = np.zeros(n_steps, dtype=np.int32)

    for s in range(n_steps):
        t = s * dt
        if t < 0.25:
            u = _smoothstep(t / 0.25)
            lp = (1.0 - u) * L_ready + u * H_app
            lc, ph = 0.0, 0
        elif t < 0.75:
            u = _smoothstep((t - 0.25) / 0.50)
            lp = (1.0 - u) * H_app + u * H_touch
            lc, ph = 0.0, 1
        elif t < 1.15:
            u = _smoothstep((t - 0.75) / 0.40)
            lp = (1.0 - u) * H_touch + u * H_close
            lc, ph = u, 1
        elif t < 1.35:
            # 0.20s stationary clamp settle at H_close so all 12 layers reach full equilibrium before lift
            lp = H_close.copy()
            lc, ph = 1.0, 1
        elif t < 2.05:
            u = _smoothstep((t - 1.35) / 0.70)
            lp = (1.0 - u) * H_close + u * H_peel
            lc, ph = 1.0, 2
        elif t < 2.85:
            u = _smoothstep((t - 2.05) / 0.80)
            lp = (1.0 - u) ** 2 * H_peel + 2.0 * (1.0 - u) * u * H_mid + u ** 2 * H_hover
            lc, ph = 1.0, 2
        elif t < 3.35:
            # 0.5s mid-air hover stress test under gravity!
            lp = H_hover.copy()
            lc, ph = 1.0, 2
        elif t < 3.60:
            u = _smoothstep((t - 3.35) / 0.25)
            lp = (1.0 - u) * H_hover + u * H_place
            lc, ph = 1.0, 2
        elif t < 3.80:
            u = _smoothstep((t - 3.60) / 0.20)
            lp = H_place.copy()
            lc, ph = 1.0 - u, 3
        elif t < 4.20:
            u = _smoothstep((t - 3.80) / 0.40)
            lp = (1.0 - u) * H_place + u * H_ret
            lc, ph = 0.0, 3
        else:
            lp = H_ret.copy()
            lc, ph = 0.0, 4
        lp[1] = max(lp[1], touch_y + 0.004 * (1.0 - lc))
        L_pos[s] = lp
        L_pinch[s] = lc
        phase[s] = ph

    return R_pos, L_pos, R_pinch, L_pinch, R_yaw, L_yaw, phase, total_time


def run_single_n_layers(
    n_layers: int,
    *,
    fn_limit: float = 8.0,
    mu_pinch: float = 2.5,
    k_body: float = 300.0,
    body_radius: float = 0.0040,
    pinch_k_scale: float = 3.0,
    pinch_mu_scale: float = 2.0,
    hz: int = 200,
    iters: int = 16,
    iters_low: int = 8,
    refresh_every: int = 4,
    save_rollout: bool = False,
) -> dict:
    device = torch.device("cuda")
    verts, faces, layer_slices = build_stacked_cloth_mesh(n_layers)
    r_xhand = XHandModel("right", col_target_faces=110, watertight_hull=True, col_margin=0.0022)
    l_xhand = XHandModel("left", col_target_faces=110, watertight_hull=True, col_margin=0.0022)

    k_cloth = 300.0 * (k_body / 900.0)
    mat = Material(density=0.28, tri_ke=22.0, tri_ka=38.0, edge_ke=2.0e-3, friction=mu_pinch, cloth_friction=0.60)
    phys = PhysicsConfig(
        dt=1.0 / hz, gravity=9.81, damping_rate=10.0,
        body_contact_radius=body_radius, body_contact_stiffness=k_body,
        cloth_contact_radius=0.0022, cloth_contact_stiffness=k_cloth,
        friction_eps=0.010,
    )
    solv = SolverConfig(iterations=iters, cuda_graph=True, reuse_contacts=True, dat=True, query_radius=0.014, dat_gamma=0.85, filter_rings=2)
    model = ModelBuilder(torch.as_tensor(verts, device=device), torch.as_tensor(faces, device=device)).build(mat, phys, filter_rings=2)

    table_rb = make_box_rigid_body("table", (2.00, 0.04, 1.60), (0.0, -0.02, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device)
    table_v = table_rb.world_vertices().detach().cpu().numpy()
    table_f = table_rb.faces.detach().cpu().numpy().astype(np.int32)
    n_tv = len(table_v)
    n_rv = sum(len(r_xhand.col_verts[k]) for k in r_xhand.col_link_order)
    all_faces_np = np.vstack([table_f, r_xhand.col_packed_faces + n_tv, l_xhand.col_packed_faces + n_tv + n_rv]).astype(np.int32)
    body_faces_t = torch.as_tensor(all_faces_np, dtype=torch.int32, device=device)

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

    solver = PureContactAwareNeDOSolver(
        model, body_faces_t, weights_path=DEFAULT_PRETRAINED, solver_config=solv,
        body_mu=body_mu, refresh_every=refresh_every, body_ccd=True, lagged_load=True,
        component_groups=comp_groups, group_slots=group_slots, static_components=static_comps,
        analytic_ground_y=0.0, iterations_low=iters_low,
        pinch_cloth_boost=True, pinch_k_scale=pinch_k_scale, pinch_mu_scale=pinch_mu_scale,
    )
    so = solver.body_query._slot_offsets_list
    rt_end, rf_end, lt_end = so[2], so[3], so[4]
    n_comp = solver.body_query.num_slots

    # Park hands high and settle stacked layers naturally onto tabletop (0.6s)
    Tr0 = r_xhand.wrist_tf_for_pinch(np.array([+0.55, 0.28, +0.34]))
    Tl0 = l_xhand.wrist_tf_for_pinch(np.array([-0.40, 0.28, +0.15]), yaw=+0.5 * np.pi)
    b0_np = np.vstack([
        table_v,
        r_xhand.packed_vertices(Tr0, r_xhand.pinch_joints(0.0, wide=True, five_finger=True, capstan_curl=True), collision=True),
        l_xhand.packed_vertices(Tl0, l_xhand.pinch_joints(0.0, wide=True, five_finger=True, capstan_curl=True), collision=True),
    ]).astype(np.float32)
    body_pos = torch.as_tensor(b0_np, dtype=torch.float32, device=device)
    for _ in range(int(round(0.6 * hz))):
        solver.step(body_pos, body_pos)
    solver.state.velocity.zero_()
    solver.state.history = None
    solver.state.collision_snapshot = None

    settled_np = solver.state.positions.detach().cpu().numpy()
    stack_h_cm = float(settled_np[:, 1].max()) * 100.0
    x_lo = float(settled_np[:, 0].min())
    center_z = float(0.5 * (settled_np[:, 2].min() + settled_np[:, 2].max()))
    init_layer_x = np.array([float(settled_np[sl, 0].mean()) for sl in layer_slices])

    dt = 1.0 / hz
    R_pos, L_pos, R_pinch, L_pinch, R_yaw, L_yaw, phase, total_time = plan_pick_carry_hover_release(
        dt, x_lo=x_lo, center_z=center_z,
    )
    n_steps = len(phase)

    r_gpu_fk = r_xhand.build_gpu_fk(device, tight=False, wide=True, five_finger=True, capstan_curl=True)
    l_gpu_fk = l_xhand.build_gpu_fk(device, tight=False, wide=True, five_finger=True, capstan_curl=True)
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

    body_bufs = [body_pos.clone(), body_pos.clone()]
    body_bufs_wp = [from_torch(body_bufs[0], dtype=wp.vec3), from_torch(body_bufs[1], dtype=wp.vec3)]
    cur_idx = 0

    hover_step = int(round(3.25 * hz))
    hover_verts_np = None
    save_steps = sorted(set([min(n_steps - 1, int(round(k * hz / 30.0))) for k in range(int(round(total_time * 30.0)))] + [n_steps - 1]))
    save_step_set = set(save_steps)
    saved_cloth_gpu = torch.empty((len(save_steps), len(verts), 3), dtype=torch.float32, device=device) if save_rollout else None
    save_ptr = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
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

        low_mode = bool(phase[s] in (0, 4))
        solver.step(body_bufs[cur_idx], body_bufs[nxt_idx], use_low_iters=low_mode)
        cur_idx = nxt_idx

        bc = solver.state.body_contact
        with wp.ScopedStream(warp_stream(device), sync_enter=False, sync_exit=False):
            wp.launch(_reset_step_accum_kernel, dim=1, inputs=[fn_4_wp, step_pen_vc_wp], device=wp_dev)
            wp.launch(
                _eval_hand_metrics_kernel, dim=len(verts),
                inputs=[
                    from_torch(solver.state.positions, dtype=wp.vec3),
                    from_torch(bc.collision_points, dtype=wp.vec3),
                    from_torch(bc.collision_normals, dtype=wp.vec3),
                    int(rt_end), int(rf_end), int(lt_end),
                    float(phys.body_contact_radius), float(phys.body_contact_stiffness),
                    float(0.0022), int(phase[s]),
                    fn_4_wp, step_pen_vc_wp, max_deep_pen_wp, ph_max_y_wp,
                ],
                device=wp_dev,
            )
        if s == hover_step:
            hover_verts_np = solver.state.positions.detach().cpu().numpy().copy()
        if save_rollout and s in save_step_set:
            saved_cloth_gpu[save_ptr].copy_(solver.state.positions)
            save_ptr += 1

    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    final_np = solver.state.positions.detach().cpu().numpy()
    fn_hist = fn_hist_t.detach().cpu().numpy()
    fn_pinch_hist = fn_pinch_hist_t.detach().cpu().numpy()
    pinch_hist = pinch_hist_t.detach().cpu().numpy()

    # Evaluate each individual layer (0 = bottommost on table, N-1 = topmost)
    # Using grasped-edge vertices (first 3 X columns = [:57]) avoids drape-centroid bias on long hanging sheets
    hover_y_cm = []
    hover_dx_cm = []
    final_dx_cm = []
    held_mask = []
    landed_mask = []
    n_edge = 3 * 19
    for k, sl in enumerate(layer_slices):
        e0, e1 = sl.start, sl.start + n_edge
        hy = float(np.median(hover_verts_np[e0:e1, 1])) * 100.0
        hdx = float(np.median(hover_verts_np[e0:e1, 0] - settled_np[e0:e1, 0])) * 100.0
        fdx = float(np.median(final_np[e0:e1, 0] - settled_np[e0:e1, 0])) * 100.0
        hover_y_cm.append(round(hy, 1))
        hover_dx_cm.append(round(hdx, 1))
        final_dx_cm.append(round(fdx, 1))
        held = (hy >= 12.0) and (hdx >= 18.0)
        landed = fdx >= 14.0
        held_mask.append(held)
        landed_mask.append(landed)

    # Release tail force during retract (t = 4.0..4.55s)
    rel_s0, rel_s1 = int(round(4.0 * hz)), int(round(4.55 * hz))
    rel_tail_fn = float(fn_hist[rel_s0:rel_s1].max())
    final_fn = float(fn_hist[-1])
    carry_s0, carry_s1 = int(round(1.6 * hz)), int(round(3.3 * hz))
    peak_fn = float(fn_pinch_hist[carry_s0:carry_s1, 1].max())
    med_pinch_fn = float(np.median(fn_pinch_hist[carry_s0:carry_s1, 1]))
    tot4ch_peak = float(fn_hist[carry_s0:carry_s1].max())
    mean_pinch = float(pinch_hist[carry_s0:carry_s1, 1].mean())
    vis_pen_v = int(max_pen_vc_t.item())
    vis_pen_mm = float(max_deep_pen_t.item())  # kernel already records mm
    shatter_v = int((np.abs(final_np).max(axis=1) > 1.2).sum())
    sim_fps = (n_steps / wall) / (hz / 30.0)

    # Measure effective fingertip gap at mean_pinch
    q_m = l_xhand.pinch_joints(mean_pinch, wide=True, five_finger=True, capstan_curl=True)
    T_m = l_xhand.wrist_tf_for_pinch(np.zeros(3), yaw=+0.5 * np.pi)
    tips_m = l_xhand.fingertip_positions(T_m, q_m)
    jaw_gap_cm = float(abs(tips_m["thumb"][0] - tips_m["index"][0])) * 100.0

    res = {
        "n_layers": n_layers,
        "verts": len(verts),
        "stack_h_cm": round(stack_h_cm, 2),
        "held_count": int(sum(held_mask)),
        "landed_count": int(sum(landed_mask)),
        "all_held": bool(all(held_mask) and all(landed_mask)),
        "held_mask": "".join("1" if b else "." for b in held_mask),
        "hover_y_cm": hover_y_cm,
        "hover_dx_cm": hover_dx_cm,
        "final_dx_cm": final_dx_cm,
        "med_pinch_fn": round(med_pinch_fn, 2),
        "peak_fn": round(peak_fn, 2),
        "tot4ch_peak": round(tot4ch_peak, 1),
        "mean_pinch": round(mean_pinch, 3),
        "jaw_gap_cm": round(jaw_gap_cm, 2),
        "rel_tail_fn": round(rel_tail_fn, 2),
        "final_fn": round(final_fn, 2),
        "vis_pen_v": vis_pen_v,
        "vis_pen_mm": round(vis_pen_mm, 2),
        "sim_fps": round(sim_fps, 1),
    }

    if save_rollout and saved_cloth_gpu is not None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        npz_path = OUT_DIR / f"stack_{n_layers:02d}L_rollout.npz"
        np.savez_compressed(
            npz_path,
            cloth=saved_cloth_gpu.detach().cpu().numpy(),
            faces=faces,
            L_pos=L_pos[save_steps],
            L_pinch=pinch_hist[save_steps, 1],
            L_yaw=L_yaw[save_steps],
            fn=fn_hist[save_steps],
            phase=phase[save_steps],
            n_layers=n_layers,
        )
        res["rollout_npz"] = str(npz_path)

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="2,4,6,8,10,12")
    ap.add_argument("--fn-limit", type=float, default=8.0)
    ap.add_argument("--k-body", type=float, default=300.0)
    ap.add_argument("--body-radius", type=float, default=0.0040)
    ap.add_argument("--mu-pinch", type=float, default=2.5)
    ap.add_argument("--pinch-mu-scale", type=float, default=2.0)
    ap.add_argument("--save-rollout", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    layer_list = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    results = []
    print(f"=== Multi-Layer Cloth Grasping True-Newton Stress Test (fn_limit={args.fn_limit}N, k_body={args.k_body}, mu={args.mu_pinch}, pinch_mu_scale={args.pinch_mu_scale}) ===", flush=True)
    print(f"{'N':>3s} | {'Verts':>5s} | {'H_stk':>5s} | {'Held/N':>7s} | {'Land/N':>7s} | {'Layers(bot->top)':<16s} | {'Pinch':>5s} | {'Gap':>5s} | {'MedFn':>6s} | {'PkFn':>6s} | {'RelFn':>5s} | {'VisPen':>10s} | {'FPS':>5s}", flush=True)
    print("-" * 124, flush=True)
    for n in layer_list:
        r = run_single_n_layers(
            n,
            fn_limit=args.fn_limit,
            mu_pinch=args.mu_pinch,
            k_body=args.k_body,
            body_radius=args.body_radius,
            pinch_mu_scale=args.pinch_mu_scale,
            save_rollout=args.save_rollout,
        )
        results.append(r)
        print(
            f"{r['n_layers']:3d} | {r['verts']:5d} | {r['stack_h_cm']:4.1f}c | "
            f"{r['held_count']:3d}/{r['n_layers']:<3d} | {r['landed_count']:3d}/{r['n_layers']:<3d} | "
            f"{r['held_mask']:<16s} | {r['mean_pinch']:5.2f} | {r['jaw_gap_cm']:4.2f}c | "
            f"{r['med_pinch_fn']:5.2f}N | {r['peak_fn']:5.2f}N | {r['rel_tail_fn']:5.2f} | "
            f"{r['vis_pen_v']:2d}v/{r['vis_pen_mm']:4.2f}mm | {r['sim_fps']:5.1f}",
            flush=True,
        )
        # Print per-layer detail when partial drop happens so failure mode is crystal clear
        if not r["all_held"]:
            print(f"    -> hover_Y(cm) : {r['hover_y_cm']}", flush=True)
            print(f"    -> hover_dX(cm): {r['hover_dx_cm']}", flush=True)

    (OUT_DIR / "max_layers_results.json").write_text(json.dumps(results, indent=2))
    max_all = max((r["n_layers"] for r in results if r["all_held"] and r["rel_tail_fn"] < 1.0), default=0)
    print(f"\n>>> MAX 100%-HELD ZERO-STICKING LAYERS (True-Newton) = {max_all} layers <<<", flush=True)


if __name__ == "__main__":
    main()
