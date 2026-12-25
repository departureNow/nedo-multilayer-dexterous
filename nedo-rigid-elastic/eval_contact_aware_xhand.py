"""End-to-End Zero-Shot Real XHand 12-DOF High-Lift Cloth Folding Evaluation (100% Pure NeDO).

Zero external XPBD, zero vcycle_enhancer, zero vertex pinning.
Supports exact 4-way A/B ablation:
  A1: Pretrained 9-ch, frozen contact, no body CCD (baseline)
  A2: Pretrained 9-ch + watertight hull + intra-iter refresh + body CCD
  A3: Contact-Aware 24-ch + gate, frozen contact, no body CCD
  A4: Contact-Aware 24-ch + gate + watertight hull + intra-iter refresh + body CCD (Full)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pyvista as pv
import torch
from PIL import Image, ImageDraw

from paths import NEDO_ROOT
from paths import WORK_ROOT
for p in (str(NEDO_ROOT), str(WORK_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nedo.config import Material, PhysicsConfig, SolverConfig, resolve_device
from nedo.model import ModelBuilder
from contact_aware_nedo import DEFAULT_PRETRAINED, PureContactAwareNeDOSolver
from rigid_body import make_box_rigid_body
from run_dexterous_cloth_fold import (
    add_ur_arm,
    load_dexgarment_tclc018,
    load_font,
    plan_1mp4_highlift_trajectories,
)
from xhand_kinematics import XHandModel


def load_garment_true_3d(usd_path: str, scale: float = 0.0072, y0: float = 0.004):
    """Load real 3D DexGarmentLab USD largest connected component with TRUE 3D rest shape."""
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    m = None
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            break
    if m is None:
        raise RuntimeError(f"No UsdGeom.Mesh in {usd_path}")
    v = np.array(m.GetPointsAttr().Get(), dtype=np.float32) * scale
    counts = np.array(m.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    raw_idx = np.array(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if np.all(counts == 3):
        idx = raw_idx.reshape(-1, 3)
    else:
        tris = []
        off = 0
        for c in counts:
            for k in range(1, c - 1):
                tris.append([raw_idx[off], raw_idx[off + k], raw_idx[off + k + 1]])
            off += c
        idx = np.asarray(tris, dtype=np.int64)
    v3d = np.stack([v[:, 0], v[:, 2], v[:, 1]], axis=-1)
    faces = idx[:, [0, 2, 1]].copy()
    tm = trimesh.Trimesh(vertices=v3d, faces=faces, process=False)
    comps = tm.split(only_watertight=False)
    main = max(comps, key=lambda c: len(c.vertices))
    mv = np.asarray(main.vertices, dtype=np.float32).copy()
    mf = np.asarray(main.faces, dtype=np.int64).copy()
    mv[:, 0] -= 0.5 * (mv[:, 0].min() + mv[:, 0].max())
    mv[:, 2] -= 0.5 * (mv[:, 2].min() + mv[:, 2].max())
    mv[:, 1] -= mv[:, 1].min()
    mv[:, 1] += y0
    return mv, mf


def evaluate(args):
    device = resolve_device()
    if args.garment_usd:
        verts, faces = load_garment_true_3d(args.garment_usd, scale=0.0072, y0=0.004)
        garment_name = Path(args.garment_usd).parent.name
    elif args.true_3d_rest:
        from run_dexterous_cloth_fold import DEXGARMENT_TCLC018
        verts, faces = load_garment_true_3d(DEXGARMENT_TCLC018, scale=0.0072, y0=0.004)
        garment_name = "TCLC_018"
    else:
        verts, faces = load_dexgarment_tclc018(scale=0.0072, y0=0.004)
        garment_name = "TCLC_018"
    r_xhand = XHandModel("right", col_target_faces=110, watertight_hull=args.watertight)
    l_xhand = XHandModel("left", col_target_faces=110, watertight_hull=args.watertight)

    dt = 1.0 / 180.0 if args.smooth_cotton else 1.0 / 120.0
    total_time = 11.4
    n_steps = int(round(total_time / dt))
    save_stride = 6 if args.smooth_cotton else 4

    R_pos, L_pos, R_pinch, L_pinch, R_yaw, L_yaw, phase = plan_1mp4_highlift_trajectories(n_steps, dt)
    if args.flat_drop:
        # Release cleanly ABOVE the folded stack (open fingers at y_drop then lift straight up +12cm)
        # so open thumb/fingers NEVER dip into or hook the folded hem corner (FinalFn = 0.00 N!).
        for s_i in range(n_steps):
            t_i = s_i * dt
            for t0_p, arr_p, arr_c, y_drop in (
                (0.4, R_pos, R_pinch, 0.075),
                (3.8, L_pos, L_pinch, 0.075),
                (7.2, R_pos, R_pinch, 0.105),
                (7.2, L_pos, L_pinch, 0.105),
            ):
                tau = t_i - t0_p
                if 2.40 <= tau < 2.65:
                    w_d = min(1.0, (tau - 2.40) / 0.25)
                    arr_p[s_i, 1] = max(arr_p[s_i, 1], y_drop)
                    arr_c[s_i] = max(0.0, 1.0 - w_d)
                elif 2.65 <= tau < 2.90:
                    arr_c[s_i] = 0.0
                    s_ref = max(0, int(round((t0_p + 2.64) / dt)))
                    arr_p[s_i] = arr_p[s_ref]
                    arr_p[s_i, 1] = arr_p[s_ref, 1] + 0.12 * ((tau - 2.65) / 0.25)
    if args.safe_clearance:
        # Ensure open/closing XHand fingertips never plunge below the tabletop (y=0) and crush/tear cloth!
        # At pinch=0 -> min_y is target_y - 0.040m; at pinch=1 -> min_y is target_y - 0.0135m.
        for arr_p, arr_c in ((R_pos, R_pinch), (L_pos, L_pinch)):
            min_allow = 0.0155 + 0.025 * (1.0 - arr_c)
            arr_p[:, 1] = np.maximum(arr_p[:, 1], min_allow)

    if args.smooth_cotton:
        mat = Material(
            density=0.35,
            tri_ke=60.0,
            tri_ka=110.0,
            edge_ke=6.0e-3,
            friction=args.mu_finger,
            cloth_friction=0.50,
        )
        phys = PhysicsConfig(
            dt=dt,
            gravity=9.81,
            damping_rate=12.0,
            body_contact_radius=0.0030,
            body_contact_stiffness=260.0,
            cloth_contact_radius=0.0018,
            cloth_contact_stiffness=40.0,
            friction_eps=0.010,
        )
    else:
        mat = Material(
            density=0.20,
            tri_ke=15.0,
            tri_ka=28.0,
            edge_ke=1.0e-3,
            friction=args.mu_finger,
            cloth_friction=0.75,
        )
        phys = PhysicsConfig(
            dt=dt,
            gravity=9.81,
            damping_rate=3.0,
            body_contact_radius=0.0050,
            body_contact_stiffness=1000.0,
            cloth_contact_radius=0.0018,
            cloth_contact_stiffness=120.0,
            friction_eps=args.friction_eps,
        )
    solv = SolverConfig(
        iterations=args.iters,
        cuda_graph=True,
        reuse_contacts=True,
        dat=True,
        query_radius=0.012,
        dat_gamma=0.85,
        filter_rings=2,
    )

    model = ModelBuilder(
        torch.as_tensor(verts, dtype=torch.float32, device=device),
        torch.as_tensor(faces, dtype=torch.long, device=device),
    ).build(mat, phys, filter_rings=solv.filter_rings)

    table_rb = make_box_rigid_body("table", (1.60, 0.04, 1.20), (0.0, -0.02, 0.0), mass=1000.0, mode="static", subdivisions=2, device=device)
    table_v = table_rb.world_vertices().detach().cpu().numpy()
    table_f = table_rb.faces.detach().cpu().numpy().astype(np.int32)
    n_tv = len(table_v)
    n_rv = sum(len(r_xhand.col_verts[k]) for k in r_xhand.col_link_order)
    all_faces_np = np.vstack([
        table_f,
        r_xhand.col_packed_faces + n_tv,
        l_xhand.col_packed_faces + n_tv + n_rv,
    ]).astype(np.int32)
    body_faces_t = torch.as_tensor(all_faces_np, dtype=torch.int32, device=device)

    def pack_body_col(step_idx: int):
        Tr = r_xhand.wrist_tf_for_pinch(R_pos[step_idx], yaw=R_yaw[step_idx])
        Tl = l_xhand.wrist_tf_for_pinch(L_pos[step_idx], yaw=L_yaw[step_idx])
        qr = r_xhand.pinch_joints(R_pinch[step_idx])
        ql = l_xhand.pinch_joints(L_pinch[step_idx])
        vr = r_xhand.packed_vertices(Tr, qr, collision=True)
        vl = l_xhand.packed_vertices(Tl, ql, collision=True)
        return np.vstack([table_v, vr, vl]).astype(np.float32), Tr, Tl, qr, ql

    b0_np, _, _, _, _ = pack_body_col(0)
    body_pos = torch.as_tensor(b0_np, dtype=torch.float32, device=device)

    n_comp = 1 + len(r_xhand.col_link_order) + len(l_xhand.col_link_order)
    body_mu = [args.mu_table] + [args.mu_finger] * (n_comp - 1)

    custom_net = None
    if args.robust_rms_zeroinit:
        from nedo.config import load_checkpoint
        from nedo.nn.network import LearnedOptimizer
        ck = load_checkpoint(DEFAULT_PRETRAINED)
        custom_net = LearnedOptimizer.from_pretrained_9ch(ck["network"], in_channels=24, per_vertex_gate=True).to(device).eval()

    solver = PureContactAwareNeDOSolver(
        model,
        body_faces_t,
        network=custom_net,
        weights_path=args.weights,
        solver_config=solv,
        body_mu=body_mu,
        refresh_every=args.refresh_every,
        body_ccd=args.body_ccd,
        lagged_load=args.lagged_load,
    )

    print(
        f"=== 100% Pure Contact-Aware NeDO Eval [{args.tag}] ===\n"
        f"  weights={Path(args.weights).name} (contact_aware={solver.contact_aware}, fused={solver.use_fused})\n"
        f"  mu_finger={args.mu_finger}, mu_table={args.mu_table}, eps={args.friction_eps} | "
        f"refresh_every={args.refresh_every}, body_ccd={args.body_ccd}, lagged_load={args.lagged_load}, watertight={args.watertight}",
        flush=True,
    )

    # Pre-settle flat on table (true 3D garment needs ~360 steps / 2.0s natural gravity drape!)
    pre_steps = 360 if (args.true_3d_rest or args.garment_usd) else 18
    for _ in range(pre_steps):
        solver.step(body_pos, body_pos)
    p_pre = solver.state.positions
    p_pre[:, 0].sub_(0.5 * (p_pre[:, 0].min() + p_pre[:, 0].max()))
    p_pre[:, 2].sub_(0.5 * (p_pre[:, 2].min() + p_pre[:, 2].max()))
    solver.state.velocity.zero_()
    solver.state.history = None
    solver.state.collision_snapshot = None
    print(
        f"  Pre-settle ({pre_steps} steps) done: span={float(p_pre[:,0].max()-p_pre[:,0].min()):.3f}x"
        f"{float(p_pre[:,2].max()-p_pre[:,2].min()):.3f}m, max_y={float(p_pre[:,1].max())*100:.2f}cm",
        flush=True,
    )

    saved_cloth, saved_r_vis, saved_l_vis, saved_r_wr, saved_l_wr, saved_ph, saved_fn, saved_fps = [], [], [], [], [], [], [], []
    step_ms_list = []
    phase_max_y = {1: 0.0, 2: 0.0, 3: 0.0}
    phase_peak_fn = {1: 0.0, 2: 0.0, 3: 0.0}
    nan_steps = 0

    t_wall0 = time.perf_counter()
    for s in range(n_steps):
        t = s * dt
        bn_np, Tr, Tl, qr, ql = pack_body_col(s)
        b_next = torch.as_tensor(bn_np, dtype=torch.float32, device=device)
        info = solver.step(body_pos, b_next)
        body_pos = b_next

        if torch.isnan(solver.state.positions).any():
            nan_steps += 1
            break

        bc = solver.state.body_contact
        pts, nrms = bc.collision_points, bc.collision_normals
        gap = ((solver.state.positions.unsqueeze(1) - pts) * nrms).sum(dim=-1)
        is_hand = (pts[:, :, 1] > 0.005) & (nrms.norm(dim=-1) > 0.5) & (gap < phys.body_contact_radius)
        fn_hands = float((phys.body_contact_stiffness * (phys.body_contact_radius - gap).clamp_min(0.0) * is_hand.float()).sum().item())

        ph = int(phase[s])
        if ph in phase_max_y:
            my = float(solver.state.positions[:, 1].max().item())
            if my > phase_max_y[ph]:
                phase_max_y[ph] = my
            if fn_hands > phase_peak_fn[ph]:
                phase_peak_fn[ph] = fn_hands

        if s >= 5:
            step_ms_list.append(float(info["step_ms"]))

        if s % save_stride == 0 or s == n_steps - 1:
            saved_cloth.append(solver.state.positions.detach().cpu().numpy().astype(np.float32))
            saved_r_vis.append(r_xhand.packed_vertices(Tr, qr, collision=False))
            saved_l_vis.append(l_xhand.packed_vertices(Tl, ql, collision=False))
            saved_r_wr.append(Tr[:3, 3].astype(np.float32))
            saved_l_wr.append(Tl[:3, 3].astype(np.float32))
            saved_ph.append(ph)
            saved_fn.append(fn_hands)
            rec = float(np.mean(step_ms_list[-save_stride:])) if step_ms_list else float(info["step_ms"])
            saved_fps.append(1000.0 / max(rec, 1e-3))

        if s % 180 == 0 or s == n_steps - 1:
            cp = solver.state.positions.detach().cpu().numpy()
            w_x = float(cp[:, 0].max() - cp[:, 0].min())
            w_z = float(cp[:, 2].max() - cp[:, 2].min())
            cx = float(cp[:, 0].mean()); cz = float(cp[:, 2].mean()); my = float(cp[:, 1].max())
            print(f"  t={t:5.2f}s (P{ph}) | span X={w_x:.3f}m Z={w_z:.3f}m | com=({cx:+.2f},{cz:+.2f}) max_y={my:.3f}m | Fn={fn_hands:5.1f}N | {info['step_ms']:.2f}ms", flush=True)

    wall_s = time.perf_counter() - t_wall0
    mean_ms = float(np.mean(step_ms_list)) if step_ms_list else 0.0
    mean_fps = 1000.0 / max(mean_ms, 1e-3)
    c0, c_end = saved_cloth[0], saved_cloth[-1]
    span0 = (float(c0[:, 0].max() - c0[:, 0].min()), float(c0[:, 2].max() - c0[:, 2].min()))
    span1 = (float(c_end[:, 0].max() - c_end[:, 0].min()), float(c_end[:, 2].max() - c_end[:, 2].min()))
    arr_c = np.stack(saved_cloth, axis=0)
    settle_acc = np.linalg.norm(arr_c[-10:] - 2.0 * arr_c[-11:-1] + arr_c[-12:-2], axis=-1) * 1000.0 if len(arr_c) >= 12 else np.zeros(1)
    max_y_end = float(arr_c[-1, :, 1].max())

    print(
        f"[SUMMARY {args.tag}] FPS={mean_fps:.1f} ({mean_ms:.2f}ms) | NaN={nan_steps} | "
        f"Span {span0[0]:.3f}x{span0[1]:.3f}m -> {span1[0]:.3f}x{span1[1]:.3f}m | "
        f"LiftMaxY P1={phase_max_y[1]*100:.1f}cm P2={phase_max_y[2]*100:.1f}cm P3={phase_max_y[3]*100:.1f}cm | "
        f"FinalMaxY={max_y_end*100:.1f}cm | FinalFn={saved_fn[-1]:.2f}N | Jitter={float(settle_acc.mean()):.3f}mm",
        flush=True,
    )

    if args.sim_only or nan_steps > 0:
        return

    out_dir = WORK_ROOT / "outputs" / "contact_aware_nedo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{args.tag}.mp4"
    out_key = out_dir / f"{args.tag}_keyframes.png"

    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=(1200, 840), lighting="none")
    pl.set_background("#2b3a4a")
    pl.enable_anti_aliasing("msaa")
    # Studio lighting: single clean overhead key light casting natural shadow + soft headlight fill + SSAO
    key_light = pv.Light(position=(0.6, 2.4, -0.7), focal_point=(0.0, 0.0, 0.0), color=(1.0, 0.98, 0.95), intensity=1.10)
    fill_light = pv.Light(light_type="headlight", color=(0.88, 0.93, 1.0), intensity=0.45)
    pl.add_light(key_light)
    pl.add_light(fill_light)
    try:
        pl.enable_shadows()
    except Exception:
        pass
    try:
        pl.enable_ssao(radius=0.06, bias=0.004, kernel_size=64, blur=True)
    except Exception:
        pass
    pl.camera_position = [(0.0, 1.56, -0.74), (0.0, 0.0, 0.06), (0.0, 0.0, 1.0)]

    table_plane = pv.Plane(center=(0.0, 0.0, 0.05), direction=(0.0, 1.0, 0.0), i_size=2.4, j_size=2.0, i_resolution=24, j_resolution=24)
    grid_lines = [pv.Line((gx, 0.0008, -0.9), (gx, 0.0008, 1.0)) for gx in np.arange(-1.0, 1.01, 0.22)]
    grid_lines += [pv.Line((-1.1, 0.0008, gz), (1.1, 0.0008, gz)) for gz in np.arange(-0.88, 1.01, 0.22)]
    grid_mesh = pv.MultiBlock(grid_lines).combine()

    # Procedural heather-cotton knit micro-grain on rest coordinates (eliminates flat plastic CG look!)
    rng_tex = np.random.default_rng(7)
    base_rgb = np.array([218.0, 98.0, 42.0], dtype=np.float32)  # natural matte terracotta cotton
    weave = (
        np.sin(verts[:, 0] * 380.0) * np.sin(verts[:, 2] * 380.0) * 6.0
        + rng_tex.normal(0.0, 5.5, size=len(verts)).astype(np.float32)
    )
    cloth_rgb = np.clip(base_rgb[None, :] + weave[:, None], 0, 255).astype(np.uint8)

    cf_pv = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces.astype(np.int32)]).ravel()
    rf_pv = np.hstack([np.full((len(r_xhand.vis_packed_faces), 1), 3, dtype=np.int32), r_xhand.vis_packed_faces]).ravel()
    lf_pv = np.hstack([np.full((len(l_xhand.vis_packed_faces), 1), 3, dtype=np.int32), l_xhand.vis_packed_faces]).ravel()

    fonts = {"hdr": load_font(17, True), "hud": load_font(14, True), "foot": load_font(13, False)}
    writer = imageio_ffmpeg.write_frames(str(out_mp4), (1200, 900), fps=30.0, codec="libx264", quality=8, output_params=["-pix_fmt", "yuv420p"])
    writer.send(None)

    ph_labels = {
        0: "Phase 0: Ready on Table",
        1: "Phase 1: Right XHand High-Lift Fold Right Sleeve",
        2: "Phase 2: Left XHand High-Lift Fold Left Sleeve",
        3: "Phase 3: Dual XHand High-Lift Half-Fold Shirt",
        4: "Phase 4: Folded Shirt Settled",
    }

    n_fr = len(saved_cloth)
    key_idxs = np.linspace(0, n_fr - 1, 6, dtype=int).tolist()
    key_imgs = []
    R_sh = np.array([+0.38, 0.36, +0.62], dtype=np.float64)
    L_sh = np.array([-0.38, 0.36, +0.62], dtype=np.float64)

    for fi in range(n_fr):
        t_s = fi / 30.0
        pl.clear_actors()
        pl.add_mesh(table_plane, color="#395c78", specular=0.04, diffuse=0.90, ambient=0.22)
        pl.add_mesh(grid_mesh, color="#9fb6c9", line_width=1.2, opacity=0.45)
        cm = pv.PolyData(saved_cloth[fi], cf_pv)
        cm["rgb"] = cloth_rgb
        cm.compute_normals(cell_normals=False, point_normals=True, inplace=True)
        pl.add_mesh(cm, scalars="rgb", rgb=True, smooth_shading=True, specular=0.02, diffuse=0.88, ambient=0.18)
        add_ur_arm(pl, R_sh, saved_r_wr[fi].astype(np.float64), +1.0)
        add_ur_arm(pl, L_sh, saved_l_wr[fi].astype(np.float64), -1.0)
        pl.add_mesh(pv.PolyData(saved_r_vis[fi], rf_pv), color="#1f2937", smooth_shading=True, specular=0.35, specular_power=25)
        pl.add_mesh(pv.PolyData(saved_l_vis[fi], lf_pv), color="#1f2937", smooth_shading=True, specular=0.35, specular_power=25)

        img = pl.screenshot(return_img=True)
        canvas = Image.new("RGB", (1200, 900), (15, 23, 42))
        canvas.paste(Image.fromarray(img), (0, 32))
        dr = ImageDraw.Draw(canvas, "RGBA")
        dr.text((14, 7), f"100% Pure Contact-Aware NeDO + Real XHand | {ph_labels[saved_ph[fi]]} ({t_s:.1f}s / {total_time:.1f}s)", fill=(248, 250, 252, 255), font=fonts["hdr"])
        dr.rounded_rectangle([875, 42, 1188, 106], radius=6, fill=(15, 23, 42, 215), outline=(56, 189, 148, 220), width=2)
        dr.text((888, 49), f"NeDO Solver: {saved_fps[fi]:5.1f} FPS (Mean {mean_fps:.1f})", fill=(74, 242, 161, 255), font=fonts["hud"])
        dr.text((888, 74), f"XHand Pinch Fn: {saved_fn[fi]:5.1f} N | 0 Pinned", fill=(226, 232, 240, 255), font=fonts["hud"])
        dr.text((14, 876), f"100% Pure NeDO (Zero XPBD, 0 Pinned) | {garment_name} ({len(verts)}V/{len(faces)}F, mu_finger={args.mu_finger:.0f}, mu_table={args.mu_table:.2f})", fill=(148, 163, 184, 255), font=fonts["foot"])

        writer.send(np.asarray(canvas, dtype=np.uint8))
        if fi in key_idxs:
            key_imgs.append(canvas.resize((540, 405), Image.Resampling.LANCZOS))

    writer.close()
    pl.close()
    if len(key_imgs) >= 6:
        grid = Image.new("RGB", (540 * 3, 405 * 2))
        for k, im in enumerate(key_imgs[:6]):
            grid.paste(im, ((k % 3) * 540, (k // 3) * 405))
        grid.save(out_key)
    print(f"Saved video: {out_mp4}\nSaved keyframes: {out_key}", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=str, default=str(DEFAULT_PRETRAINED))
    p.add_argument("--tag", type=str, default="eval")
    p.add_argument("--mu-finger", type=float, default=25.0)
    p.add_argument("--mu-table", type=float, default=0.6)
    p.add_argument("--friction-eps", type=float, default=0.002)
    p.add_argument("--iters", type=int, default=14)
    p.add_argument("--refresh-every", type=int, default=4)
    p.add_argument("--body-ccd", action="store_true", default=True)
    p.add_argument("--no-body-ccd", dest="body_ccd", action="store_false")
    p.add_argument("--lagged-load", action="store_true", default=False)
    p.add_argument("--watertight", action="store_true", default=True)
    p.add_argument("--no-watertight", dest="watertight", action="store_false")
    p.add_argument("--safe-clearance", action="store_true", default=True)
    p.add_argument("--no-safe-clearance", dest="safe_clearance", action="store_false")
    p.add_argument("--flat-drop", action="store_true", default=False)
    p.add_argument("--smooth-cotton", action="store_true", default=False)
    p.add_argument("--true-3d-rest", action="store_true", default=False)
    p.add_argument("--garment-usd", type=str, default="")
    p.add_argument("--robust-rms-zeroinit", action="store_true", default=False)
    p.add_argument("--sim-only", action="store_true", default=False)
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
