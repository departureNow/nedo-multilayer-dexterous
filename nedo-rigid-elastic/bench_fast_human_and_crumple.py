"""Extreme stress-test suite for Pure NeDO:
  Part A: Fast-moving dressed human (kick 1x/2x/3x; basketball 3-layer sprint + sudden stop 5/10/20 m/s)
          comparing Kinematic Solver vs JointBody (BodyDAT).
  Part B: Extreme cloth crumpling into a tight ball + release (50x50 fine sheet + real 3D T-shirt TNLC_042)
          ablating DAT OFF / Kinematic+Ring2 / Kinematic+SmallBuf / JointBody+Ring2 / JointBody+Ring1.

All cases are audited by GPU ExactIntersectionAuditor (exact non-adjacent & shared-1-vertex tri-tri
self-intersection + exact cloth-body tri-tri intersection + watertight parity inside-body depth).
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

import paths as _paths
_paths.ensure_sys_paths()
ROOT = _paths.BUNDLE_ROOT.parent

from nedo import LearnedOptimizer, ModelBuilder, Solver, State
from nedo.collision.joint import JointBodyConfig
from nedo.collision.topology import mesh_topology
from nedo.config import Config, Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint
from nedo.energy import StitchEnergy
from nedo.scene import Scene, attachment_targets
from nedo.solver.joint_body import JointBody
from nedo.state import Control
from infer import load_plan_and_scene, reorder_scene, with_scene_constraints

from exact_intersection_audit import ExactIntersectionAuditor

WEIGHTS_PATH = _paths.DEFAULT_PRETRAINED_CKPT
OUT_DIR = _paths.WORK_ROOT / "outputs/fast_human_crumple"
TSHIRT_USD = _paths.DEX_GARMENT_DIR / "Tops/NoCollar_Lsleeve_FrontClose/TNLC_042/TNLC_042_obj.usd"


def load_network(device: torch.device) -> LearnedOptimizer:
    weights = inference_weights(load_checkpoint(WEIGHTS_PATH))
    net = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    net.load_state_dict(weights["network"])
    return net


def edge_strain_stats(positions: torch.Tensor, model) -> tuple[float, float]:
    ratio = model.edge_ratios(positions)
    max_ratio = float(ratio.max().item())
    bad_frac = float(((ratio > 1.25) | (ratio < 0.75)).float().mean().item())
    return max_ratio, bad_frac


def hash_buffer_stats(detector) -> dict:
    out = {"vt_max_row": 0, "ee_max_row": 0, "vt_dropped": 0, "ee_dropped": 0}
    if detector is None:
        return out
    q = getattr(detector, "captured_query", None)
    for key in ("vt", "ee"):
        buf = detector.buffers.get(key)
        if buf is None:
            continue
        _, counts = buf
        if counts.numel() == 0:
            continue
        out[f"{key}_max_row"] = int(counts.max().item())
        limit = getattr(q, key).limit if q is not None else None
        if limit is not None:
            out[f"{key}_dropped"] = int((counts - limit).clamp_min(0).sum().item())
    return out


# ---------------------------------------------------------------------------
# Part A: Fast-moving dressed human benchmarks
# ---------------------------------------------------------------------------

def body_edge_strain_max(actual: torch.Tensor, target: torch.Tensor, body_edges: torch.Tensor) -> float:
    if len(body_edges) == 0:
        return 1.0
    l_act = (actual[body_edges[:, 1]] - actual[body_edges[:, 0]]).norm(dim=-1)
    l_tgt = (target[body_edges[:, 1]] - target[body_edges[:, 0]]).norm(dim=-1).clamp_min(1e-5)
    return float((l_act / l_tgt).max().item())


def run_human_case(
    name: str,
    config_yaml: Path,
    network: LearnedOptimizer,
    *,
    use_joint_body: bool,
    speed_scale: float = 1.0,
    sprint_vmax: float = 0.0,
    duration_s: float | None = None,
    dt_override: float | None = None,
    iterations_override: int | None = None,
    filter_rings_override: int | None = None,
    jb_overrides: dict | None = None,
    audit_every: int = 30,
    snapshot_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda")
    plan, config, scene = load_plan_and_scene(config_yaml, device)
    if dt_override is not None:
        config = replace(config, physics=replace(config.physics, dt=dt_override))
    if iterations_override is not None:
        config = replace(config, solver=replace(config.solver, iterations=iterations_override))
    if filter_rings_override is not None:
        config = replace(config, solver=replace(config.solver, filter_rings=filter_rings_override))

    orig_faces = scene.faces
    perm, inv_perm = reorder_scene(scene)
    if plan.get("exclude_hand_contact") and scene.body_faces_without_hands is not None:
        collision_faces = scene.body_faces_without_hands
    else:
        collision_faces = scene.body_faces
    body_edges, _, _ = mesh_topology(collision_faces)

    model = ModelBuilder(
        scene.rest,
        scene.faces,
        pinned=scene.pin_mask,
        stitches=(scene.stitch_indices, scene.stitch_ratios),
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
            # Smooth ramp-up [0, 0.45s], cruise [0.45, 0.95s], violent sudden stop [0.95, 1.05s], coast [1.05, end]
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
    joint_body = None
    if use_joint_body:
        jb_cfg_dict = dict(plan.get("body_motion") or {})
        if not jb_cfg_dict:
            jb_cfg_dict = {"refresh_interval": None, "pair_contact_stiffness": 1000.0, "pair_contact_radius": 0.002}
        if jb_overrides:
            jb_cfg_dict.update(jb_overrides)
        joint_body = JointBody(
            solver,
            previous_body,
            collision_faces,
            JointBodyConfig(**jb_cfg_dict),
            scene.targets if has_att else None,
        )

    dt = config.physics.dt
    max_t = float(scene.times[-1] - scene.times[0]) / speed_scale
    if duration_s is not None:
        max_t = min(max_t, duration_s)
    steps = int(math.floor(max_t / dt + 1e-7))

    state = State(scene.positions.clone(), scene.velocity.clone())
    auditor = ExactIntersectionAuditor(orig_faces, collision_faces)

    def to_orig(pos: torch.Tensor) -> torch.Tensor:
        return pos[inv_perm] if inv_perm is not None else pos

    # Audit frame 0
    s0 = auditor.audit_self(to_orig(state.positions))
    b0 = auditor.audit_body(to_orig(state.positions), previous_body, check_parity=True)

    history = []
    worst_snap = None
    worst_score = -1
    t_start = time.perf_counter()
    nan_detected = False

    max_body_v = 0.0
    max_body_lag_mm = 0.0
    max_body_p99_lag_mm = 0.0
    max_body_edge_strain = 1.0
    max_self_non_adj = s0["non_adj_pairs"]
    max_self_sh1 = s0["shared_vert_pairs"]
    max_body_tri = b0["cloth_body_tri_pairs"]
    max_inside_v = b0["inside_verts"]
    max_inside_mm = b0["max_inside_depth_mm"]
    max_edge_strain = 1.0
    max_bad_edge = 0.0
    max_vt_row = 0
    max_ee_row = 0
    total_vt_drop = 0
    total_ee_drop = 0

    for frame in range(1, steps + 1):
        t = frame * dt
        target_body = body_at_modified(t)
        step_v = float((target_body - previous_body).norm(dim=-1).max().item() / dt)
        if step_v > max_body_v:
            max_body_v = step_v

        pins = scene.pins_at(min(t * speed_scale, float(scene.times[-1]))).to(device) if solver.has_pins else None
        att = scene.targets(target_body) if has_att and joint_body is None else None
        ctrl = Control(previous_body, target_body, pins, att)

        with torch.no_grad():
            if joint_body is None:
                solver.step(state, ctrl, compute_energy=False)
                actual_body = target_body
            else:
                joint_body.step(state, ctrl, compute_energy=False)
                actual_body = joint_body.positions
        previous_body = target_body

        if not torch.isfinite(state.positions).all():
            nan_detected = True
            print(f"[{name}] NaN detected at frame {frame} (t={t:.3f}s)!", flush=True)
            break

        if frame % audit_every == 0 or frame == steps:
            orig_pos = to_orig(state.positions)
            rs = auditor.audit_self(orig_pos)
            rb = auditor.audit_body(orig_pos, actual_body, check_parity=True)
            lag_vec = (actual_body - target_body).norm(dim=-1) * 1000.0 if joint_body is not None else None
            lag_mm = float(lag_vec.max().item()) if lag_vec is not None else 0.0
            p99_lag_mm = float(torch.quantile(lag_vec, 0.99).item()) if lag_vec is not None else 0.0
            bstr = body_edge_strain_max(actual_body, target_body, body_edges) if joint_body is not None else 1.0
            emax, ebad = edge_strain_stats(state.positions, model)
            det = joint_body.joint.detector if joint_body is not None else solver.detector
            hstats = hash_buffer_stats(det)

            max_body_lag_mm = max(max_body_lag_mm, lag_mm)
            max_body_p99_lag_mm = max(max_body_p99_lag_mm, p99_lag_mm)
            max_body_edge_strain = max(max_body_edge_strain, bstr)
            max_self_non_adj = max(max_self_non_adj, rs["non_adj_pairs"])
            max_self_sh1 = max(max_self_sh1, rs["shared_vert_pairs"])
            max_body_tri = max(max_body_tri, rb["cloth_body_tri_pairs"])
            max_inside_v = max(max_inside_v, rb["inside_verts"])
            max_inside_mm = max(max_inside_mm, rb["max_inside_depth_mm"])
            max_edge_strain = max(max_edge_strain, emax)
            max_bad_edge = max(max_bad_edge, ebad)
            max_vt_row = max(max_vt_row, hstats["vt_max_row"])
            max_ee_row = max(max_ee_row, hstats["ee_max_row"])
            total_vt_drop += hstats["vt_dropped"]
            total_ee_drop += hstats["ee_dropped"]

            row = {
                "frame": frame,
                "t": round(t, 4),
                "body_v": round(step_v, 2),
                "self_non_adj": rs["non_adj_pairs"],
                "self_sh1": rs["shared_vert_pairs"],
                "body_tri": rb["cloth_body_tri_pairs"],
                "inside_verts": rb["inside_verts"],
                "inside_mm": round(rb["max_inside_depth_mm"], 2),
                "body_lag_mm": round(lag_mm, 2),
                "body_p99_lag_mm": round(p99_lag_mm, 2),
                "body_edge_strain": round(bstr, 3),
                "edge_max": round(emax, 3),
                "bad_edge": round(ebad, 5),
                "vt_max_row": hstats["vt_max_row"],
                "ee_max_row": hstats["ee_max_row"],
                "vt_drop": hstats["vt_dropped"],
                "ee_drop": hstats["ee_dropped"],
            }
            history.append(row)

            score = rb["cloth_body_tri_pairs"] * 2 + rs["non_adj_pairs"] * 5 + int(lag_mm * 10)
            if snapshot_dir is not None and score > worst_score:
                worst_score = score
                worst_snap = {
                    "frame": frame,
                    "t": t,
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
        np.savez_compressed(snapshot_dir / f"{name}_worst.npz", **worst_snap)

    summary = {
        "name": name,
        "mode": "JointBody(BodyDAT)" if use_joint_body else "Kinematic",
        "steps": state.frame,
        "dt": dt,
        "speed_scale": speed_scale,
        "sprint_vmax": sprint_vmax,
        "peak_body_v_ms": round(max_body_v, 2),
        "init_self_non_adj": s0["non_adj_pairs"],
        "init_body_tri": b0["cloth_body_tri_pairs"],
        "max_self_non_adj": max_self_non_adj,
        "max_self_sh1": max_self_sh1,
        "final_self_non_adj": history[-1]["self_non_adj"] if history else s0["non_adj_pairs"],
        "max_body_tri": max_body_tri,
        "final_body_tri": history[-1]["body_tri"] if history else b0["cloth_body_tri_pairs"],
        "max_inside_verts": max_inside_v,
        "max_inside_mm": round(max_inside_mm, 2),
        "max_body_lag_mm": round(max_body_lag_mm, 2),
        "max_body_p99_lag_mm": round(max_body_p99_lag_mm, 2),
        "final_body_lag_mm": history[-1]["body_lag_mm"] if history else 0.0,
        "max_body_edge_strain": round(max_body_edge_strain, 3),
        "max_edge_strain": round(max_edge_strain, 3),
        "max_bad_edge": round(max_bad_edge, 5),
        "max_vt_row": max_vt_row,
        "max_ee_row": max_ee_row,
        "total_vt_drop": total_vt_drop,
        "total_ee_drop": total_ee_drop,
        "nan": nan_detected,
        "fps": round(fps, 1),
        "elapsed_s": round(elapsed, 1),
        "history": history,
    }
    print(
        f"[PART A] {name:28s} | v_max={summary['peak_body_v_ms']:5.1f}m/s | "
        f"Self(nonAdj/sh1)={summary['max_self_non_adj']:4d}/{summary['max_self_sh1']:3d} | "
        f"BodyTri={summary['max_body_tri']:5d} InV={summary['max_inside_verts']:4d}({summary['max_inside_mm']:5.1f}mm) | "
        f"Lag(max/p99/fin)={summary['max_body_lag_mm']:5.1f}/{summary['max_body_p99_lag_mm']:5.1f}/{summary['final_body_lag_mm']:4.1f}mm | "
        f"BStr={summary['max_body_edge_strain']:.2f} Str={summary['max_edge_strain']:.2f} | "
        f"FPS={summary['fps']:.1f}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Part B: Extreme Cloth Crumpling into a Tight Ball + Release
# ---------------------------------------------------------------------------

def make_grid_cloth(nx: int = 50, ny: int = 50, size: float = 0.50, center_y: float = 0.30, seed: int = 42):
    """Create a finely triangulated square cloth sheet with tiny asymmetric ripples to trigger natural crumpling."""
    xs = np.linspace(-size * 0.5, size * 0.5, nx, dtype=np.float32)
    zs = np.linspace(-size * 0.5, size * 0.5, ny, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    rest = np.stack([gx, np.full_like(gx, center_y), gz], axis=-1).reshape(-1, 3)

    # Small smooth asymmetric ripple in initial positions so 6-wall crush buckles into chaotic 3D folds
    rng = np.random.default_rng(seed)
    wave = (
        0.004 * np.sin(3.7 * np.pi * gx / size + 0.4) * np.cos(2.3 * np.pi * gz / size - 0.2)
        + 0.002 * np.sin(6.1 * np.pi * gz / size + 1.1)
        + rng.uniform(-0.0006, 0.0006, size=gx.shape).astype(np.float32)
    )
    init_pos = rest.copy()
    init_pos[:, 1] += wave.reshape(-1)

    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v01 = i * ny + (j + 1)
            v11 = (i + 1) * ny + (j + 1)
            if (i + j) % 2 == 0:
                faces.append([v00, v01, v11])
                faces.append([v00, v11, v10])
            else:
                faces.append([v00, v01, v10])
                faces.append([v10, v01, v11])
    return rest, init_pos, np.asarray(faces, dtype=np.int64)


def load_usd_garment(usd_path: Path, target_span: float = 0.52, center_y: float = 0.30):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    pts_list = []
    faces_list = []
    offset = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
            if len(pts) == 0 or len(indices) == 0:
                continue
            pts_list.append(pts)
            idx = 0
            for c in counts:
                poly = indices[idx : idx + c]
                for k in range(1, c - 1):
                    faces_list.append([poly[0] + offset, poly[k] + offset, poly[k + 1] + offset])
                idx += c
            offset += len(pts)
    verts = np.concatenate(pts_list, axis=0)
    faces = np.asarray(faces_list, dtype=np.int64)
    # Remove degenerate/duplicate vertices if needed; keep clean watertight scaling
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    span = float((vmax - vmin).max())
    scale = target_span / max(span, 1e-6)
    verts = (verts - 0.5 * (vmin + vmax)) * scale
    # Place flat in XZ plane (lay T-shirt horizontally along XZ so height is Y)
    ext = verts.max(axis=0) - verts.min(axis=0)
    thin_axis = int(np.argmin(ext))
    if thin_axis == 2:
        # swap Y and Z
        verts = verts[:, [0, 2, 1]].copy()
        faces = faces[:, [0, 2, 1]].copy()
    elif thin_axis == 0:
        verts = verts[:, [1, 0, 2]].copy()
        faces = faces[:, [0, 2, 1]].copy()
    verts[:, 1] += center_y
    return verts.astype(np.float32), verts.astype(np.float32).copy(), faces


def make_subdivided_box(sx: float, sy: float, sz: float, segs: int = 4):
    """Create a watertight triangulated box subdivided into `segs` along its 2 largest axes (keeps faces small for hash grid)."""
    # Use trimesh box then subdivide or build exact 6-face grid
    import trimesh

    m = trimesh.creation.box(extents=[sx, sy, sz])
    # Subdivide until max edge <= 0.14m so spatial hash grid doesn't push to oversized large-face path
    for _ in range(3):
        v, f = m.vertices, m.faces
        e0 = np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=-1).max()
        e1 = np.linalg.norm(v[f[:, 2]] - v[f[:, 1]], axis=-1).max()
        e2 = np.linalg.norm(v[f[:, 0]] - v[f[:, 2]], axis=-1).max()
        if max(e0, e1, e2) <= 0.12:
            break
        m = m.subdivide()
    return np.asarray(m.vertices, dtype=np.float32), np.asarray(m.faces, dtype=np.int64)


class SixWallCrumpler:
    """6 watertight rigid plates that converge inward to crush cloth into a tight wad, apply eccentric
    shearing/rubbing + twist, hold under compression, then smoothly retract 5 plates so the crumpled ball
    drops onto the bottom plate and tries to relax."""

    def __init__(
        self,
        *,
        center_y: float = 0.30,
        start_half_xz: float = 0.30,
        start_half_y: float = 0.25,
        end_half_xz: float = 0.055,
        end_half_y: float = 0.055,
        crush_end_s: float = 0.65,
        hold_end_s: float = 0.85,
        retract_end_s: float = 1.05,
        thickness: float = 0.03,
        plate_size: float = 0.66,
    ):
        self.cy = center_y
        self.start_xz = start_half_xz
        self.start_y = start_half_y
        self.end_xz = end_half_xz
        self.end_y = end_half_y
        self.t_crush = crush_end_s
        self.t_hold = hold_end_s
        self.t_retract = retract_end_s
        self.thick = thickness

        # 6 plates: 0=-X, 1=+X, 2=-Z, 3=+Z, 4=+Y(top), 5=-Y(bottom/floor)
        dims = [
            (thickness, plate_size, plate_size),  # -X
            (thickness, plate_size, plate_size),  # +X
            (plate_size, plate_size, thickness),  # -Z
            (plate_size, plate_size, thickness),  # +Z
            (plate_size, thickness, plate_size),  # +Y top
            (plate_size, thickness, plate_size),  # -Y bottom
        ]
        self.local_verts = []
        faces_all = []
        v_off = 0
        for d in dims:
            v, f = make_subdivided_box(*d)
            self.local_verts.append(v)
            faces_all.append(f + v_off)
            v_off += len(v)
        self.body_faces = np.concatenate(faces_all, axis=0).astype(np.int64)

    @staticmethod
    def _smoothstep(u: float) -> float:
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)

    def body_at(self, t: float) -> np.ndarray:
        ht = self.thick * 0.5
        if t <= self.t_crush:
            s = self._smoothstep(t / self.t_crush)
            hxz = self.start_xz + (self.end_xz - self.start_xz) * s
            hy_top = self.start_y + (self.end_y - self.start_y) * s
            hy_bot = self.start_y + (self.end_y - self.start_y) * s
            # Eccentric rubbing/twisting during second half of crush to create tangled chaotic wad
            rub_env = math.sin(math.pi * s)
            rub_z = 0.035 * rub_env * math.sin(2.0 * math.pi * s * 1.5)
            rub_x = 0.035 * rub_env * math.cos(2.0 * math.pi * s * 1.5)
            yaw = 0.45 * s  # ~26 deg twist of side walls around Y
        elif t <= self.t_hold:
            hxz = self.end_xz
            hy_top = self.end_y
            hy_bot = self.end_y
            rub_x = 0.0
            rub_z = 0.0
            yaw = 0.45
        else:
            r = self._smoothstep((t - self.t_hold) / max(self.t_retract - self.t_hold, 1e-6))
            hxz = self.end_xz + (0.42 - self.end_xz) * r
            hy_top = self.end_y + (0.45 - self.end_y) * r
            # Keep bottom plate stationary at compressed level (acts as release table right under the ball)
            hy_bot = self.end_y + (0.14 - self.end_y) * r
            rub_x = 0.0
            rub_z = 0.0
            yaw = 0.45 * (1.0 - r)

        c, si = math.cos(yaw), math.sin(yaw)
        rot_y = np.array([[c, 0.0, si], [0.0, 1.0, 0.0], [-si, 0.0, c]], dtype=np.float32)

        centers = [
            np.array([-(hxz + ht), self.cy, rub_z], dtype=np.float32),   # -X
            np.array([+(hxz + ht), self.cy, -rub_z], dtype=np.float32),  # +X
            np.array([rub_x, self.cy, -(hxz + ht)], dtype=np.float32),   # -Z
            np.array([-rub_x, self.cy, +(hxz + ht)], dtype=np.float32),  # +Z
            np.array([0.0, self.cy + (hy_top + ht), 0.0], dtype=np.float32),  # +Y
            np.array([0.0, self.cy - (hy_bot + ht), 0.0], dtype=np.float32),  # -Y
        ]

        out = []
        for idx, (lv, ctr) in enumerate(zip(self.local_verts, centers)):
            if idx < 4:
                # Rotate side walls slightly around (0, cy, 0) for twisting crumple
                w = (lv + (ctr - np.array([0.0, self.cy, 0.0], dtype=np.float32))) @ rot_y.T
                w[:, 1] += self.cy
            else:
                w = lv + ctr
            out.append(w)
        return np.concatenate(out, axis=0)


def run_crumple_case(
    name: str,
    rest_np: np.ndarray,
    init_np: np.ndarray,
    faces_np: np.ndarray,
    crumpler: SixWallCrumpler,
    network: LearnedOptimizer,
    *,
    dat: bool = True,
    use_joint_body: bool = False,
    jb_overrides: dict | None = None,
    filter_rings: int = 2,
    vt_buffer_size: int | None = None,
    ee_buffer_size: int | None = None,
    query_radius: float = 0.015,
    dt: float = 1.0 / 300.0,
    iterations: int = 25,
    total_s: float = 1.45,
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
        cuda_graph=not use_joint_body,
        reuse_contacts=True,
        dat=dat,
        query_radius=query_radius,
        dat_gamma=0.85,
        initialization="adaptive",
        filter_rings=filter_rings,
        vt_buffer_size=vt_buffer_size,
        ee_buffer_size=ee_buffer_size,
    )

    model = ModelBuilder(rest_t, faces_t).build(mat, phys, filter_rings=filter_rings)
    solver = Solver(model, network, body_faces_t, config=scfg)

    prev_body = torch.as_tensor(crumpler.body_at(0.0), dtype=torch.float32, device=device)
    joint_body = None
    if use_joint_body:
        jb_kwargs = dict(refresh_interval=None, pair_contact_stiffness=1500.0, pair_contact_radius=0.0025)
        if jb_overrides:
            jb_kwargs.update(jb_overrides)
        joint_body = JointBody(
            solver,
            prev_body,
            body_faces_t,
            JointBodyConfig(**jb_kwargs),
        )

    state = State(init_t.clone(), torch.zeros_like(init_t))
    auditor = ExactIntersectionAuditor(faces_t, body_faces_t)
    s0 = auditor.audit_self(state.positions)
    b0 = auditor.audit_body(state.positions, prev_body, check_parity=False)

    steps = int(round(total_s / dt))
    hold_step = int(round(crumpler.t_hold / dt))
    history = []
    snap_hold = None
    snap_final = None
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
    total_vt_drop = 0
    total_ee_drop = 0

    for frame in range(1, steps + 1):
        t = frame * dt
        target_body = torch.as_tensor(crumpler.body_at(t), dtype=torch.float32, device=device)
        ctrl = Control(prev_body, target_body, None, None)
        with torch.no_grad():
            if joint_body is None:
                solver.step(state, ctrl, compute_energy=False)
                actual_body = target_body
            else:
                joint_body.step(state, ctrl, compute_energy=False)
                actual_body = joint_body.positions
        prev_body = target_body

        if not torch.isfinite(state.positions).all():
            nan_detected = True
            print(f"[{name}] NaN detected at frame {frame} (t={t:.3f}s)!", flush=True)
            break

        is_hold = abs(frame - hold_step) == 0
        if frame % audit_every == 0 or frame == steps or is_hold:
            rs = auditor.audit_self(state.positions)
            rb = auditor.audit_body(state.positions, actual_body, check_parity=False)
            lag_mm = float((actual_body - target_body).norm(dim=-1).max().item() * 1000.0) if joint_body is not None else 0.0
            emax, ebad = edge_strain_stats(state.positions, model)
            det = joint_body.joint.detector if joint_body is not None else solver.detector
            hstats = hash_buffer_stats(det)

            p_np = state.positions.cpu().numpy()
            bbox_span = (p_np.max(axis=0) - p_np.min(axis=0)).tolist()

            max_self_non_adj = max(max_self_non_adj, rs["non_adj_pairs"])
            max_self_sh1 = max(max_self_sh1, rs["shared_vert_pairs"])
            max_body_tri = max(max_body_tri, rb["cloth_body_tri_pairs"])
            max_body_lag_mm = max(max_body_lag_mm, lag_mm)
            max_edge_strain = max(max_edge_strain, emax)
            max_bad_edge = max(max_bad_edge, ebad)
            max_vt_row = max(max_vt_row, hstats["vt_max_row"])
            max_ee_row = max(max_ee_row, hstats["ee_max_row"])
            total_vt_drop += hstats["vt_dropped"]
            total_ee_drop += hstats["ee_dropped"]

            history.append({
                "frame": frame,
                "t": round(t, 4),
                "self_non_adj": rs["non_adj_pairs"],
                "self_sh1": rs["shared_vert_pairs"],
                "affected_faces": rs["affected_faces"],
                "body_tri": rb["cloth_body_tri_pairs"],
                "body_lag_mm": round(lag_mm, 2),
                "edge_max": round(emax, 3),
                "bad_edge": round(ebad, 5),
                "vt_max_row": hstats["vt_max_row"],
                "ee_max_row": hstats["ee_max_row"],
                "vt_drop": hstats["vt_dropped"],
                "ee_drop": hstats["ee_dropped"],
                "bbox_cm": [round(x * 100.0, 2) for x in bbox_span],
            })

            if snapshot_dir is not None and is_hold:
                snap_hold = {
                    "frame": frame,
                    "t": t,
                    "cloth_verts": p_np,
                    "cloth_faces": faces_np,
                    "body_verts": actual_body.cpu().numpy(),
                    "body_faces": crumpler.body_faces,
                    "self_face_flag": rs["face_flag"],
                    "body_face_flag": rb["cloth_face_flag"],
                }
            if snapshot_dir is not None and frame == steps:
                snap_final = {
                    "frame": frame,
                    "t": t,
                    "cloth_verts": p_np,
                    "cloth_faces": faces_np,
                    "body_verts": actual_body.cpu().numpy(),
                    "body_faces": crumpler.body_faces,
                    "self_face_flag": rs["face_flag"],
                    "body_face_flag": rb["cloth_face_flag"],
                }

    elapsed = time.perf_counter() - t_start
    fps = state.frame / max(elapsed, 1e-6)
    if snapshot_dir is not None:
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        if snap_hold is not None:
            np.savez_compressed(snapshot_dir / f"{name}_hold.npz", **snap_hold)
        if snap_final is not None:
            np.savez_compressed(snapshot_dir / f"{name}_final.npz", **snap_final)

    hold_row = min(history, key=lambda r: abs(r["frame"] - hold_step)) if history else {}
    final_row = history[-1] if history else {}

    summary = {
        "name": name,
        "dat": dat,
        "joint_body": use_joint_body,
        "filter_rings": filter_rings,
        "vt_buf": vt_buffer_size,
        "ee_buf": ee_buffer_size,
        "steps": state.frame,
        "init_self_non_adj": s0["non_adj_pairs"],
        "max_self_non_adj": max_self_non_adj,
        "hold_self_non_adj": hold_row.get("self_non_adj", -1),
        "final_self_non_adj": final_row.get("self_non_adj", -1),
        "max_self_sh1": max_self_sh1,
        "final_self_sh1": final_row.get("self_sh1", -1),
        "max_body_tri": max_body_tri,
        "hold_bbox_cm": hold_row.get("bbox_cm", []),
        "final_bbox_cm": final_row.get("bbox_cm", []),
        "max_body_lag_mm": round(max_body_lag_mm, 2),
        "max_edge_strain": round(max_edge_strain, 3),
        "max_bad_edge": round(max_bad_edge, 5),
        "max_vt_row": max_vt_row,
        "max_ee_row": max_ee_row,
        "total_vt_drop": total_vt_drop,
        "total_ee_drop": total_ee_drop,
        "nan": nan_detected,
        "fps": round(fps, 1),
        "elapsed_s": round(elapsed, 1),
        "history": history,
    }
    print(
        f"[PART B] {name:28s} | Self(max/hold/fin)={summary['max_self_non_adj']:4d}/{summary['hold_self_non_adj']:4d}/{summary['final_self_non_adj']:4d} "
        f"sh1={summary['max_self_sh1']:3d} | BodyTri={summary['max_body_tri']:4d} | "
        f"RowMax(vt/ee)={summary['max_vt_row']:3d}/{summary['max_ee_row']:3d} Drop={summary['total_vt_drop']}/{summary['total_ee_drop']} | "
        f"Str={summary['max_edge_strain']:.2f} Lag={summary['max_body_lag_mm']:4.1f}mm | HoldBox={summary['hold_bbox_cm']} | FPS={summary['fps']:.1f}",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "A", "B", "stage29"], default="all")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap_dir = OUT_DIR / "snapshots"
    device = torch.device("cuda")
    network = load_network(device)

    results = {"part_A": [], "part_B": [], "ablation": []}

    out_json = OUT_DIR / f"results_{args.part}.json"

    def save_progress():
        out_json.write_text(json.dumps(results, indent=2))

    if args.part == "stage29":
        print("=" * 96, flush=True)
        print("STAGE 29: Comoving Frame + Non-Tearing BodyDAT + Decoupled Sliding Full A/B Suite", flush=True)
        print("=" * 96, flush=True)
        kick_cfg = _paths.NEDO_ROOT / "examples/configs/kick.yaml"
        bball_cfg = _paths.NEDO_ROOT / "examples/configs/basketball.yaml"
        s29_cfg = dict(
            comoving_frame=True,
            non_tearing=True,
            decoupled_sliding=True,
            body_strain_limit=0.25,
            body_relax_passes=48,
            max_local_body_step=0.025,
            max_substeps=4,
        )

        # Part A1: Kick 1x / 1.5x / 2x
        for name, sc, dur, ae in [
            ("A1_kick_1x_S29", 1.0, 3.6, 45),
            ("A1_kick_1p5x_S29", 1.5, 2.4, 30),
            ("A1_kick_2x_S29", 2.0, 1.8, 30),
        ]:
            results["part_A"].append(
                run_human_case(
                    name, kick_cfg, network, use_joint_body=True, speed_scale=sc, duration_s=dur,
                    filter_rings_override=1, jb_overrides=s29_cfg, audit_every=ae, snapshot_dir=snap_dir,
                )
            )
            save_progress()

        # Part A2: Sprint 5 / 10 / 20 m/s + 0.1s sudden stop
        for vmax in (5.0, 10.0, 20.0):
            results["part_A"].append(
                run_human_case(
                    f"A2_sprint_{int(vmax)}ms_S29", bball_cfg, network, use_joint_body=True,
                    sprint_vmax=vmax, duration_s=1.4, filter_rings_override=1,
                    jb_overrides=s29_cfg, audit_every=30, snapshot_dir=snap_dir,
                )
            )
            save_progress()

        # Focused ablation on sprint 20 m/s & kick 2x (Comoving only vs Comoving+NonTearing vs Full S29)
        for aname, cfg_p, kw, jb_ov in [
            ("ABL_sprint20_ComovOnly", bball_cfg, dict(sprint_vmax=20.0, duration_s=1.4, audit_every=30),
             dict(comoving_frame=True, non_tearing=False, decoupled_sliding=False)),
            ("ABL_sprint20_Comov_NT_NoDec", bball_cfg, dict(sprint_vmax=20.0, duration_s=1.4, audit_every=30),
             dict(comoving_frame=True, non_tearing=True, decoupled_sliding=False, body_strain_limit=0.25, body_relax_passes=48)),
            ("ABL_kick2x_NoSubstep", kick_cfg, dict(speed_scale=2.0, duration_s=1.8, audit_every=30),
             dict(comoving_frame=True, non_tearing=True, decoupled_sliding=True, body_strain_limit=0.25, body_relax_passes=48, max_local_body_step=0.0)),
        ]:
            results["ablation"].append(
                run_human_case(
                    aname, cfg_p, network, use_joint_body=True,
                    filter_rings_override=1, jb_overrides=jb_ov, snapshot_dir=snap_dir, **kw,
                )
            )
            save_progress()

        # Part B: Zero-degradation crumple verification (same unified Stage 29 config!)
        rest_s, init_s, faces_s = make_grid_cloth(50, 50, size=0.50, center_y=0.30)
        crumpler_s = SixWallCrumpler(
            center_y=0.30, start_half_xz=0.30, start_half_y=0.22,
            end_half_xz=0.055, end_half_y=0.055, crush_end_s=0.65, hold_end_s=0.85, retract_end_s=1.05,
        )
        results["part_B"].append(
            run_crumple_case(
                "B1_sheet_S29", rest_s, init_s, faces_s, crumpler_s, network,
                dat=True, use_joint_body=True, jb_overrides=s29_cfg, filter_rings=1, snapshot_dir=snap_dir,
            )
        )
        save_progress()

        rest_t, init_t, faces_t = load_usd_garment(TSHIRT_USD, target_span=0.52, center_y=0.30)
        crumpler_t = SixWallCrumpler(
            center_y=0.30, start_half_xz=0.32, start_half_y=0.22,
            end_half_xz=0.065, end_half_y=0.065, crush_end_s=0.65, hold_end_s=0.85, retract_end_s=1.05,
        )
        results["part_B"].append(
            run_crumple_case(
                "B2_tshirt_S29", rest_t, init_t, faces_t, crumpler_t, network,
                dat=True, use_joint_body=True, jb_overrides=s29_cfg, filter_rings=1, snapshot_dir=snap_dir,
            )
        )
        save_progress()
        print(f"Saved Stage 29 benchmark results to {out_json}", flush=True)
        return

    if args.part in ("all", "A"):
        print("=" * 96, flush=True)
        print("PART A: Fast-Moving Dressed Human Stress Test", flush=True)
        print("=" * 96, flush=True)

        kick_cfg = _paths.NEDO_ROOT / "examples/configs/kick.yaml"
        bball_cfg = _paths.NEDO_ROOT / "examples/configs/basketball.yaml"

        # A1: High-dynamic kick (1x = 16.51 m/s, 1.5x = 24.8 m/s, 2x = 33.0 m/s)
        for name, jb, sc, dur, ae in [
            ("A1_kick_1x_Kinematic", False, 1.0, 3.6, 45),
            ("A1_kick_1x_JointBody", True, 1.0, 3.6, 45),
            ("A1_kick_1p5x_JointBody", True, 1.5, 2.4, 30),
            ("A1_kick_2x_JointBody", True, 2.0, 1.8, 30),
        ]:
            results["part_A"].append(
                run_human_case(name, kick_cfg, network, use_joint_body=jb, speed_scale=sc, duration_s=dur, audit_every=ae, snapshot_dir=snap_dir)
            )
            save_progress()

        # A2: 3-layer dressed basketball human horizontal sprint + violent 0.1s sudden stop (5 / 10 / 20 m/s)
        for vmax in (5.0, 10.0, 20.0):
            results["part_A"].append(
                run_human_case(
                    f"A2_sprint_{int(vmax)}ms_Kinematic",
                    bball_cfg,
                    network,
                    use_joint_body=False,
                    sprint_vmax=vmax,
                    duration_s=1.4,
                    audit_every=30,
                    snapshot_dir=snap_dir,
                )
            )
            save_progress()
            results["part_A"].append(
                run_human_case(
                    f"A2_sprint_{int(vmax)}ms_JointBody",
                    bball_cfg,
                    network,
                    use_joint_body=True,
                    sprint_vmax=vmax,
                    duration_s=1.4,
                    audit_every=30,
                    snapshot_dir=snap_dir,
                )
            )
            save_progress()

    if args.part in ("all", "B"):
        print("=" * 96, flush=True)
        print("PART B: Extreme Cloth Crumpling into a Tight Ball + Release", flush=True)
        print("=" * 96, flush=True)

        # B1: 50x50 fine cloth sheet (0.50m x 0.50m -> 11cm x 11cm x 11cm wad + twist + release)
        rest_s, init_s, faces_s = make_grid_cloth(50, 50, size=0.50, center_y=0.30)
        crumpler_s = SixWallCrumpler(
            center_y=0.30,
            start_half_xz=0.30,
            start_half_y=0.22,
            end_half_xz=0.055,
            end_half_y=0.055,
            crush_end_s=0.65,
            hold_end_s=0.85,
            retract_end_s=1.05,
        )

        for cname, kwargs in [
            ("B1_sheet_DAT_OFF", dict(dat=False, use_joint_body=False, filter_rings=2)),
            ("B1_sheet_Kin_Ring2", dict(dat=True, use_joint_body=False, filter_rings=2)),
            ("B1_sheet_Kin_SmallBuf", dict(dat=True, use_joint_body=False, filter_rings=2, vt_buffer_size=32, ee_buffer_size=64)),
            ("B1_sheet_JB_Ring2", dict(dat=True, use_joint_body=True, filter_rings=2)),
            ("B1_sheet_JB_Ring1", dict(dat=True, use_joint_body=True, filter_rings=1)),
        ]:
            results["part_B"].append(
                run_crumple_case(cname, rest_s, init_s, faces_s, crumpler_s, network, snapshot_dir=snap_dir, **kwargs)
            )
            save_progress()

        # B2: Real 3D closed double-layer T-shirt (TNLC_042) crumpled into 13cm tight wad + release
        rest_t, init_t, faces_t = load_usd_garment(TSHIRT_USD, target_span=0.52, center_y=0.30)
        crumpler_t = SixWallCrumpler(
            center_y=0.30,
            start_half_xz=0.32,
            start_half_y=0.22,
            end_half_xz=0.065,
            end_half_y=0.065,
            crush_end_s=0.65,
            hold_end_s=0.85,
            retract_end_s=1.05,
        )
        for cname, kwargs in [
            ("B2_tshirt_Kin_Ring2", dict(dat=True, use_joint_body=False, filter_rings=2)),
            ("B2_tshirt_JB_Ring1", dict(dat=True, use_joint_body=True, filter_rings=1)),
        ]:
            results["part_B"].append(
                run_crumple_case(cname, rest_t, init_t, faces_t, crumpler_t, network, snapshot_dir=snap_dir, **kwargs)
            )
            save_progress()

    save_progress()
    print(f"Saved full benchmark results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
