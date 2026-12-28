"""Controlled Same-Scale Throughput & FPS Benchmark in 100% Pure NeDO:
Strictly compares Iso-OGC vs Iso-DAT vs Aniso-PolyDAT (two-stage incremental) across identical
mesh scales (1K, 2.5K, 5K, 10K, 20K cloth vertices -> 2K to 40K triangles) on RTX 4090:
  1. Isolated DAT.project() GPU kernel latency (us/call) on bit-identical contact snapshots
  2. Pure NeDO Solver.step() (cuda_graph=True, 20 iters) end-to-end sim-FPS
  3. Pure NeDO JointBody.step() (non_tearing=True, 20 iters) end-to-end sim-FPS
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from paths import NEDO_ROOT, WORK_ROOT
sys.path.insert(0, str(NEDO_ROOT))
sys.path.insert(0, str(WORK_ROOT))

from nedo import ModelBuilder, Solver, State
from nedo.collision.dat import DAT
from nedo.collision.joint import JointBodyConfig
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.solver.joint_body import JointBody
from nedo.state import Control
from bench_fast_human_and_crumple import load_network, make_subdivided_box
from bench_polydat_ablation import _build_flat_grid

OUT_DIR = WORK_ROOT / "outputs/polydat_ablation"
MODES = ("iso_ogc", "iso_dat", "aniso_polydat")
MODE_LABELS = {
    "iso_ogc": "Iso-OGC (Safe Ball)",
    "iso_dat": "Iso-DAT (Original NeDO)",
    "aniso_polydat": "Aniso-PolyDAT (Ours)",
}
MODE_COLORS = {
    "iso_ogc": "#dc2626",
    "iso_dat": "#2563eb",
    "aniso_polydat": "#059669",
}


def _make_2layer_cloth(grid_n: int, size: float = 0.50, gap: float = 0.0012):
    """Build two stacked square grids (total verts = 2 * grid_n^2) with slight ripple so real VT/EE self-contacts exist."""
    p1, f1 = _build_flat_grid(grid_n, grid_n, size, size, 0.10)
    p2, f2 = _build_flat_grid(grid_n, grid_n, size, size, 0.10 + gap)
    # Tiny smooth wave to make contact normals non-trivial across the mesh
    p2[:, 1] += 0.0003 * np.sin(8.0 * p2[:, 0]) * np.cos(8.0 * p2[:, 2])
    nv1 = len(p1)
    pts = np.concatenate([p1, p2], axis=0)
    faces = np.concatenate([f1, f2 + nv1], axis=0)
    return pts, faces


def _cuda_time_ms(fn, warmup: int = 8, iters: int = 60) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return float(np.median(times))


def bench_scale(grid_n: int, network, device: torch.device) -> dict:
    pts, faces = _make_2layer_cloth(grid_n, size=0.50, gap=0.0006)
    nv = len(pts)
    nf = len(faces)
    rest_t = torch.as_tensor(pts, dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(faces, dtype=torch.long, device=device)

    # Rigid floor plate under the 2-layer cloth
    bv, bf = make_subdivided_box(0.65, 0.03, 0.65)
    bv[:, 1] += 0.10 - 0.015 - 0.0004  # 0.4mm beneath bottom cloth layer
    bv_t = torch.as_tensor(bv, dtype=torch.float32, device=device)
    bf_t = torch.as_tensor(bf, dtype=torch.long, device=device)

    mat = Material(density=0.2, tri_ke=20.0, tri_ka=35.0, edge_ke=1.5e-3, friction=0.3, cloth_friction=0.3)
    phys = PhysicsConfig(
        dt=1.0 / 300.0, gravity=9.81,
        body_contact_radius=0.001, body_contact_stiffness=1000.0,
        cloth_contact_radius=0.001, cloth_contact_stiffness=1000.0,
    )
    model = ModelBuilder(rest_t, faces_t).build(mat, phys, filter_rings=1)

    # --- 1) Isolated DAT.project() kernel timing on bit-identical active contact snapshot ---
    base_cfg = SolverConfig(iterations=20, cuda_graph=False, reuse_contacts=True, dat=True, query_radius=0.015, dat_gamma=0.85, filter_rings=1)
    tmp_solver = Solver(model, network, bf_t, config=base_cfg)
    snap = tmp_solver.detect(rest_t)
    vt_pairs = int(snap.contacts.vertex_ids.numel())
    ee_pairs = int(snap.contacts.edge_a.numel())
    # Construct realistic oblique proposed motion (3mm tangential + 1mm compressive normal -> triggers active clipping!)
    prop = rest_t.clone()
    half = nv // 2
    prop[:half, 0] += 0.003
    prop[:half, 1] += 0.0005
    prop[half:, 0] -= 0.003
    prop[half:, 1] -= 0.0010

    dat_us = {}
    for m in MODES:
        dat = DAT(model, query_radius=0.015, gamma=0.85, mode=m)
        ms = _cuda_time_ms(lambda: dat.project(snap, prop, rest_t), warmup=10, iters=80)
        dat_us[m] = round(ms * 1000.0, 1)

    # --- 2) End-to-End Pure NeDO Solver.step() with CUDA Graph (20 iters, same scale & cloth self-contact) ---
    solver_fps = {}
    solver_ms = {}
    empty_bf = torch.empty((0, 3), dtype=torch.long, device=device)
    empty_bv = torch.empty((0, 3), dtype=torch.float32, device=device)
    for m in MODES:
        scfg = SolverConfig(
            iterations=20, cuda_graph=True, reuse_contacts=True, dat=True, dat_mode=m,
            query_radius=0.015, dat_gamma=0.85, initialization="adaptive", filter_rings=1,
        )
        solver = Solver(model, network, bf_t, config=scfg)
        vel0 = torch.zeros_like(rest_t)
        vel0[half:, 0] = 1.2
        state = State(rest_t.clone(), vel0)
        ctrl = Control(bv_t, bv_t, None, None)
        # Warmup graph capture & resident residency
        for _ in range(5):
            solver.step(state, ctrl, compute_energy=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_steps = 40
        for _ in range(n_steps):
            solver.step(state, ctrl, compute_energy=False)
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        solver_fps[m] = round(n_steps / dt_s, 1)
        solver_ms[m] = round(dt_s / n_steps * 1000.0, 2)

    # --- 3) End-to-End Pure NeDO JointBody.step() (non_tearing=True, 20 iters, cloth+body joint DAT) ---
    jb_fps = {}
    jb_ms = {}
    for m in MODES:
        scfg = SolverConfig(
            iterations=20, cuda_graph=False, reuse_contacts=True, dat=True, dat_mode=m,
            query_radius=0.015, dat_gamma=0.85, initialization="adaptive", filter_rings=1,
        )
        solver = Solver(model, network, bf_t, config=scfg)
        jb = JointBody(solver, bv_t.clone(), bf_t, JointBodyConfig(
            refresh_interval=None, pair_contact_stiffness=1000.0, pair_contact_radius=0.001,
            non_tearing=True, body_strain_limit=0.0, dat_mode=m,
        ))
        vel0 = torch.zeros_like(rest_t)
        vel0[half:, 0] = 1.2
        state = State(rest_t.clone(), vel0)
        ctrl = Control(bv_t, bv_t, None, None)
        for _ in range(4):
            jb.step(state, ctrl, compute_energy=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_steps = 25
        for _ in range(n_steps):
            jb.step(state, ctrl, compute_energy=False)
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        jb_fps[m] = round(n_steps / dt_s, 1)
        jb_ms[m] = round(dt_s / n_steps * 1000.0, 2)

    row = {
        "grid_n_per_layer": grid_n,
        "verts": nv,
        "faces": nf,
        "edges": int(len(model.edges)),
        "vt_pairs": vt_pairs,
        "ee_pairs": ee_pairs,
        "dat_project_us": dat_us,
        "solver_cg_fps": solver_fps,
        "solver_cg_ms": solver_ms,
        "jointbody_fps": jb_fps,
        "jointbody_ms": jb_ms,
    }
    print(
        f"[SCALE] V={nv:5d} F={nf:5d} (VT={vt_pairs:6d} EE={ee_pairs:6d}) | "
        f"DAT(us): OGC={dat_us['iso_ogc']:6.1f} Iso={dat_us['iso_dat']:6.1f} Poly={dat_us['aniso_polydat']:6.1f} | "
        f"SolverCG(FPS): OGC={solver_fps['iso_ogc']:5.1f} Iso={solver_fps['iso_dat']:5.1f} Poly={solver_fps['aniso_polydat']:5.1f} | "
        f"JointBody(FPS): OGC={jb_fps['iso_ogc']:5.1f} Iso={jb_fps['iso_dat']:5.1f} Poly={jb_fps['aniso_polydat']:5.1f}",
        flush=True,
    )
    return row


def plot_same_scale(rows: list[dict], out_png: Path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=170)
    fig.patch.set_facecolor("#ffffff")
    xs = np.arange(len(rows))
    xlabels = [f"{r['verts']/1000:.1f}K V\n({r['faces']/1000:.1f}K F)" for r in rows]
    w = 0.25

    # Panel A: Isolated DAT.project() GPU kernel latency (us/call)
    ax = axes[0]
    for idx_m, m in enumerate(MODES):
        vals = [r["dat_project_us"][m] for r in rows]
        bars = ax.bar(xs + (idx_m - 1) * w, vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + max(vals) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("Kernel Latency (μs / DAT.project call)")
    ax.set_title("A. Isolated DAT.project() Latency\n(Bit-Identical Contact Snapshot, RTX 4090)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel B: End-to-End Pure NeDO Solver (CUDA Graph, 20 iters) FPS
    ax = axes[1]
    for idx_m, m in enumerate(MODES):
        vals = [r["solver_cg_fps"][m] for r in rows]
        bars = ax.bar(xs + (idx_m - 1) * w, vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + max(vals) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("End-to-End Throughput (sim-FPS)")
    ax.set_title("B. Pure NeDO Solver (CUDA Graph, 20 iters)\nSame-Scale End-to-End FPS (1K → 20K Verts)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: End-to-End Pure NeDO JointBody (Non-Tearing, 20 iters) FPS
    ax = axes[2]
    for idx_m, m in enumerate(MODES):
        vals = [r["jointbody_fps"][m] for r in rows]
        bars = ax.bar(xs + (idx_m - 1) * w, vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + max(vals) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylabel("End-to-End Throughput (sim-FPS)")
    ax.set_title("C. Pure NeDO JointBody (Non-Tearing, 20 iters)\nSame-Scale End-to-End FPS (1K → 20K Verts)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle("Controlled Same-Scale Throughput Comparison (1K–20K Cloth Vertices, 2-Layer Active Contact, filter_rings=1)",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    print(f"Saved {out_png}", flush=True)


def main():
    device = torch.device("cuda")
    network = load_network(device)
    # 2 layers of grid_n x grid_n -> ~1K (23^2*2=1058), ~2.5K (36^2*2=2592), ~5K (50^2*2=5000), ~10K (71^2*2=10082), ~20K (100^2*2=20000)
    scales = [23, 36, 50, 71, 100]
    rows = []
    for gn in scales:
        rows.append(bench_scale(gn, network, device))
        (OUT_DIR / "same_scale_fps.json").write_text(json.dumps(rows, indent=2))
    plot_same_scale(rows, OUT_DIR / "fig5_same_scale_fps.png")


if __name__ == "__main__":
    main()
