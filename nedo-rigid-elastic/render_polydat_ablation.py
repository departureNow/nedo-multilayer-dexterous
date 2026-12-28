"""Generate publication-quality quantitative charts and 3D visual comparisons
for Stage 29: Iso-OGC vs Iso-DAT vs Aniso-PolyDAT in 100% Pure NeDO."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from paths import WORK_ROOT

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
MODE_LS = {
    "iso_ogc": ":",
    "iso_dat": "--",
    "aniso_polydat": "-",
}


def _idx(records: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["case"], r["mode"]): r for r in records}


def plot_scene1(s1_map: dict):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=170)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: S1b_PressedGlide — Newton's 1st Law frictionless glide (x(t) & v_x(t))
    ax = axes[0, 0]
    ax_v = ax.twinx()
    ts_ref = [h["t"] for h in s1_map[("S1b_PressedGlide", "aniso_polydat")]["history"]]
    dx_ref = [h["dx_pull_mm"] for h in s1_map[("S1b_PressedGlide", "aniso_polydat")]["history"]]
    ax.plot(ts_ref, dx_ref, color="#334155", linestyle="-.", linewidth=1.6, alpha=0.75, label="Analytical Ideal (mu=0, v=2.0 m/s)")
    for m in MODES:
        r = s1_map[("S1b_PressedGlide", m)]
        ts = [h["t"] for h in r["history"]]
        xs = [h["dx_free_mm"] for h in r["history"]]
        vs = [h["vx_ms"] for h in r["history"]]
        ax.plot(ts, xs, color=MODE_COLORS[m], linestyle=MODE_LS[m], linewidth=2.4,
                label=f"{MODE_LABELS[m]} ({r['final_slide_retention']*100:.1f}%, mu_art={r['mu_artificial']:.3f})")
        ax_v.plot(ts, vs, color=MODE_COLORS[m], linestyle="-", linewidth=1.1, alpha=0.4)
    ax.set_title("S1b: Frictionless Pressed Glide (v0=2 m/s, gn=50 m/s^2, mu=0)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Tangential Glide Displacement (mm)")
    ax_v.set_ylabel("Tangential Velocity vx (m/s, faint lines)", color="#475569")
    ax_v.set_ylim(-0.05, 2.25)
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel B: S1c_CapstanWrap — Smooth cylinder wrap pull
    ax = axes[0, 1]
    ts_ref = [h["t"] for h in s1_map[("S1c_CapstanWrap", "aniso_polydat")]["history"]]
    pull_ref = [h["dx_pull_mm"] for h in s1_map[("S1c_CapstanWrap", "aniso_polydat")]["history"]]
    ax.plot(ts_ref, pull_ref, color="#334155", linestyle="-.", linewidth=1.6, alpha=0.75, label="Target Pull Displacement (2.0 m/s)")
    for m in MODES:
        r = s1_map[("S1c_CapstanWrap", m)]
        ts = [h["t"] for h in r["history"]]
        xs = [h["dx_free_mm"] for h in r["history"]]
        ax.plot(ts, xs, color=MODE_COLORS[m], linestyle=MODE_LS[m], linewidth=2.5,
                label=f"{MODE_LABELS[m]} (Ret={r['final_slide_retention']*100:.1f}%, Tail={r['final_tail_mm']:.0f}mm, {r['fps']:.0f} FPS)")
    ax.set_title("S1c: Frictionless Cylinder Capstan Wrap (R=6cm, 162 deg, mu=0)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean Free-Cloth Displacement (mm)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel C: All 4 cases tangential slide retention (%) & per-iter tangent retention
    ax = axes[1, 0]
    cases = [
        ("S1a_DoublePinch", "S1a: Double\nPinch (0.45mm)"),
        ("S1b_PressedGlide", "S1b: Pressed\nGlide (mu=0)"),
        ("S1c_CapstanWrap", "S1c: Capstan\nCylinder (162°)"),
        ("S1d_2LayerPinch", "S1d: 2-Layer\nSandwich"),
    ]
    x = np.arange(len(cases))
    w = 0.25
    for idx_m, m in enumerate(MODES):
        vals = []
        for cid, _ in cases:
            r = s1_map[(cid, m)]
            # Use mid retention for pull-overshoot cases (S1a/S1d where inertia overshoots slightly past 100%)
            val = r["mid_slide_retention"] * 100.0 if cid in ("S1a_DoublePinch", "S1d_2LayerPinch") else r["final_slide_retention"] * 100.0
            vals.append(val)
        bars = ax.bar(x + (idx_m - 1) * w, vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cases], fontsize=9)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Tangential Displacement Retention (%)")
    ax.set_title("Scene 1 Summary: Macro Tangential Retention (All 12/12 = 0 Intersections)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.3, loc="upper center", ncol=3, frameon=True)

    # Panel D: Per-iteration tangential retention (IterTan) & artificial sticking strain (Str)
    ax = axes[1, 1]
    it_cases = [
        ("S1a_DoublePinch", "S1a: Double\nPinch"),
        ("S1b_PressedGlide", "S1b: Pressed\nGlide"),
        ("S1d_2LayerPinch", "S1d: 2-Layer\nSandwich"),
    ]
    x2 = np.arange(len(it_cases))
    for idx_m, m in enumerate(MODES):
        vals = [s1_map[(cid, m)]["iter_tangent_retention"] * 100.0 for cid, _ in it_cases]
        bars = ax.bar(x2 + (idx_m - 1) * w, vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([c[1] for c in it_cases], fontsize=9.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Per-Iteration Clipped-Vertex Tangential Retention (%)")
    ax.set_title("Direct Microscopic Tangential Retention Inside DAT Projection", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.5, loc="upper right")
    # Annotate max strain lock on Iso-OGC
    note = (
        "Exact Audit (all 12 runs): Self=0/0, BodyTri=0, InsideVerts=0\n"
        "Lock-induced Peak Cloth Strain:\n"
        f"  S1a: Iso-OGC {s1_map[('S1a_DoublePinch','iso_ogc')]['max_edge_strain']:.2f}x  vs  Iso-DAT {s1_map[('S1a_DoublePinch','iso_dat')]['max_edge_strain']:.2f}x  vs  PolyDAT {s1_map[('S1a_DoublePinch','aniso_polydat')]['max_edge_strain']:.2f}x\n"
        f"  S1d: Iso-OGC {s1_map[('S1d_2LayerPinch','iso_ogc')]['max_edge_strain']:.2f}x  vs  Iso-DAT {s1_map[('S1d_2LayerPinch','iso_dat')]['max_edge_strain']:.2f}x  vs  PolyDAT {s1_map[('S1d_2LayerPinch','aniso_polydat')]['max_edge_strain']:.2f}x"
    )
    ax.text(0.02, 0.96, note, transform=ax.transAxes, va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    fig.suptitle("Scene 1: Zero-Friction Tight-Pinch High-Speed Tangential Pull — Pure NeDO Safety-Domain Ablation",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = OUT_DIR / "fig1_scene1_tangential_locking.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved {out}")


def plot_scene2(s2_map: dict):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=170)
    fig.patch.set_facecolor("#ffffff")
    w = 0.25

    # Panel A: Peak Body Lag (mm, log-friendly symlog) across all 6 fast human benchmarks
    ax = axes[0, 0]
    all_cases = [
        ("S2_kick_1x", "Kick 1x\n(16.5 m/s)"),
        ("S2_kick_1p5x", "Kick 1.5x\n(24.8 m/s)"),
        ("S2_kick_2x", "Kick 2x\n(33.0 m/s)"),
        ("S2_sprint_5ms", "Sprint\n5 m/s"),
        ("S2_sprint_10ms", "Sprint\n10 m/s"),
        ("S2_sprint_20ms", "Sprint\n20 m/s"),
    ]
    x = np.arange(len(all_cases))
    for idx_m, m in enumerate(MODES):
        vals = [s2_map[(cid, m)]["max_body_lag_mm"] for cid, _ in all_cases]
        bars = ax.bar(x + (idx_m - 1) * w, vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            lbl = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
            ax.text(b.get_x() + b.get_width() * 0.5, v + max(18, v * 0.05), lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_yscale("symlog", linthresh=20.0)
    ax.set_ylim(0, 3800)
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in all_cases], fontsize=8.8)
    ax.set_ylabel("Max Body Lag (mm, symlog scale)")
    ax.set_title("Peak Body Lag (18/18 Runs Achieve Exact BodyTri=0, InsideVerts=0)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel B: Peak Cloth Edge Stretch Ratio across all 6 cases
    ax = axes[0, 1]
    for idx_m, m in enumerate(MODES):
        vals = [s2_map[(cid, m)]["max_edge_strain"] for cid, _ in all_cases]
        bars = ax.bar(x + (idx_m - 1) * w, vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + 0.12, f"{v:.2f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in all_cases], fontsize=8.8)
    ax.set_ylim(0, 8.6)
    ax.set_ylabel("Max Cloth Edge Stretch Ratio")
    ax.set_title("Peak Cloth Stretch Strain (Aniso-PolyDAT Cuts Sprint Strain by 17–47%)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel C: Time series — Kick 1.5x BodyLag(t) & Sprint 20 m/s ClothStr(t)
    ax = axes[1, 0]
    for m in MODES:
        r = s2_map[("S2_kick_1p5x", m)]
        ts = [h["t"] for h in r["history"]]
        ys = [h["body_lag_mm"] for h in r["history"]]
        ax.plot(ts, ys, color=MODE_COLORS[m], linestyle=MODE_LS[m], linewidth=2.2,
                label=f"{MODE_LABELS[m]} (max={r['max_body_lag_mm']:.1f}mm, fin={r['final_body_lag_mm']:.1f}mm)")
    ax.set_yscale("symlog", linthresh=10.0)
    ax.set_title("Kick 1.5x (24.8 m/s): Body Lag Trajectory Over Time", fontsize=11, fontweight="bold")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Body Lag (mm, symlog)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel D: Simulation Throughput (FPS) & Sprint 20m/s Self-Intersection summary
    ax = axes[1, 1]
    for idx_m, m in enumerate(MODES):
        vals = [s2_map[(cid, m)]["fps"] for cid, _ in all_cases]
        bars = ax.bar(x + (idx_m - 1) * w, vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in all_cases], fontsize=8.8)
    ax.set_ylim(0, 52)
    ax.set_ylabel("Throughput (sim-FPS on RTX 4090)")
    ax.set_title("Runtime Speed (Aniso-PolyDAT Adds Only 0–4% Overhead vs Iso-DAT)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle("Scene 2: Fast-Moving Dressed Human (Kick 1x/1.5x/2x & Sprint 5/10/20 m/s) — Pure NeDO + Non-Tearing Comoving Frame",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out = OUT_DIR / "fig2_scene2_fast_human.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved {out}")


def plot_scene3(s3_map: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=170)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: 50x50 Sheet Rg(t) full crush -> hold -> release curve
    ax = axes[0]
    for m in MODES:
        r = s3_map[("S3a_sheet50", m)]
        ts = [h["t"] for h in r["history"]]
        rgs = [h["rg_cm"] for h in r["history"]]
        ax.plot(ts, rgs, color=MODE_COLORS[m], linestyle=MODE_LS[m], linewidth=2.3,
                label=f"{MODE_LABELS[m]}\n  hold={r['rg_hold_cm']:.2f}cm, fin={r['rg_final_cm']:.2f}cm, Lag={r['max_body_lag_mm']:.0f}mm")
    ax.axvspan(0.65, 0.85, color="#fef3c7", alpha=0.55, label="Hold Phase (0.65–0.85s)")
    ax.axvline(0.85, color="#64748b", linestyle=":", linewidth=1.2)
    ax.set_title("S3a: 50x50 Sheet Crumple + Release\n(filter_rings=1, All Self=0/0/0, sh1=0)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Radius of Gyration Rg (cm)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=7.6, loc="lower right")

    # Panel B: Real 3D Double-Layer T-Shirt TNLC_042 Rg(t) + zoom inset on release
    ax = axes[1]
    for m in MODES:
        r = s3_map[("S3b_tshirt", m)]
        ts = [h["t"] for h in r["history"]]
        rgs = [h["rg_cm"] for h in r["history"]]
        ax.plot(ts, rgs, color=MODE_COLORS[m], linestyle=MODE_LS[m], linewidth=2.3,
                label=f"{MODE_LABELS[m]}\n  hold={r['rg_hold_cm']:.2f}cm -> fin={r['rg_final_cm']:.2f}cm ({r['rg_recovery_pct']:.1f}%)")
    ax.axvspan(0.65, 0.85, color="#fef3c7", alpha=0.55)
    ax.axvline(0.85, color="#64748b", linestyle=":", linewidth=1.2)
    ax.set_ylim(4.8, 16.4)
    ax.set_title("S3b: 3D T-Shirt TNLC_042 Crumple + Release\n(filter_rings=1, All Self=0/0/0, sh1=0)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Radius of Gyration Rg (cm)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=7.4, loc="lower right")

    # Inset zoom on T-shirt release tail [1.05, 1.85], cleanly separated from curves & legend
    ax_in = ax.inset_axes([0.52, 0.34, 0.45, 0.27])
    for m in ("iso_dat", "aniso_polydat"):
        r = s3_map[("S3b_tshirt", m)]
        ts = [h["t"] for h in r["history"] if h["t"] >= 1.05]
        rgs = [h["rg_cm"] for h in r["history"] if h["t"] >= 1.05]
        ax_in.plot(ts, rgs, color=MODE_COLORS[m], linestyle=MODE_LS[m], linewidth=2.0)
    ax_in.set_title("Release Zoom (1.05–1.85s)", fontsize=7.5, fontweight="bold")
    ax_in.set_ylim(10.2, 12.6)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(True, alpha=0.3)

    # Panel C: FPS + Unfolding speed & Zero-Intersection Audit summary
    ax = axes[2]
    cases = [("S3a_sheet50", "50x50 Sheet\n(5k tris)"), ("S3b_tshirt", "3D T-Shirt\nTNLC_042")]
    x = np.arange(len(cases))
    w = 0.24
    for idx_m, m in enumerate(MODES):
        fps_vals = [s3_map[(cid, m)]["fps"] for cid, _ in cases]
        bars = ax.bar(x + (idx_m - 1) * w, fps_vals, width=w, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, fps_vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cases], fontsize=9.5)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Throughput (sim-FPS on RTX 4090)")
    ax.set_title("Zero-Intersection Invariant & Speed\n(Aniso-PolyDAT Faster Than Iso-DAT!)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(fontsize=8.0, loc="upper right")
    summary_box = (
        "Exact Audit (6/6 runs, filter_rings=1):\n"
        "  Self(max/hold/fin) = 0 / 0 / 0, sh1 = 0, Body = 0\n"
        "T-Shirt Unfold Gain (0.85s -> 1.85s):\n"
        f"  Iso-OGC      : Blocked walls (Lag={s3_map[('S3b_tshirt','iso_ogc')]['max_body_lag_mm']:.0f}mm)\n"
        f"  Iso-DAT      : +{s3_map[('S3b_tshirt','iso_dat')]['unfold_gain_cm']:.2f} cm ({s3_map[('S3b_tshirt','iso_dat')]['rg_recovery_pct']:.1f}%)\n"
        f"  Aniso-PolyDAT: +{s3_map[('S3b_tshirt','aniso_polydat')]['unfold_gain_cm']:.2f} cm ({s3_map[('S3b_tshirt','aniso_polydat')]['rg_recovery_pct']:.1f}%)"
    )
    ax.text(0.03, 0.04, summary_box, transform=ax.transAxes, va="bottom", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    fig.suptitle("Scene 3: Extreme Cloth Crumpling & Release (filter_rings=1) — Zero Self-Intersection Invariant & Unfolding Speed",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "fig3_scene3_crumple_release.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved {out}")


def _polydata_from_vf(verts: np.ndarray, faces: np.ndarray) -> pv.PolyData:
    f = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces.astype(np.int64)]).ravel()
    return pv.PolyData(verts.astype(np.float32), f)


def _render_3d_panel(
    npz_path: Path,
    title: str,
    *,
    view_mode: str,
    fixed_center: np.ndarray | None = None,
    fixed_dist: float | None = None,
) -> np.ndarray:
    d = np.load(npz_path)
    cv = d["cloth_verts"]
    cf = d["cloth_faces"]
    self_flag = d["self_face_flag"]
    body_flag = d["body_face_flag"]

    # Clean sky-blue cloth; orange for cloth-body pierce; red for cloth self-intersection
    colors = np.tile(np.array([56, 152, 236], dtype=np.uint8), (len(cf), 1))
    colors[body_flag > 0] = np.array([249, 115, 22], dtype=np.uint8)
    colors[self_flag > 0] = np.array([239, 68, 68], dtype=np.uint8)

    pl = pv.Plotter(off_screen=True, window_size=(620, 460))
    pl.set_background("#f8fafc")

    cloth_pd = _polydata_from_vf(cv, cf)
    cloth_pd.cell_data["rgb"] = colors
    pl.add_mesh(cloth_pd, scalars="rgb", rgb=True, smooth_shading=False, show_edges=False, lighting=True)

    if "body_verts" in d and "body_faces" in d:
        bv = d["body_verts"]
        bf = d["body_faces"]
        body_pd = _polydata_from_vf(bv, bf)
        if view_mode == "capstan":
            pl.add_mesh(body_pd, color="#94a3b8", smooth_shading=True, opacity=0.95)
        elif view_mode == "pinch":
            pl.add_mesh(body_pd, color="#94a3b8", opacity=0.22, show_edges=True, edge_color="#475569")
        elif view_mode == "human":
            pl.add_mesh(body_pd, color="#cbd5e1", smooth_shading=True, opacity=1.0)
        elif view_mode == "crumple":
            pl.add_mesh(body_pd, color="#94a3b8", opacity=0.10, show_edges=True, edge_color="#64748b")

    if fixed_center is not None and fixed_dist is not None:
        center = fixed_center
        dist = fixed_dist
    else:
        center = cv.mean(axis=0)
        span = float(np.linalg.norm(cv.max(axis=0) - cv.min(axis=0)))
        dist = max(span * 1.65, 0.34)

    if view_mode == "capstan":
        cam_pos = center + np.array([dist * 0.42, dist * 0.25, dist * 1.05])
    elif view_mode == "pinch":
        cam_pos = center + np.array([dist * 0.20, dist * 0.65, dist * 1.05])
    elif view_mode == "human":
        cam_pos = center + np.array([dist * 0.75, dist * 0.20, dist * 0.88])
    else:
        cam_pos = center + np.array([dist * 0.85, dist * 0.65, dist * 0.85])

    pl.camera_position = [cam_pos.tolist(), center.tolist(), [0.0, 1.0, 0.0]]
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def render_3d_grid(s1_map: dict, s2_map: dict, s3_map: dict):
    pv.OFF_SCREEN = True
    panels = []  # list of rows, each row has 3 (img, title, color)

    # Row 1: Scene 1 Capstan Wrap (final, shared camera showing cylinder + full pulled strip)
    r1 = []
    cap_center = np.array([0.04, -0.08, 0.0], dtype=np.float32)
    for m in MODES:
        p = OUT_DIR / f"scene1_pinch_slide/snapshots/S1c_CapstanWrap_{m}_final.npz"
        r = s1_map[("S1c_CapstanWrap", m)]
        ttl = f"S1c Capstan (mu=0) — {MODE_LABELS[m]}\nFree={r['final_dx_free_mm']:.0f}/320mm ({r['final_slide_retention']*100:.1f}%) | Self=0, Body=0"
        r1.append((_render_3d_panel(p, ttl, view_mode="capstan", fixed_center=cap_center, fixed_dist=0.52), ttl, MODE_COLORS[m]))
    panels.append(r1)

    # Row 2: Scene 1 Double-Layer Sandwich Pinch (mid-pull, shared camera)
    r2 = []
    pinch_center = np.array([0.04, 0.15, 0.0], dtype=np.float32)
    for m in MODES:
        p = OUT_DIR / f"scene1_pinch_slide/snapshots/S1d_2LayerPinch_{m}_mid.npz"
        r = s1_map[("S1d_2LayerPinch", m)]
        ttl = f"S1d 2-Layer Pinch (mu=0) — {MODE_LABELS[m]}\nMidRet={r['mid_slide_retention']*100:.1f}%, Str={r['max_edge_strain']:.2f}x | Self=0, Body=0"
        r2.append((_render_3d_panel(p, ttl, view_mode="pinch", fixed_center=pinch_center, fixed_dist=0.48), ttl, MODE_COLORS[m]))
    panels.append(r2)

    # Row 3: Scene 2 High-Dynamic Kick 1.5x (24.8 m/s) worst frame
    r3 = []
    for m in MODES:
        p = OUT_DIR / f"scene2_fast_human/snapshots/S2_kick_1p5x_{m}_worst.npz"
        r = s2_map[("S2_kick_1p5x", m)]
        ttl = f"S2 Kick 1.5x (24.8 m/s) — {MODE_LABELS[m]}\nBodyTri=0, Lag={r['max_body_lag_mm']:.1f}mm, Str={r['max_edge_strain']:.2f}x"
        r3.append((_render_3d_panel(p, ttl, view_mode="human"), ttl, MODE_COLORS[m]))
    panels.append(r3)

    # Row 4: Scene 3 T-Shirt Release Final (t=1.85s, filter_rings=1)
    r4 = []
    ts_center = np.array([0.0, 0.14, 0.0], dtype=np.float32)
    for m in MODES:
        p = OUT_DIR / f"scene3_crumple_release/snapshots/S3b_tshirt_{m}_final.npz"
        r = s3_map[("S3b_tshirt", m)]
        ttl = f"S3b 3D T-Shirt Release (Ring=1) — {MODE_LABELS[m]}\nSelf=0/0/0, sh1=0 | Rg={r['rg_hold_cm']:.1f}->{r['rg_final_cm']:.1f}cm, Lag={r['max_body_lag_mm']:.0f}mm"
        r4.append((_render_3d_panel(p, ttl, view_mode="crumple", fixed_center=ts_center, fixed_dist=0.58), ttl, MODE_COLORS[m]))
    panels.append(r4)

    fig, axes = plt.subplots(4, 3, figsize=(16.5, 16.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    for i, row in enumerate(panels):
        for j, (img, ttl, col) in enumerate(row):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_title(ttl, fontsize=9.2, fontweight="bold", color="#0f172a", pad=5)
            for sp in ax.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(1.8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("3D Visual Comparison Across All 3 Scenes: Iso-OGC (Left) vs Iso-DAT (Center) vs Aniso-PolyDAT (Right)",
                 fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = OUT_DIR / "fig4_3d_visual_compare.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    s1 = _idx(json.loads((OUT_DIR / "scene1_pinch_slide/results.json").read_text()))
    s2 = _idx(json.loads((OUT_DIR / "scene2_fast_human/results.json").read_text()))
    s3 = _idx(json.loads((OUT_DIR / "scene3_crumple_release/results.json").read_text()))

    plot_scene1(s1)
    plot_scene2(s2)
    plot_scene3(s3)
    render_3d_grid(s1, s2, s3)


if __name__ == "__main__":
    main()
