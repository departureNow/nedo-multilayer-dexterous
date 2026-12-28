#!/usr/bin/env python3
"""Generate publication-grade 2x2 quantitative diagnostic figure for XHand True-Newton Force Fix & Multi-Object Grasping."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "xhand_true_force_multi_obj"
OLD_NPZ = ROOT / "outputs" / "gam_pathtrace" / "rollout_tnlc042_gam.npz"
NEW_NPZ = OUT_DIR / "rollout_tnlc042_trueforce_4n.npz"
RES_JSON = OUT_DIR / "results_multi_object_force.json"


def main():
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "text.color": "#f1f5f9",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
    })

    results = json.loads(RES_JSON.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), dpi=160)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.91, bottom=0.08, wspace=0.22, hspace=0.30)
    fig.suptitle(
        "100% Pure NeDO + Real 12-DOF XHand: True-Newton Force Fix & 5-Object Grasping Physics Audit",
        fontsize=15, fontweight="bold", color="#f8fafc", y=0.965,
    )

    # ---------------- Panel A: Before vs After Fix on TNLC_042 Cloth Folding ----------------
    ax = axes[0, 0]
    d_old = np.load(OLD_NPZ)
    d_new = np.load(NEW_NPZ)
    t_old = np.linspace(0.0, float(d_old["total_time"]), len(d_old["fn"]))
    t_new = np.linspace(0.0, float(d_new["total_time"]), len(d_new["fn"]))
    fn_old = d_old["fn"]
    fn_new_r = d_new["fn_pinch"][:, 0]
    fn_new_l = d_new["fn_pinch"][:, 1]

    ax.axhspan(0.0, 15.0, color="#22c55e", alpha=0.14, label="Real XHand Fingertip Range (0-15 N)")
    ax.plot(t_old, fn_old, color="#f87171", lw=1.8, alpha=0.9, label=f"BEFORE (Buggy Linear 4-ch Sum, Peak={fn_old.max():.1f} N)")
    ax.plot(t_new, fn_new_r, color="#38bdf8", lw=2.0, label=f"AFTER Right Opposing Pinch (Med={np.median(fn_new_r[fn_new_r>0.2]):.2f} N, Peak={fn_new_r.max():.2f} N)")
    ax.plot(t_new, fn_new_l, color="#4ade80", lw=1.6, ls="--", label=f"AFTER Left Opposing Pinch (Med={np.median(fn_new_l[fn_new_l>0.2]):.2f} N, Peak={fn_new_l.max():.2f} N)")
    ax.set_title("A. T-Shirt Folding (TNLC_042, 191 g): Force Fix Before vs After")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Reported XHand Force (N)")
    ax.set_ylim(-5, 215)
    ax.legend(loc="upper right", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155")
    ax.text(
        0.02, 0.56,
        "After Fix (fn_limit=4.0 N, k_body=250):\n"
        "• Area Reduction: -74.4% (vs -67.7%)\n"
        "• VisPen: 0v / 0.00 mm (vs 11v / 8.44 mm)\n"
        "• RelTailFn: 0.00 N  |  FinalMaxY: 7.0 cm",
        transform=ax.transAxes, fontsize=8.8, color="#bbf7d0",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#052e16", edgecolor="#22c55e", alpha=0.88),
    )

    # ---------------- Panel B: 5-Object Live Opposing Pinch Force Traces ----------------
    ax = axes[0, 1]
    palette = {
        "towel_plush": ("#2dd4bf", "2-Ply Towel (Cloth)"),
        "soft_sponge": ("#facc15", "Soft Sponge (E=18 kPa)"),
        "elastic_bunny": ("#fb7185", "Silicone Bunny (E=45 kPa)"),
        "rigid_box": ("#fb923c", "Rigid Cube (E=500 kPa)"),
        "heavy_can": ("#60a5fa", "Heavy Can (E=600 kPa)"),
    }
    ax.axvspan(1.65, 2.55, color="#38bdf8", alpha=0.10, label="Static Hover Window (0.90 s)")
    ax.axvspan(3.72, 4.60, color="#a78bfa", alpha=0.09, label="Open Release & Rest")
    for rec in results:
        nm = rec["name"]
        rd = np.load(OUT_DIR / f"rollout_{nm}.npz")
        col, short = palette[nm]
        ax.plot(
            rd["hist_t"], rd["hist_pinch"], color=col, lw=2.0,
            label=f"{short} | {rec['mass_g']:.0f}g -> {rec['hover_pinch_med_n']:.2f} N (tgt {rec['fn_target_n']:.1f} N)",
        )
    ax.set_title("B. Real-Time Opposing Pinch Force F_pinch(t) Across 5 Objects")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("True Opposing Pinch Force F_pinch (N)")
    ax.set_xlim(0.0, 4.6)
    ax.set_ylim(-0.3, 10.8)
    ax.legend(loc="upper left", fontsize=8.2, facecolor="#0f172a", edgecolor="#334155")

    # ---------------- Panel C: Newton's 2nd/3rd Law Hover Equilibrium Audit ----------------
    ax = axes[1, 0]
    names = [palette[r["name"]][1].split(" (")[0] for r in results]
    x = np.arange(len(results))
    w = 0.25
    weights = [r["weight_n"] for r in results]
    lifts = [r["hover_lift_y_n"] for r in results]
    pinches = [r["hover_pinch_med_n"] for r in results]
    coulombs = [r["coulomb_min_fn_n"] for r in results]

    b1 = ax.bar(x - w, weights, width=w, color="#94a3b8", label="True Object Weight m·g (N)")
    b2 = ax.bar(x, lifts, width=w, color="#4ade80", label="Hover Hand Net Lift F_lift,y (N)")
    b3 = ax.bar(x + w, pinches, width=w, color="#38bdf8", label="Steady Opposing Pinch F_pinch (N)")
    ax.scatter(x + w, coulombs, color="#f43f5e", marker="_", s=260, linewidths=2.6, zorder=5, label="Coulomb Slip Floor mg/(2μ)")

    for i, r in enumerate(results):
        ax.text(x[i], lifts[i] + 0.14, f"{r['newton_balance_ratio']:.3f}×", ha="center", va="bottom", fontsize=8.6, color="#86efac", fontweight="bold")
        ax.text(x[i] + w, pinches[i] + 0.14, f"{pinches[i]:.2f}N", ha="center", va="bottom", fontsize=8.4, color="#7dd3fc")

    ax.set_title("C. Newton's 2nd/3rd Law Mid-Air Hover Balance (F_lift,y vs m·g)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("Force (N)")
    ax.set_ylim(0, max(pinches) * 1.25)
    ax.legend(loc="upper left", fontsize=8.3, facecolor="#0f172a", edgecolor="#334155")

    # ---------------- Panel D: Material Compliance, Slip & Zero-Sticking Summary ----------------
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. Comprehensive Multi-Object True-Force Grasping Audit", pad=12)

    cols = ["Object", "Mass\n(g)", "mg\n(N)", "F_pinch\nMed (N)", "F_y/mg\nRatio", "Lift\n(cm)", "Hover\nSlip (mm)", "RelFn\n(N)", "Deform /\nMinDetF", "VisPen\n(mm)"]
    rows = []
    for r in results:
        short = palette[r["name"]][1].split(" (")[0].replace(" ", "\n")
        deform = f"Str {r['max_cloth_strain']:.2f}×" if r["kind"] == "cloth" else f"Vol {r['hover_vol_dev_pct']:.2f}%\ndet {r['min_det_f']:.2f}"
        rows.append([
            short,
            f"{r['mass_g']:.1f}",
            f"{r['weight_n']:.2f}",
            f"{r['hover_pinch_med_n']:.2f}",
            f"{r['newton_balance_ratio']:.3f}",
            f"+{r['lift_gain_cm']:.1f}",
            f"{r['hover_slip_mm']:+.2f}",
            f"{r['rel_max_fn_n']:.2f}",
            deform,
            f"{r['vis_pen_max_mm']:.2f}",
        ])
    # Append dual-hand TNLC_042 T-shirt row
    ts = json.loads((OUT_DIR / "tnlc042_trueforce_4n_summary.json").read_text())
    rows.append([
        "T-Shirt Fold\n(2-Hand)",
        "190.8",
        "1.87",
        f"{ts['pinch_fn_med_r_n']:.2f}/hand",
        "Fold\n-74.4%",
        f"+{ts['lift_max_y_cm']['P1']:.1f}",
        "0.038\n(Jit)",
        f"{ts['rel_tail_max_fn_n']:.2f}",
        "Shatter 0",
        f"{ts['vis_pen_max_mm']:.2f}",
    ])

    tbl = ax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center", bbox=[0.0, 0.04, 1.0, 0.88])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#475569")
        if ri == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(weight="bold", color="#38bdf8")
        else:
            cell.set_facecolor("#1e293b" if ri % 2 == 1 else "#263348")
            cell.set_text_props(color="#f1f5f9")
            if ci in (4, 7, 9):
                cell.set_text_props(color="#86efac", weight="bold")

    out_png = OUT_DIR / "xhand_true_force_diagnostics.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved quantitative diagnostic figure -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
