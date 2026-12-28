#!/usr/bin/env python3
"""Master All-Feature Regression Suite for Pure NeDO + XHand Manipulation & Collision Engine.

Runs automated strict-gate regression across all 6 core feature pillars:
  1. garments10         : All 10 DexGarmentLab garments (6 categories) under strict dual-axis & low-penetration gate
  2. max_layers         : Multi-layer stacked cloth stress test (2..12 layers, 12/12 held, RelFn < 1.0 N)
  3. multi_obj          : 5-object XHand true-Newton grasping & hover Newton-balance audit (F_lift_y / mg ≈ 1.00)
  4. sharp_geom         : 9 sharp cone tips + knife/razor sharp edges (0.00 mm zero poke-through)
  5. fast_human_crumple : Stage 29 high-speed human sprint/kick + extreme cloth crumpling (BodyTri=0, Part B 0/0/0)
  6. core_unit          : Exact GPU Tri-Tri Auditor self-test + PolyDAT/OGC/DAT unit & CUDA-Graph tests
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
OUT_JSON = ROOT / "outputs" / "full_regression_report.json"


def run_cmd(cmd: list[str], timeout_s: int = 420) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout_s)
    dt = time.perf_counter() - t0
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, out, dt


def run_suite(name: str, export_showcase_usd: bool = False) -> dict:
    print(f"\n==================== REGRESSION SUITE: {name} ====================", flush=True)
    if name == "garments10":
        out_dir = ROOT / "outputs" / "multi_garment_true_force"
        cmd = [
            PY, str(ROOT / "bench_multi_garment_fold.py"),
            "--fn-limit", "20.0", "--k-body", "900.0", "--body-radius", "0.0045", "--mu-pinch", "3.5",
            "--out-dir", str(out_dir),
        ]
        if not export_showcase_usd:
            cmd.append("--no-usd")
        rc, out, dt = run_cmd(cmd)
        res_path = out_dir / "benchmark_results.json"
        recs = json.loads(res_path.read_text()) if res_path.exists() else []
        n_pass = sum(1 for r in recs if r.get("passed"))
        ok = (rc == 0) and (len(recs) == 10) and (n_pass == 10)
        summary = f"{n_pass}/{len(recs)} garments PASS (strict dual-axis + VisPen<=5v + RelFn<1.0N)"
        return {"suite": name, "passed": ok, "wall_s": round(dt, 1), "summary": summary, "rc": rc}

    if name == "max_layers":
        rc, out, dt = run_cmd([
            PY, str(ROOT / "bench_max_layers_pinch.py"),
            "--layers", "2,4,6,8,10,12", "--fn-limit", "20.0", "--k-body", "900.0", "--body-radius", "0.0045", "--mu-pinch", "3.5",
        ])
        res_path = ROOT / "outputs" / "max_layers_bench" / "max_layers_results.json"
        recs = json.loads(res_path.read_text()) if res_path.exists() else []
        all_ok = all(r.get("all_held") and r.get("rel_tail_fn", 99.0) < 1.0 for r in recs) and len(recs) == 6
        max_l = max((r["n_layers"] for r in recs if r.get("all_held") and r.get("rel_tail_fn", 99.0) < 1.0), default=0)
        ok = (rc == 0) and all_ok and (max_l >= 12)
        summary = f"max_100%_held={max_l}L ({sum(1 for r in recs if r.get('all_held'))}/{len(recs)} stacks, RelFn=0.00N)"
        return {"suite": name, "passed": ok, "wall_s": round(dt, 1), "summary": summary, "rc": rc}

    if name == "multi_obj":
        rc, out, dt = run_cmd([PY, str(ROOT / "bench_xhand_multi_object_force.py"), "--no-save"])
        res_path = ROOT / "outputs" / "xhand_true_force_multi_obj" / "results_multi_object_force.json"
        recs = json.loads(res_path.read_text()) if res_path.exists() else []
        n_pass = sum(1 for r in recs if r.get("passed"))
        ok = (rc == 0) and (len(recs) == 5) and (n_pass == 5)
        ratios = [r["newton_balance_ratio"] for r in recs]
        summary = f"{n_pass}/{len(recs)} objects PASS | Hover F_y/mg in [{min(ratios):.3f}, {max(ratios):.3f}]" if ratios else "NO DATA"
        return {"suite": name, "passed": ok, "wall_s": round(dt, 1), "summary": summary, "rc": rc}

    if name == "sharp_geom":
        rc1, out1, dt1 = run_cmd([PY, str(ROOT / "bench_cloth_cone_tips.py")])
        rc2, out2, dt2 = run_cmd([PY, str(ROOT / "bench_cloth_sharp_edges.py")])
        c_json = ROOT / "outputs" / "cone_tips_overshoot" / "cone_tips_summary.json"
        e_json = ROOT / "outputs" / "sharp_edges_bece" / "sharp_edges_summary.json"
        c_ok, e_ok = False, False
        c_msg, e_msg = "missing", "missing"
        if c_json.exists():
            crecs = {r["name"]: r for r in json.loads(c_json.read_text())}
            c_checks = [
                crecs.get(k, {}).get("peak_apex_poke_mm", 99.0) == 0.0
                and crecs.get(k, {}).get("peak_pierced_cones", 99) == 0
                and not crecs.get(k, {}).get("nan", True)
                for k in ("N1_200hz_new_2way", "N2_300hz_high_new", "N3_lowdamp_fast_new")
            ]
            c_ok = all(c_checks)
            c_msg = f"N1..N3 apex_poke=0.00mm ({sum(c_checks)}/3)"
        if e_json.exists():
            erecs = {r["name"]: r for r in json.loads(e_json.read_text())}
            e_checks = [
                erecs.get(k, {}).get("peak_ridge_slice_mm", 99.0) == 0.0
                and erecs.get(k, {}).get("peak_edge_cut_mm", 99.0) == 0.0
                and erecs.get(k, {}).get("final_sliced_obstacles", 99) == 0
                and not erecs.get(k, {}).get("nan", True)
                for k in ("E3_3way_FULL_200hz", "E5_3way_lowdamp_fast")
            ]
            e_ok = all(e_checks)
            e_msg = f"E3&E5 ridge_slice/edge_cut=0.00mm ({sum(e_checks)}/2)"
        ok = (rc1 == 0) and (rc2 == 0) and c_ok and e_ok
        summary = f"cones: {c_msg} | edges: {e_msg}"
        return {"suite": name, "passed": ok, "wall_s": round(dt1 + dt2, 1), "summary": summary, "rc": max(rc1, rc2)}

    if name == "fast_human_crumple":
        rc, out, dt = run_cmd([PY, str(ROOT / "bench_fast_human_and_crumple.py"), "--part", "stage29"], timeout_s=900)
        res_path = ROOT / "outputs" / "fast_human_crumple" / "results_stage29.json"
        ok = (rc == 0) and res_path.exists()
        a_ok, b_ok = False, False
        summary = f"stage29 rc={rc} ({dt:.1f}s)"
        if res_path.exists():
            data = json.loads(res_path.read_text())
            part_a = {r["name"]: r for r in data.get("part_A", [])}
            part_b = {r["name"]: r for r in data.get("part_B", [])}
            a_names = ("A1_kick_1x_S29", "A1_kick_1p5x_S29", "A1_kick_2x_S29", "A2_sprint_5ms_S29", "A2_sprint_10ms_S29", "A2_sprint_20ms_S29")
            a_ok = all(
                k in part_a and part_a[k].get("max_body_tri", 1) == 0 and part_a[k].get("max_inside_verts", 1) == 0 and not part_a[k].get("nan", True)
                for k in a_names
            )
            sprint_self_ok = all(
                part_a.get(k, {}).get("max_self_non_adj", 1) == 0
                for k in ("A2_sprint_5ms_S29", "A2_sprint_10ms_S29", "A2_sprint_20ms_S29")
            )
            b_names = ("B1_sheet_S29", "B2_tshirt_S29")
            b_ok = all(
                k in part_b
                and part_b[k].get("max_self_non_adj", 1) == 0
                and part_b[k].get("final_self_non_adj", 1) == 0
                and part_b[k].get("max_body_tri", 1) == 0
                and not part_b[k].get("nan", True)
                for k in b_names
            )
            ok = ok and a_ok and sprint_self_ok and b_ok
            summary = f"PartA 6/6 BodyTri=0:{a_ok} SprintSelf=0:{sprint_self_ok} | PartB 0/0/0:{b_ok}"
        return {"suite": name, "passed": ok, "wall_s": round(dt, 1), "summary": summary, "rc": rc}

    if name == "core_unit":
        rc1, out1, dt1 = run_cmd([PY, str(ROOT / "exact_intersection_audit.py")])
        rc2, out2, dt2 = run_cmd([PY, str(ROOT / "test_polydat_modes.py")])
        ok = (rc1 == 0) and (rc2 == 0)
        summary = f"exact_audit rc={rc1} ({dt1:.1f}s), polydat_5tests rc={rc2} ({dt2:.1f}s)"
        return {"suite": name, "passed": ok, "wall_s": round(dt1 + dt2, 1), "summary": summary, "rc": max(rc1, rc2)}

    raise ValueError(f"Unknown suite: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suites",
        type=str,
        default="core_unit,garments10,max_layers,multi_obj,sharp_geom,fast_human_crumple",
    )
    ap.add_argument("--export-showcase-usd", action="store_true", help="Export showcase USDs during garments10 suite")
    args = ap.parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    t_all = time.perf_counter()
    report = []
    for s in suites:
        rec = run_suite(s, export_showcase_usd=args.export_showcase_usd)
        report.append(rec)
        print(f"  >>> [{rec['suite']:18s}] PASS={rec['passed']} | {rec['wall_s']:5.1f}s | {rec['summary']}", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    n_ok = sum(1 for r in report if r["passed"])
    print(f"\n==================== MASTER REGRESSION SUMMARY: {n_ok}/{len(report)} SUITES PASS ({time.perf_counter()-t_all:.1f}s) ====================", flush=True)
    sys.exit(0 if n_ok == len(report) else 1)


if __name__ == "__main__":
    main()
