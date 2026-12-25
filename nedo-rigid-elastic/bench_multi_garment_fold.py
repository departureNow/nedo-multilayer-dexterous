"""Multi-category DexGarmentLab garment generalization benchmark for Mode A 5-finger Fast-GPU Pure NeDO.

Evaluates 10 real DexGarmentLab garments across 6 distinct categories under the identical
Stage-23 champion configuration (modeA_fastgpu_200hz_16_8, zero per-garment tuning).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from paths import WORK_ROOT, DEX_GARMENT_DIR as DEX_GARMENT, PYTHON_BIN
OUT_ROOT = WORK_ROOT / "outputs" / "multi_garment_bench"

BENCH_SUITE = [
    {
        "id": "01_crew_tnlc042",
        "category_cn": "长袖圆领卫衣(基准)",
        "usd": DEX_GARMENT / "Tops/NoCollar_Lsleeve_FrontClose/TNLC_042/TNLC_042_obj.usd",
        "color": "0.82,0.34,0.14",
        "export_usd": True,
    },
    {
        "id": "02_collar_tclc002",
        "category_cn": "长袖翻领上衣",
        "usd": DEX_GARMENT / "Tops/Collar_Lsleeve_FrontClose/TCLC_002/TCLC_002_obj.usd",
        "color": "0.22,0.42,0.62",
        "export_usd": False,
    },
    {
        "id": "03_hoodie_thlc009",
        "category_cn": "连帽长袖卫衣",
        "usd": DEX_GARMENT / "Tops/Hooded_Lsleeve_FrontClose/THLC_009/THLC_009_obj.usd",
        "color": "0.26,0.52,0.38",
        "export_usd": True,
    },
    {
        "id": "04_tshirt_tnsc043",
        "category_cn": "短袖T恤",
        "usd": DEX_GARMENT / "Tops/NoCollar_Ssleeve_FrontClose/TNSC_043/TNSC_043_obj.usd",
        "color": "0.20,0.46,0.72",
        "export_usd": True,
    },
    {
        "id": "05_jacket_tclo006",
        "category_cn": "前开拉链外套",
        "usd": DEX_GARMENT / "Tops/Collar_Lsleeve_FrontOpen/TCLO_006/TCLO_006_obj.usd",
        "color": "0.48,0.28,0.36",
        "export_usd": True,
    },
    {
        "id": "06_vest_tcnc029",
        "category_cn": "无袖背心",
        "usd": DEX_GARMENT / "Tops/Collar_noSleeve_FrontClose/TCNC_029/TCNC_029_obj.usd",
        "color": "0.74,0.56,0.22",
        "export_usd": True,
    },
    {
        "id": "07_trousers_pl001",
        "category_cn": "长裤(宽松直筒)",
        "usd": DEX_GARMENT / "Trousers/Long/PL_001/PL_001_obj.usd",
        "color": "0.24,0.32,0.46",
        "export_usd": True,
    },
    {
        "id": "08_trousers_pl003",
        "category_cn": "长裤(修身版型)",
        "usd": DEX_GARMENT / "Trousers/Long/PL_003/PL_003_obj.usd",
        "color": "0.30,0.36,0.44",
        "export_usd": False,
    },
    {
        "id": "09_dress_dlls008",
        "category_cn": "长袖长连衣裙",
        "usd": DEX_GARMENT / "Dress/Long_LongSleeve/DLLS_Dress008_0/DLLS_Dress008_0_obj.usd",
        "color": "0.68,0.26,0.40",
        "export_usd": True,
    },
    {
        "id": "10_dress_dsls015",
        "category_cn": "长袖中长连衣裙",
        "usd": DEX_GARMENT / "Dress/Short_LongSleeve/DSLS_Dress015/DSLS_Dress015_obj.usd",
        "color": "0.52,0.34,0.62",
        "export_usd": False,
    },
]


def main():
    parser = argparse.ArgumentParser(description="Run multi-garment generalization benchmark")
    parser.add_argument("--only", type=str, default="", help="Comma-separated subset of ids to run")
    parser.add_argument("--export-all-usd", action="store_true", help="Export USD/NPZ for all garments")
    parser.add_argument("--no-usd", action="store_true", help="Skip USD export for all garments")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    only_set = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else None

    results = []
    t_all = time.perf_counter()
    for item in BENCH_SUITE:
        gid = item["id"]
        if only_set and gid not in only_set:
            continue
        summary_json = OUT_ROOT / f"{gid}_summary.json"
        cmd = [
            PYTHON_BIN,
            str(WORK_ROOT / "run_gam_nedo_xhand_fold.py"),
            "--preset", "official",
            "--hz", "200",
            "--iters", "16",
            "--iters-low", "8",
            "--refresh-every", "8",
            "--no-body-ccd",
            "--five-finger",
            "--fn-limit", "65.0",
            "--fast-gpu",
            "--gam-seed", "0",
            "--garment-usd", str(item["usd"]),
            "--tag", gid,
            "--out-dir", str(OUT_ROOT),
            "--cloth-color", item["color"],
            "--summary-json", str(summary_json),
        ]
        if args.no_usd or (not args.export_all_usd and not item["export_usd"]):
            cmd.append("--no-usd")

        print(f"\n================ [{gid}] {item['category_cn']} ({item['usd'].parent.name}) ================", flush=True)
        proc = subprocess.run(cmd, cwd=str(WORK_ROOT), capture_output=True, text=True)
        for line in proc.stdout.splitlines():
            if any(k in line for k in ("[CONFIG", "settled:", "GAM (", "[SUMMARY", "  L_", "  R_")):
                print(line, flush=True)
        if proc.returncode != 0:
            print(f"[ERROR {gid}] rc={proc.returncode}\n{proc.stderr[-1000:]}", flush=True)
            results.append({"id": gid, "category_cn": item["category_cn"], "passed": False, "error": proc.stderr[-300:]})
            continue

        if summary_json.exists():
            rec = json.loads(summary_json.read_text(encoding="utf-8"))
            rec["id"] = gid
            rec["category_cn"] = item["category_cn"]
            results.append(rec)

    # Aggregate & print markdown table
    out_all = OUT_ROOT / "benchmark_results.json"
    out_all.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    n_pass = sum(1 for r in results if r.get("passed"))
    print(f"\n==================== MULTI-GARMENT BENCHMARK COMPLETE ({n_pass}/{len(results)} PASS, {time.perf_counter()-t_all:.1f}s) ====================", flush=True)
    header = f"{'ID':20s} | {'Type':8s} | {'Verts':5s} | {'sim-fps':7s} | {'AreaRed':7s} | {'MaxY':5s} | {'RelFn':5s} | {'Jit':5s} | {'Shat':4s} | {'VisPen':11s} | {'PASS'}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for r in results:
        if "error" in r:
            print(f"{r['id']:20s} | ERROR: {r['error'][:60]}", flush=True)
            continue
        vp = f"{r['vis_pen_verts']}v/{r['vis_pen_max_mm']:.2f}mm"
        print(
            f"{r['id']:20s} | {r['fold_type']:8s} | {r['n_verts']:5d} | "
            f"{r['sim_fps_30hz']:7.1f} | {r['area_reduce_pct']:6.1f}% | "
            f"{r['final_max_y_cm']:4.1f}c | {r.get('rel_tail_max_fn_n', 0.0):5.1f} | "
            f"{r['jitter_mm']:5.3f} | {r['end_shatter']:4d} | {vp:11s} | {'PASS' if r['passed'] else 'FAIL'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
