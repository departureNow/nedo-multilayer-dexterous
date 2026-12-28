"""运行官方 NeDO 推理和离屏渲染，将真实录像及诊断汇总到本地项目主页。"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
WEB_OUTPUTS = ROOT.parent / "nedo" / "github_outputs"
WEIGHTS = ROOT / "checkpoints" / "2026-12-05.pt"
CASES = {
    "two-layers": "Two-Layer Outfit",
    "franka": "Franka Shirt Folding",
    "basketball": "Basketball",
    "breakdancing": "Breakdancing",
    "jump": "Jumping Dress",
    "ballet": "Ballet",
    "rumba": "Rumba · Stitched Dress",
    "kick": "High Kick · Stitched Dress",
    "sphere": "Cloth Sphere",
    "squishy-ball": "Squishy Ball",
    "twist": "Twisting Cloth",
    "teapot-flat": "Flat Teapot Recovery",
    "teapot-random": "Random Teapot Recovery",
    "beam-stiffness-ratio": "Stiffness Ratio · 100:1",
    "beam-mass-ratio": "Mass Ratio · 100:1",
}
DEFAULT_CASES = tuple(CASES)
DATA_ROOT = ROOT.parent / "nedo-examples"


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write_json(path, value):
    # 原子替换，避免网页读取到只写了一半的 JSON。
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def complete(folder):
    result = read_json(folder / "result.json", {})
    return (folder / "rollout.npz").is_file() and result.get("status") == "complete"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def describe_inputs(case):
    """记录实际输入；更换网格、配置、权重或源码后不可复用旧结果。"""
    config = ROOT / "examples/configs" / f"{case}.yaml"
    plan = yaml.safe_load(config.read_text(encoding="utf-8"))
    files = {str(config.relative_to(ROOT)): sha256(config),
             "config.yaml": sha256((config.parent / plan["base_config"]).resolve()),
             str(WEIGHTS.relative_to(ROOT)): sha256(WEIGHTS)}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(["git", "diff", "HEAD", "--", "nedo", "examples", "infer.py", "render.py"], cwd=ROOT)
    asset_kind = "official-procedural"
    mesh_counts = {}
    if plan.get("sequence"):
        source = (config.parent / plan["sequence"]).resolve()
        assets = [source] if source.suffix == ".npz" else [source / "garment.npz", source / "body.npz"]
        manifest = read_json(DATA_ROOT / "official-data.json", {})
        official = True
        for asset in assets:
            digest = sha256(asset)
            relative = str(asset.relative_to(DATA_ROOT))
            files[f"nedo-examples/{relative}"] = digest
            official &= manifest.get("files", {}).get(relative) == digest
        asset_kind = "official-dataset" if official else "local-unverified"
        mesh_file = source if source.suffix == ".npz" else source / "garment.npz"
        with np.load(mesh_file) as mesh:
            mesh_counts["vertices"] = len(mesh["vertices"] if "vertices" in mesh else mesh["rest"])
            if "tets" in mesh:
                mesh_counts["tets"] = len(mesh["tets"])
    elif plan.get("scene", {}).get("type") == "layered_beam":
        cells = np.array(plan["scene"]["cells"])
        mesh_counts = {"vertices": int(np.prod(cells + 1)), "tets": int(6 * np.prod(cells))}
    inputs = {"files": files, "revision": revision, "source_diff_sha256": hashlib.sha256(diff).hexdigest()}
    return {**inputs, "fingerprint": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
            "asset_kind": asset_kind, "mesh_counts": mesh_counts}


def execute(arguments, log, env=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT,
                                 env=env, stdout=handle, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"子进程退出码 {process.returncode}；日志：{log}")


def hardware():
    import torch
    if torch.cuda.is_available():
        return {"name": torch.cuda.get_device_name(), "source": "torch.cuda at inference time",
                "torch": torch.__version__, "cuda": torch.version.cuda}
    return {"name": "Unavailable", "source": "torch.cuda at inference time"}


def run_case(case, skip_existing):
    folder = OUTPUTS / case
    inputs = describe_inputs(case)
    previous = read_json(folder / "run_metadata.json", {})
    reuse = skip_existing and complete(folder) and previous.get("fingerprint") == inputs["fingerprint"]
    video = WEB_OUTPUTS / f"{case}.mp4"
    if not reuse:
        if not WEIGHTS.is_file():
            raise FileNotFoundError(WEIGHTS)
        # infer.py 要求输出目录不存在；保留旧数据，方便检查与恢复。
        if folder.exists() or video.exists():
            archive = OUTPUTS / "archive"
            archive.mkdir(parents=True, exist_ok=True)
            destination = archive / f"{case}-{uuid.uuid4().hex[:10]}"
            if folder.exists():
                folder.rename(destination)
            else:
                destination.mkdir()
            if video.exists():
                video.replace(destination / "published-rollout.mp4")
        publish_results([case], {})
        device = hardware()
        print(f"[{case}] official infer.py", flush=True)
        try:
            execute([ROOT / "infer.py", "--config", ROOT / "examples/configs" / f"{case}.yaml",
                     "--weights", WEIGHTS, "--output", folder], OUTPUTS / "logs" / f"{case}-infer.log")
        finally:
            if folder.is_dir():
                write_json(folder / "hardware.json", device)
                write_json(folder / "run_metadata.json", {**inputs, "started_at": datetime.now(timezone.utc).isoformat()})
    else:
        print(f"[{case}] reusing complete official rollout", flush=True)

    video_meta = read_json(folder / "video_metadata.json", {})
    if (reuse and video.is_file() and video_meta.get("fingerprint") == inputs["fingerprint"]
            and video_meta.get("sha256") == sha256(video)):
        print(f"[{case}] reusing MP4", flush=True)
        return
    print(f"[{case}] official render.py → {video}", flush=True)
    temporary = WEB_OUTPUTS / f".{case}.rendering.mp4"
    env = {**os.environ, "PYVISTA_OFF_SCREEN": "true"}
    try:
        execute([ROOT / "render.py", folder, "--output", temporary],
                OUTPUTS / "logs" / f"{case}-render.log", env)
        if not temporary.is_file() or not temporary.stat().st_size:
            raise RuntimeError("官方渲染器未生成有效文件")
        temporary.replace(video)
        write_json(folder / "video_metadata.json", {"sha256": sha256(video), "fingerprint": inputs["fingerprint"]})
    finally:
        temporary.unlink(missing_ok=True)


def element_counts(folder, data):
    recorded = read_json(folder / "run_metadata.json", {}).get("mesh_counts", {})
    if "tets" in recorded:
        return recorded["tets"], "input mesh recorded at inference time"
    # rollout 不包含体单元；从保存的 plan 和对应静止资产读取，不依赖求解器内部实现。
    plan = yaml.safe_load((folder / "plan.yaml").read_text(encoding="utf-8"))
    scene = plan.get("scene", {})
    if scene.get("type") == "layered_beam":
        return int(6 * np.prod(scene["cells"])), "procedural grid in saved plan.yaml"
    if scene.get("type") in ("squishy_ball", "teapot"):
        path = (ROOT / "examples/configs" / plan["sequence"]).resolve()
        if path.is_file():
            with np.load(path) as mesh:
                key = "vertices" if "vertices" in mesh else "rest"
                # 当前资产可能被用户换过；仅在初始帧与静止网格相符时采用体单元数量。
                rest = mesh[key].astype(np.float64)
                initial = data["positions"][0]
                if scene["type"] == "teapot" and scene["initialization"] == "flat":
                    rest[:, 1] = 0
                elif scene["type"] == "squishy_ball":
                    from scipy.spatial.transform import Rotation
                    rest -= (rest.min(0) + rest.max(0)) / 2
                    rest *= scene["diameter"] / np.ptp(rest, axis=0).max()
                    for axis, degrees in enumerate(scene.get("tilt_degrees", [0, 0, 0])):
                        rest = rest @ Rotation.from_rotvec(np.eye(3)[axis] * np.deg2rad(degrees)).as_matrix().T
                    rest[:, 1] += scene["drop_height"] - rest[:, 1].min()
                if rest.shape == initial.shape and np.allclose(rest, initial, atol=1e-6, rtol=1e-5):
                    return len(mesh["tets"]), str(path)
        return None, "original tetrahedron count unavailable"
    return 0, "cloth surface in rollout.npz"


def collect_case(case):
    folder = OUTPUTS / case
    result = read_json(folder / "result.json", {})
    video = WEB_OUTPUTS / f"{case}.mp4"
    record = {"id": case, "label": CASES[case], "status": result.get("status", "pending"),
              "video": f"./github_outputs/{case}.mp4" if video.is_file() and video.stat().st_size else None}
    record["video_sha256"] = read_json(folder / "video_metadata.json", {}).get("sha256")
    if not result or not (folder / "rollout.npz").is_file():
        return record
    rows = []
    metrics = folder / "metrics.jsonl"
    if metrics.is_file():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    final = rows[-1] if rows else {}
    energies = final.get("energy") or {}
    seconds = result.get("seconds")
    with np.load(folder / "rollout.npz") as data:
        tets, count_source = element_counts(folder, data)
        faces = len(data["faces"])
        metadata = read_json(folder / "run_metadata.json", {})
        rendered_vertices = int(data["positions"].shape[1])
        record.update(vertices=metadata.get("mesh_counts", {}).get("vertices", rendered_vertices),
                      rendered_vertices=rendered_vertices, faces=faces, tets=tets,
                      elements=None if tets is None else (tets or faces),
                      element_type="tets" if tets is None or tets else "triangles",
                      element_count_source=count_source, saved_frames=len(data["positions"]),
                      simulation_seconds=float(data["times"][-1]), playback_fps=1 / float(data["dt"]))
    record.update(asset_kind=metadata.get("asset_kind", "legacy-unverified"),
                  input_fingerprint=metadata.get("fingerprint"), revision=metadata.get("revision"))
    record.update(
        steps=result["steps"], total_steps=result["total_steps"], seconds=seconds,
        effective_fps=result["steps"] / seconds if seconds and seconds > 0 else None,
        hardware=read_json(folder / "hardware.json", {
            "name": "NVIDIA GeForce RTX 4090", "source": "user-reported hardware for existing rollout"}),
        bad_edge_fraction=final.get("bad_edge_fraction"), body_max_depth_mm=final.get("body_max_depth_mm"),
        final_energy=sum(energies.values()) if energies else None, final_energies=energies,
        final_metrics=final, official_result=result,
        peak_bad_edge_fraction=max((r["bad_edge_fraction"] for r in rows if "bad_edge_fraction" in r), default=None),
        peak_body_max_depth_mm=max((r["body_max_depth_mm"] for r in rows if "body_max_depth_mm" in r), default=None),
    )
    return record


def publish_results(selected, errors):
    cases = list(DEFAULT_CASES)
    records = []
    for case in cases:
        try:
            record = collect_case(case)
        except (OSError, ValueError, KeyError) as error:
            record = {"id": case, "label": CASES[case], "status": "failed", "video": None,
                      "error": str(error)}
            errors[case] = str(error)
        if case in errors:
            record["error"] = errors[case]
            record["status"] = "failed"
            record["video"] = None
        records.append(record)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    write_json(WEB_OUTPUTS / "github_results.json", {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
        "repository": "https://github.com/zhojyu/nedo", "revision": revision.stdout.strip() or None,
        "weights": "checkpoints/2026-12-05.pt",
        "metrics_note": "seconds = official result.json rollout wall time; effective_fps = steps / seconds; "
                        "final_energy = sum of official final energy terms; absent diagnostics are null, not zero. "
                        "Mesh counts exclude collider geometry. Existing GPU identity is user-reported unless recorded at inference.",
        "asset_note": "Each scene reports its own input provenance. Official dataset assets are verified against the downloaded archive; sphere and beams use the official procedural builders.",
        "cases": records,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, help="指定场景；默认全部十五个官方场景")
    parser.add_argument("--skip-existing", action="store_true", help="复用已完成的推理结果及已有 MP4")
    parser.add_argument("--publish-only", action="store_true", help="只刷新网页结果，不运行推理或渲染")
    args = parser.parse_args()
    selected = args.cases or list(DEFAULT_CASES)
    WEB_OUTPUTS.mkdir(parents=True, exist_ok=True)
    errors = {}
    if args.publish_only:
        publish_results(selected, errors)
        return 0
    for case in dict.fromkeys(selected):
        try:
            run_case(case, args.skip_existing)
        except (OSError, ValueError, RuntimeError) as error:
            errors[case] = str(error)
            print(f"[{case}] {error}", file=sys.stderr, flush=True)
        publish_results(selected, errors)
    print(f"Saved {WEB_OUTPUTS / 'github_results.json'}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
