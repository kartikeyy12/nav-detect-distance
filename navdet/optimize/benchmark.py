import argparse
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import cv2
import pandas as pd

from navdet.evaluate import evaluate, image_lists
from navdet.optimize.export import (
    DEFAULT_WEIGHTS,
    EXPORT_DIR,
    MANIFEST_NAME,
    artifact_paths,
    build_all,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
IMGSZ = 640
CONFIDENCE = 0.25
WARMUP_IMAGES = 30
TIMED_IMAGES = 300
MAX_GPU_UTILIZATION = 20
ROWS = [
    ("pt_fp32_cpu", "pt", "cpu", "fp32"),
    ("pt_fp32_gpu", "pt", "gpu", "fp32"),
    ("pt_fp16_gpu", "pt", "gpu", "fp16"),
    ("onnx_fp32_cpu", "onnx_fp32", "cpu", "fp32"),
    ("onnx_int8_cpu", "onnx_int8", "cpu", "int8"),
    ("openvino_fp32_cpu", "openvino_fp32", "cpu", "fp32"),
    ("openvino_int8_cpu", "openvino_int8", "cpu", "int8"),
    ("trt_fp16_gpu", "trt_fp16", "gpu", "fp16"),
    ("trt_int8_gpu", "trt_int8", "gpu", "int8"),
]
COLUMNS = [
    "name",
    "artifact",
    "device",
    "precision",
    "size_mb",
    "preprocess_ms",
    "inference_ms",
    "postprocess_ms",
    "total_ms",
    "fps_end_to_end",
    "fps_model_only",
    "mAP50",
    "mAP50-95",
    "speedup_vs_baseline",
    "images_timed",
]


def device_argument(device):
    return 0 if device == "gpu" else "cpu"


def size_mb(path):
    path = Path(path)
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    return path.stat().st_size / 1e6


def mean_speed(speeds):
    keys = ("preprocess", "inference", "postprocess")
    return {k: sum(s[k] for s in speeds) / len(speeds) for k in keys}


def assemble_row(spec, artifact_size_mb, speed, accuracy):
    name, artifact, device, precision = spec
    total_ms = speed["preprocess"] + speed["inference"] + speed["postprocess"]
    return {
        "name": name,
        "artifact": artifact,
        "device": device,
        "precision": precision,
        "size_mb": round(artifact_size_mb, 2),
        "preprocess_ms": round(speed["preprocess"], 2),
        "inference_ms": round(speed["inference"], 2),
        "postprocess_ms": round(speed["postprocess"], 2),
        "total_ms": round(total_ms, 2),
        "fps_end_to_end": round(1000 / total_ms, 1),
        "fps_model_only": round(1000 / speed["inference"], 1),
        "mAP50": accuracy.get("mAP50"),
        "mAP50-95": accuracy.get("mAP50-95"),
        "speedup_vs_baseline": None,
        "images_timed": speed["count"],
    }


def add_speedups(rows):
    baseline = {r["device"]: r["total_ms"] for r in rows if r["name"] == f"pt_fp32_{r['device']}"}
    for row in rows:
        reference = baseline.get(row["device"])
        row["speedup_vs_baseline"] = round(reference / row["total_ms"], 2) if reference else None
    return rows


def load_model(path, artifact):
    from ultralytics import YOLO

    return YOLO(str(path)) if artifact == "pt" else YOLO(str(path), task="detect")


def time_model(model, paths, device, half):
    options = {"half": True} if half else {}

    def predict(path):
        image = cv2.imread(str(path))
        return model.predict(
            image,
            imgsz=IMGSZ,
            device=device_argument(device),
            conf=CONFIDENCE,
            verbose=False,
            **options,
        )[0].speed

    for path in paths[:WARMUP_IMAGES]:
        predict(path)
    speeds = [predict(path) for path in paths]
    return {**mean_speed(speeds), "count": len(speeds)}


def measure_accuracy(path, artifact, half, val_paths):
    model = load_model(path, artifact)
    on_gpu = artifact in ("pt", "trt_fp16", "trt_int8")
    batch = 16 if artifact == "pt" else 1
    rows = evaluate(model, "roadwork_val", val_paths, IMGSZ, batch, 0 if on_gpu else "cpu", half)
    overall = [r for r in rows if r[1] == "all"]
    if not overall:
        raise RuntimeError("no detections to score")
    return {"mAP50": round(overall[0][3], 4), "mAP50-95": round(overall[0][4], 4)}


def gpu_utilization():
    command = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
        return int(output.split()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def gpu_name():
    command = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def package_version(*names):
    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def run_child(weights, *arguments):
    command = [sys.executable, "-m", "navdet.optimize.benchmark", "--weights", str(weights)]
    result = subprocess.run(command + list(arguments), capture_output=True, text=True, check=False)
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if result.returncode != 0 or not lines:
        if result.returncode in (-9, 137):
            raise RuntimeError("process killed, most likely out of memory")
        tail = (result.stderr.strip().splitlines() or [f"exit code {result.returncode}"])[-1]
        raise RuntimeError(f"exit code {result.returncode}: {tail}")
    return json.loads(lines[-1])


def run_rows(weights, paths, manifest, only=None, on_row=None):
    rows, failed, accuracy_cache = [], {}, {}
    for spec in ROWS:
        name, artifact, _, precision = spec
        if only and name not in only:
            continue
        path = paths[artifact]
        if not path.exists():
            reason = manifest.get("failed", {}).get(artifact, "artifact missing")
            failed[name] = f"skipped: {reason}"
            continue
        half = precision == "fp16" and artifact == "pt"
        key = (artifact, half)
        if key not in accuracy_cache:
            options = ["--child-accuracy", artifact] + (["--half"] if half else [])
            try:
                accuracy_cache[key] = run_child(weights, *options)
            except RuntimeError as error:
                accuracy_cache[key] = {}
                failed[f"{name}:accuracy"] = str(error)
        try:
            speed = run_child(weights, "--child-time", name)
        except RuntimeError as error:
            failed[name] = str(error)
            continue
        rows.append(assemble_row(spec, size_mb(path), speed, accuracy_cache[key]))
        if on_row:
            on_row(rows, failed)
    return add_speedups(rows), failed


def run_as_child(args, weights, paths):
    val_paths = image_lists()["roadwork_val"]
    if args.child_accuracy:
        half = args.half
        print(
            json.dumps(
                measure_accuracy(paths[args.child_accuracy], args.child_accuracy, half, val_paths)
            )
        )
        return
    spec = next(s for s in ROWS if s[0] == args.child_time)
    _, artifact, device, precision = spec
    half = precision == "fp16" and artifact == "pt"
    model = load_model(paths[artifact], artifact)
    print(json.dumps(time_model(model, val_paths[:TIMED_IMAGES], device, half)))


def read_manifest(directory):
    path = directory / MANIFEST_NAME
    return json.loads(path.read_text()) if path.exists() else {}


def write_results(rows, failed, manifest):
    RESULTS_DIR.mkdir(exist_ok=True)
    table = pd.DataFrame(add_speedups([dict(r) for r in rows]), columns=COLUMNS)
    table.to_csv(RESULTS_DIR / "benchmark.csv", index=False)
    notes = {
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "gpu": gpu_name(),
        "ultralytics": package_version("ultralytics"),
        "onnxruntime": package_version("onnxruntime", "onnxruntime-gpu"),
        "tensorrt": package_version("tensorrt", "tensorrt-cu12"),
        "int8_calibration": manifest.get("int8_calibration"),
        "failed": {**manifest.get("failed", {}), **failed},
    }
    (RESULTS_DIR / "benchmark_notes.json").write_text(json.dumps(notes, indent=2))
    return table, notes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--rows", nargs="*")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--child-accuracy")
    parser.add_argument("--child-time")
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()

    if args.child_accuracy or args.child_time:
        weights = Path(args.weights)
        run_as_child(args, weights, artifact_paths(weights.stem))
        return

    utilization = gpu_utilization()
    if utilization is not None and utilization > MAX_GPU_UTILIZATION and not args.force:
        raise SystemExit(
            f"GPU utilization is {utilization} percent, stop other GPU work or use --force"
        )
    weights = Path(args.weights)
    if args.skip_export:
        manifest = read_manifest(EXPORT_DIR)
    else:
        manifest = build_all(weights, rebuild=args.rebuild)
    paths = artifact_paths(weights.stem)
    kept = []
    csv_path = RESULTS_DIR / "benchmark.csv"
    if args.rows and csv_path.exists():
        kept = [r for r in pd.read_csv(csv_path).to_dict("records") if r["name"] not in args.rows]

    def save(rows, failed):
        write_results(kept + rows, failed, manifest)

    rows, failed = run_rows(weights, paths, manifest, args.rows, save)
    table, notes = write_results(kept + rows, failed, manifest)
    print(table.to_string(index=False))
    print(json.dumps(notes["failed"], indent=2))


if __name__ == "__main__":
    main()
