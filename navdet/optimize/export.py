import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

EXPORT_DIR = Path.home() / "data" / "export"
DATA_YAML = Path.home() / "data" / "navdet" / "data.yaml"
TRAIN_IMAGES = Path.home() / "data" / "navdet" / "images" / "train"
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "yolo26n_navdet.pt"
MANIFEST_NAME = "manifest.json"
IMGSZ = 640
PAD_VALUE = 114
CALIBRATION_IMAGES = 64
CALIBRATION_SEED = 0
CALIBRATION_METHODS = ("minmax",)
STEPS = ["onnx_fp32", "onnx_int8", "openvino_fp32", "openvino_int8", "trt_fp16", "trt_int8"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def artifact_paths(stem, directory=EXPORT_DIR):
    return {
        "pt": directory / f"{stem}.pt",
        "onnx_fp32": directory / f"{stem}_fp32.onnx",
        "onnx_int8": directory / f"{stem}_int8.onnx",
        "openvino_fp32": directory / f"{stem}_fp32_openvino_model",
        "openvino_int8": directory / f"{stem}_int8_openvino_model",
        "trt_fp16": directory / f"{stem}_fp16.engine",
        "trt_int8": directory / f"{stem}_int8.engine",
    }


def precision_kwargs(bits, defaults=None):
    if defaults is None:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        defaults = DEFAULT_CFG_DICT
    if "quantize" in defaults:
        return {"quantize": bits}
    return {"half": True} if bits == 16 else {"int8": True}


def letterbox(image, size=IMGSZ):
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_width, new_height = round(width * scale), round(height * scale)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    top, left = (size - new_height) // 2, (size - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    chw = canvas[:, :, ::-1].transpose(2, 0, 1)[None]
    return np.ascontiguousarray(chw, dtype=np.float32) / 255.0


def calibration_paths(directory=TRAIN_IMAGES, count=CALIBRATION_IMAGES, seed=CALIBRATION_SEED):
    paths = sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return random.Random(seed).sample(paths, min(count, len(paths)))


def calibration_yaml(directory=EXPORT_DIR, data_yaml=DATA_YAML, train_images=TRAIN_IMAGES):
    root = Path(directory) / "calibration"
    shutil.rmtree(root, ignore_errors=True)
    images, labels = root / "images" / "val", root / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    label_source = Path(str(train_images).replace("/images/", "/labels/"))
    for image in calibration_paths(train_images):
        shutil.copy2(image, images / image.name)
        label = label_source / f"{image.stem}.txt"
        if label.exists():
            shutil.copy2(label, labels / label.name)
    config = yaml.safe_load(Path(data_yaml).read_text())
    config.pop("path", None)
    config["train"] = config["val"] = str(images)
    target = root / "calibration.yaml"
    target.write_text(yaml.safe_dump(config))
    return target


def make_reader(input_name, paths, size):
    from onnxruntime.quantization import CalibrationDataReader

    class Reader(CalibrationDataReader):
        def __init__(self):
            super().__init__()
            self.items = iter(paths)

        def get_next(self):
            for path in self.items:
                image = cv2.imread(str(path))
                if image is not None:
                    return {input_name: letterbox(image, size)}
            return None

    return Reader()


def input_spec(model_path):
    import onnx

    graph_input = onnx.load(str(model_path)).graph.input[0]
    dims = [d.dim_value for d in graph_input.type.tensor_type.shape.dim]
    return graph_input.name, dims[2]


def preprocess_for_quantization(source, target):
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(str(source), str(target))
        return target
    except Exception:  # noqa: BLE001
        return source


def quantize_onnx(source, target, image_paths):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    source, target = Path(source), Path(target)
    prepared = preprocess_for_quantization(source, target.with_suffix(".prep.onnx"))
    input_name, size = input_spec(prepared)
    methods = {"percentile": CalibrationMethod.Percentile, "minmax": CalibrationMethod.MinMax}
    failures = []
    for method in CALIBRATION_METHODS:
        target.unlink(missing_ok=True)
        try:
            quantize_static(
                str(prepared),
                str(target),
                make_reader(input_name, image_paths, size),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                weight_type=QuantType.QInt8,
                activation_type=QuantType.QUInt8,
                op_types_to_quantize=["Conv"],
                calibrate_method=methods[method],
            )
            target.with_suffix(".prep.onnx").unlink(missing_ok=True)
            return method
        except Exception as error:  # noqa: BLE001
            failures.append(f"{method}: {type(error).__name__}: {error}")
    raise RuntimeError("; ".join(failures))


def replace(source, target):
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        return
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink(missing_ok=True)
    source.rename(target)


def export_with(weights, **options):
    from ultralytics import YOLO

    try:
        return Path(YOLO(str(weights)).export(**options))
    except (TypeError, SyntaxError):
        if "workspace" not in options:
            raise
        options.pop("workspace")
        return Path(YOLO(str(weights)).export(**options))


def export_onnx(paths):
    produced = export_with(paths["pt"], format="onnx", imgsz=IMGSZ, simplify=True, dynamic=False)
    replace(produced, paths["onnx_fp32"])


def export_openvino(paths, key, bits=None):
    options = {"format": "openvino", "imgsz": IMGSZ}
    if bits:
        options.update(precision_kwargs(bits), data=str(calibration_yaml()))
    replace(export_with(paths["pt"], **options), paths[key])


def export_engine(paths, key, bits):
    options = {
        "format": "engine",
        "imgsz": IMGSZ,
        "device": 0,
        "workspace": 2,
        **precision_kwargs(bits),
    }
    if bits == 8:
        options["data"] = str(calibration_yaml())
    replace(export_with(paths["pt"], **options), paths[key])


def run_step(weights, name, directory=EXPORT_DIR):
    paths = artifact_paths(Path(weights).stem, directory)
    notes = {}
    if name == "onnx_fp32":
        export_onnx(paths)
    elif name == "onnx_int8":
        notes["int8_calibration"] = quantize_onnx(
            paths["onnx_fp32"], paths["onnx_int8"], calibration_paths()
        )
    elif name.startswith("openvino"):
        export_openvino(paths, name, 8 if name.endswith("int8") else None)
    else:
        export_engine(paths, name, 8 if name.endswith("int8") else 16)
    (directory / f"step_{name}.json").write_text(json.dumps(notes))


def run_in_subprocess(weights, name):
    command = [sys.executable, "-m", "navdet.optimize.export", "--weights", str(weights)]
    result = subprocess.run(command + ["--step", name], capture_output=True, text=True, check=False)
    if result.returncode == 0:
        return None
    if result.returncode in (-9, 137):
        return "process killed, most likely out of memory"
    lines = result.stderr.strip().splitlines()
    return lines[-1] if lines else f"exit code {result.returncode}"


def build_all(weights, directory=EXPORT_DIR, rebuild=False):
    weights = Path(weights)
    directory.mkdir(parents=True, exist_ok=True)
    paths = artifact_paths(weights.stem, directory)
    if weights.resolve() != paths["pt"].resolve():
        shutil.copy2(weights, paths["pt"])
    failed, notes = {}, {}
    for name in STEPS:
        if paths[name].exists() and not rebuild:
            continue
        reason = run_in_subprocess(paths["pt"], name)
        if reason:
            failed[name] = reason
    for name in STEPS:
        note_path = directory / f"step_{name}.json"
        if note_path.exists() and paths[name].exists():
            notes.update(json.loads(note_path.read_text()))
    manifest = {
        "artifacts": {k: str(v) for k, v in paths.items() if v.exists()},
        "failed": failed,
        **notes,
    }
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--step", choices=STEPS)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.step:
        run_step(args.weights, args.step)
        return
    print(json.dumps(build_all(args.weights, rebuild=args.rebuild), indent=2))


if __name__ == "__main__":
    main()
