import cv2
import numpy as np
import pytest
import yaml

from navdet.optimize import benchmark
from navdet.optimize.benchmark import add_speedups, assemble_row, mean_speed
from navdet.optimize.export import (
    artifact_paths,
    calibration_paths,
    calibration_yaml,
    letterbox,
    precision_kwargs,
    quantize_onnx,
    replace,
)


def test_letterbox_pads_centered_and_scales():
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    tensor = letterbox(image, 64)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    assert tensor.min() >= 0 and tensor.max() <= 1
    assert tensor[0, 0, 0, 0] == pytest.approx(114 / 255)
    assert tensor[0, 0, 32, 32] == pytest.approx(1.0)
    assert tensor[0, 0, 63, 32] == pytest.approx(114 / 255)


def test_letterbox_converts_bgr_to_rgb():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    tensor = letterbox(image, 64)
    assert tensor[0, 2].min() == pytest.approx(1.0)
    assert tensor[0, 0].max() == 0


def test_precision_kwargs_follow_version():
    assert precision_kwargs(16, {"quantize": None}) == {"quantize": 16}
    assert precision_kwargs(8, {"quantize": None}) == {"quantize": 8}
    assert precision_kwargs(16, {"half": False}) == {"half": True}
    assert precision_kwargs(8, {"half": False}) == {"int8": True}


def test_artifact_paths_are_distinct(tmp_path):
    paths = artifact_paths("model", tmp_path)
    assert len(set(paths.values())) == len(paths)
    assert paths["trt_fp16"].suffix == ".engine"


def test_mean_speed_and_row_assembly():
    speed = mean_speed(
        [
            {"preprocess": 1.0, "inference": 8.0, "postprocess": 1.0},
            {"preprocess": 3.0, "inference": 12.0, "postprocess": 1.0},
        ]
    )
    assert speed == {"preprocess": 2.0, "inference": 10.0, "postprocess": 1.0}
    row = assemble_row(("a_cpu", "pt", "cpu", "fp32"), 5.25, {**speed, "count": 2}, {"mAP50": 0.5})
    assert row["total_ms"] == 13.0
    assert row["fps_end_to_end"] == pytest.approx(76.9)
    assert row["fps_model_only"] == 100.0
    assert row["mAP50"] == 0.5 and row["mAP50-95"] is None


def test_speedup_uses_same_device_baseline():
    def row(name, device, total):
        return {"name": name, "device": device, "total_ms": total}

    rows = add_speedups(
        [
            row("pt_fp32_cpu", "cpu", 100.0),
            row("onnx_int8_cpu", "cpu", 25.0),
            row("pt_fp32_gpu", "gpu", 10.0),
            row("trt_fp16_gpu", "gpu", 4.0),
        ]
    )
    assert [r["speedup_vs_baseline"] for r in rows] == [1.0, 4.0, 1.0, 2.5]


def test_speedup_without_baseline_is_none():
    rows = add_speedups([{"name": "trt_fp16_gpu", "device": "gpu", "total_ms": 4.0}])
    assert rows[0]["speedup_vs_baseline"] is None


def test_calibration_paths_are_seeded(tmp_path):
    for i in range(10):
        cv2.imwrite(str(tmp_path / f"{i}.jpg"), np.zeros((8, 8, 3), dtype=np.uint8))
    first = calibration_paths(tmp_path, 4, 0)
    assert first == calibration_paths(tmp_path, 4, 0)
    assert len(first) == 4


def tiny_conv_model(path, size):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    weight = numpy_helper.from_array(rng.normal(size=(8, 3, 3, 3)).astype(np.float32), "w")
    bias = numpy_helper.from_array(np.zeros(8, dtype=np.float32), "b")
    nodes = [
        helper.make_node("Conv", ["images", "w", "b"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 8, size, size])],
        [weight, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_quantize_onnx_produces_runnable_int8_model(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    source, target = tmp_path / "tiny.onnx", tmp_path / "tiny_int8.onnx"
    tiny_conv_model(source, 64)
    images = []
    for i in range(8):
        path = tmp_path / f"{i}.jpg"
        cv2.imwrite(str(path), np.random.default_rng(i).integers(0, 255, (48, 80, 3), np.uint8))
        images.append(path)
    method = quantize_onnx(source, target, images)
    assert method in ("percentile", "minmax")
    assert target.exists()
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    output = session.run(None, {"images": letterbox(cv2.imread(str(images[0])), 64)})[0]
    assert output.shape == (1, 8, 64, 64)
    assert any(n.op_type == "QuantizeLinear" for n in onnx.load(str(target)).graph.node)


class FakeRun:
    def __init__(self, returncode, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def test_run_child_reads_last_json_line(monkeypatch):
    output = FakeRun(0, 'noise\n{"mAP50": 0.5}\nmore noise\n')
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: output)
    assert benchmark.run_child("w.pt", "--child-time", "x") == {"mAP50": 0.5}


def test_run_child_reports_kill_and_errors(monkeypatch):
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: FakeRun(-9))
    with pytest.raises(RuntimeError, match="out of memory"):
        benchmark.run_child("w.pt")
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: FakeRun(1, "", "x\nboom"))
    with pytest.raises(RuntimeError, match="boom"):
        benchmark.run_child("w.pt")


def test_replace_keeps_directory_when_source_is_target(tmp_path):
    model = tmp_path / "model_int8_openvino_model"
    model.mkdir()
    (model / "a.xml").write_text("x")
    replace(model, model)
    assert (model / "a.xml").read_text() == "x"


def test_replace_moves_over_existing_target(tmp_path):
    source, target = tmp_path / "new", tmp_path / "old"
    source.mkdir()
    target.mkdir()
    (source / "a").write_text("new")
    (target / "b").write_text("old")
    replace(source, target)
    assert (target / "a").read_text() == "new"
    assert not (target / "b").exists()


def test_calibration_yaml_uses_train_images_only(tmp_path):
    train = tmp_path / "data" / "images" / "train"
    labels = tmp_path / "data" / "labels" / "train"
    train.mkdir(parents=True)
    labels.mkdir(parents=True)
    for index in range(5):
        cv2.imwrite(str(train / f"a{index}.jpg"), np.zeros((8, 8, 3), np.uint8))
        (labels / f"a{index}.txt").write_text("0 0.5 0.5 0.2 0.2")
    base = tmp_path / "data.yaml"
    base.write_text("path: /somewhere\ntrain: images/train\nval: images/val\nnames: {0: cone}\n")
    target = calibration_yaml(tmp_path / "out", base, train)
    config = yaml.safe_load(target.read_text())
    assert config["val"] == str(tmp_path / "out" / "calibration" / "images" / "val")
    assert "path" not in config
    assert config["names"] == {0: "cone"}
    assert len(list((tmp_path / "out" / "calibration" / "images" / "val").iterdir())) == 5
    assert len(list((tmp_path / "out" / "calibration" / "labels" / "val").iterdir())) == 5
