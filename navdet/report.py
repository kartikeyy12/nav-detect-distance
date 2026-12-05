import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
README_PATH = ROOT / "README.md"
MISSING = "Not produced in this run."
PLACEHOLDERS = ("FULL NAME", "PHONE NUMBER", "EMAIL ADDRESS")


def markdown_table(frame):
    columns = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def read_csv(name):
    path = RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def read_json(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


def flatten(data, prefix=""):
    rows = []
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            rows += flatten(value, f"{name} / ")
        else:
            rows.append((name, value))
    return rows


def json_table(data, headers=("metric", "value")):
    return markdown_table(pd.DataFrame(flatten(data), columns=list(headers)))


def section_dataset():
    counts, coco, pseudo = (
        read_csv("dataset_counts.csv"),
        read_json("coco_stop_sign_counts.json"),
        read_json("pseudo_stop_sign_counts.json"),
    )
    if counts is None:
        return MISSING
    wide = counts.pivot(index="class", columns="split", values="boxes").reset_index()
    wide.columns = ["class", "train boxes", "val boxes"]
    parts = [markdown_table(wide)]
    if coco and pseudo:
        coco_by_split = {row["split"]: row for row in coco}
        stop = pd.DataFrame(
            [
                [
                    "COCO stop sign boxes",
                    coco_by_split["train"]["boxes"],
                    coco_by_split["val"]["boxes"],
                ],
                [
                    "ROADWork stop sign boxes (pseudo labels)",
                    pseudo["train"]["boxes"],
                    pseudo["val"]["boxes"],
                ],
            ],
            columns=["stop sign source", "train", "val"],
        )
        parts.append(markdown_table(stop))
    return "\n\n".join(parts)


def section_detector():
    table = read_csv("detector_n.csv")
    if table is None:
        return MISSING
    in_domain = (table["set"] == "roadwork_val") & table["class"].isin(["cone", "barrier", "all"])
    clean = (table["set"] == "roadwork_val_clean") & (table["class"] == "all")
    coco = table["set"] == "coco_val"
    return markdown_table(table[in_domain | clean | coco])


def section_distance(name):
    table = read_csv(name)
    if table is None:
        return MISSING
    cone = (table["class"] == "cone") & (table["gt"] == "depth_center_m")
    barrier = (table["class"] == "barrier") & (table["gt"] == "depth_near_face_m")
    main = table[
        (cone | barrier) & ~table["estimator"].isin(["ground_fit", "size_adaptive"])
    ].copy()
    main["95% CI"] = main["ci95_low_pct"].astype(str) + " to " + main["ci95_high_pct"].astype(str)
    main["range_m"] = main["range_m"] + main["thin"].map({True: " (thin)", False: ""})
    columns = [
        "class",
        "range_m",
        "estimator",
        "boxes",
        "objects",
        "median_abs_err_pct",
        "95% CI",
        "bias_pct",
    ]
    return markdown_table(main[columns])


def section_geometry():
    checks = read_json("geometry_checks.json")
    if checks is None:
        return MISSING
    scenes = pd.DataFrame.from_dict(checks["scenes"], orient="index").reset_index(names="scene")
    heights = pd.DataFrame.from_dict(checks["heights"], orient="index").reset_index(names="class")
    rms = checks["pitch_fit_minus_mount_rms_deg"]
    return "\n\n".join(
        [
            markdown_table(scenes),
            f"RMS difference between fitted ground pitch and mount pitch: {rms} deg.",
            markdown_table(heights),
        ]
    )


def section_matching():
    summary = read_json("detected_matching.json")
    if summary is None:
        return ""
    rows = []
    for name, entry in summary.items():
        for subset in ("all", "visible_day"):
            if subset in entry:
                rows.append({"class": name, "subset": subset, **entry[subset]})
    settings = next(iter(summary.values()))
    note = (
        f"Matching at IoU {settings.get('match_iou')}, inference size {settings.get('imgsz')} px."
    )
    return note + "\n\n" + markdown_table(pd.DataFrame(rows))


def section_benchmark():
    table = read_csv("benchmark.csv")
    if table is None:
        return MISSING
    columns = [
        "name",
        "precision",
        "size_mb",
        "total_ms",
        "fps_end_to_end",
        "inference_ms",
        "fps_model_only",
        "mAP50",
        "mAP50-95",
        "speedup_vs_baseline",
    ]
    text = markdown_table(table[[c for c in columns if c in table.columns]])
    notes = read_json("benchmark_notes.json")
    if notes:
        hardware = {
            k: notes[k]
            for k in ("cpu_model", "logical_cpus", "gpu", "ultralytics", "onnxruntime", "tensorrt")
        }
        text += "\n\n" + json_table(hardware, ("setting", "value"))
        if notes.get("failed"):
            text += "\n\nExports or rows that failed:\n\n" + json_table(
                notes["failed"], ("row", "reason")
            )
    return text


def section_bev():
    table = read_csv("bev_error_mini.csv")
    return MISSING if table is None else markdown_table(table)


def section_summary(name):
    summary = read_json(name)
    return MISSING if summary is None else json_table(summary)


SECTIONS = {
    "dataset": section_dataset,
    "detector": section_detector,
    "distance_gt": lambda: section_distance("distance_error_mini.csv"),
    "distance_detected": lambda: section_distance("distance_error_detected_mini.csv"),
    "matching": section_matching,
    "geometry": section_geometry,
    "benchmark": section_benchmark,
    "bev": section_bev,
    "epipolar": lambda: section_summary("epipolar_summary.json"),
    "flow": lambda: section_summary("flow_summary.json"),
}


def fill(text):
    for name, builder in SECTIONS.items():
        pattern = re.compile(rf"<!-- BEGIN {name} -->\n.*?<!-- END {name} -->", re.DOTALL)
        block = f"<!-- BEGIN {name} -->\n{builder()}\n<!-- END {name} -->"
        text, count = pattern.subn(lambda m, b=block: b, text)
        if count != 1:
            raise SystemExit(f"README marker missing for {name}")
    return text


def main():
    text = fill(README_PATH.read_text())
    README_PATH.write_text(text)
    left = [p for p in PLACEHOLDERS if p in text]
    missing = [n for n, b in SECTIONS.items() if b() == MISSING]
    print("sections without results:", missing or "none")
    print("placeholders still in README:", left or "none")
    for char in ("\u2014", "\u2013"):
        if char in text:
            print("README contains a dash character, remove it")


if __name__ == "__main__":
    main()
