from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "README.md"
EDITS = [
    (
        "with 128 calibration images from the training set.",
        "with MinMax calibration on 64 training images.",
    ),
    (
        "`fused_calib` combines them.",
        (
            "`fused_calib` combines them. On cones the fused estimate is worse than `ground_calib` "
            "from 10 m on, because the size prior is biased high in these scenes and gets too much "
            "weight. On barriers, where the prior is closer, fusion is best or close to best."
        ),
    ),
    (
        "- Not done: YOLO26s",
        (
            "- Barriers are rarely matched on nuScenes with the detector boxes, so the barrier rows in "
            "the detector-box table rest on a handful of boxes.\n"
            "- The flow-based scale change does not follow ground truth on boxes this small (rank "
            "correlation near zero), so the flow code works but is not a usable time to collision "
            "signal here.\n"
            "- Not done: YOLO26s"
        ),
    ),
]


def main():
    text = PATH.read_text()
    for old, new in EDITS:
        if new in text:
            continue
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    PATH.write_text(text)


if __name__ == "__main__":
    main()
