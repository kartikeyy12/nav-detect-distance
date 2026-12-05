import re
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "README.md"

INTRO_OLD = "an object size prior and the ground plane, fused in log space."
INTRO_NEW = (
    "an object size prior, calibrated on the fly from nearby objects, and the ground plane, "
    "fused in log space."
)

ADAPTIVE_BULLET = (
    "- **Adaptive size prior.** The nuScenes height is the annotation box height, which is larger "
    "than the box the detector draws, so the fixed prior reads about 50 percent high. For cones and "
    "barriers the inference script therefore replaces `H` with the median height implied by the "
    "ground distance (`Z_ground * h_px / f`) of the other cones or barriers seen so far at 4 to "
    "25 m: earlier frames and the rest of the current frame, never the object itself. It needs "
    "three such samples. Until then the prior keeps its value with a 50 percent spread, so the "
    "estimate follows the ground distance. `--no-calibrate` turns it off.\n"
)

GT_ADDITION = (
    " `size_adaptive`, `fused_adaptive` and `fused_online` use the adaptive size prior from the "
    "Method section. `fused_adaptive` calibrates from the whole scene, including later frames, so "
    "it is not causal. `fused_online` only uses frames up to the current one, as the inference "
    "script does, so it is the number to read. With the fixed prior, `fused_calib` is worse than "
    "`ground_calib` for cones from 10 m on, because the prior is 30 to 60 percent too high for "
    "these boxes. `fused_online` removes most of that: for cones the median error is under 8 "
    "percent up to 30 m and 12 percent beyond, against 28 percent for ground only."
)

DETECTED_LINE = (
    "Same table, with the box coming from the detector (640 px, confidence 0.25) and matched to a "
    "ground truth box of the same class at IoU 0.3. The nuScenes box is the projection of a 3D "
    "cuboid and is looser than the object, so the usual 0.5 rejects correct detections: cone "
    "recall is 0.385 at IoU 0.5 and 0.695 at 0.3. `visible_day` leaves out ground truth boxes "
    "that a closer car or pedestrian covers by 30 percent or more, and night scenes. Running the "
    "detector at 960 px raises cone recall at IoU 0.3 to 0.773 (0.796 visible_day) with similar "
    "ground distance errors, and leaves barrier recall unchanged. Recall of that match:"
)

LIMITS = (
    "- Barriers are the weak class on nuScenes. Recall at IoU 0.3 is 0.04 (0.06 for visible "
    "daytime barriers) against 0.70 for cones, and the barrier distance rows rest on 14 boxes. "
    "The sheet below shows why: many ground truth barriers sit behind cars or pedestrians, some "
    "are night frames, far ones are single segments of a barrier line that the detector calls a "
    "drum, and for 160 of 235 visible daytime barriers no detection of any class overlaps the "
    "box. A larger inference size does not help. The 1,800 ROADWork training images do not cover "
    "this barrier type, so more training data is the fix, not a threshold.\n"
    "- The adaptive size prior needs three cones or barriers between 4 and 25 m, and its "
    "calibration inherits the flat road and mount assumptions of the ground estimate. On detector "
    "boxes beyond 30 m, `fused_online` (18 percent) is not better than ground only (14 percent) "
    "and the intervals overlap. The 50 percent spread used before calibration was chosen after "
    "seeing that the fixed prior reads about 50 percent high on these boxes, and everything was "
    "evaluated on 6 scenes.\n"
)

SHEET = (
    "![barrier sheet](docs/barrier_gallery.jpg)\n\n"
    "Green is nuScenes ground truth, red is the detector at confidence 0.05 and above, for 12 "
    "barriers spread over the scenes.\n\n"
)

OLD_FUSION_NOTE = re.compile(
    r" On cones the fused estimate is worse than `ground_calib` from 10 m on.*?"
    r"fusion is best or close to best\.",
    re.DOTALL,
)
OLD_BARRIER_BULLET = re.compile(r"^- Barriers are rarely matched on nuScenes.*\n", re.MULTILINE)


def apply(text):
    steps = []

    def step(name, done, change):
        if done:
            steps.append(f"already applied: {name}")
            return
        new = change()
        steps.append(f"applied: {name}" if new is not None else f"anchor missing: {name}")
        return new

    def edit(name, marker, change):
        nonlocal text
        new = step(name, marker in text, lambda: change(text))
        if new is not None:
            text = new

    edit("intro", INTRO_NEW, lambda t: t.replace(INTRO_OLD, INTRO_NEW) if INTRO_OLD in t else None)
    edit(
        "method bullet",
        "**Adaptive size prior.**",
        lambda t: (
            re.sub(
                r"(^- \*\*Fusion\.\*\*.*\n)",
                lambda m: m.group(1) + ADAPTIVE_BULLET,
                t,
                count=1,
                flags=re.MULTILINE,
            )
            if re.search(r"^- \*\*Fusion\.\*\*", t, re.MULTILINE)
            else None
        ),
    )
    text = OLD_FUSION_NOTE.sub("", text)
    edit(
        "ground truth box paragraph",
        "`fused_online` only uses frames",
        lambda t: (
            re.sub(
                r"(^Relative error against nuScenes depth.*)$",
                lambda m: m.group(1).rstrip() + GT_ADDITION,
                t,
                count=1,
                flags=re.MULTILINE,
            )
            if re.search(r"^Relative error against nuScenes depth", t, re.MULTILINE)
            else None
        ),
    )
    edit(
        "detector box paragraph",
        "at IoU 0.3. The nuScenes box",
        lambda t: (
            re.sub(
                r"^Same table, with the box coming from the detector.*$",
                lambda m: DETECTED_LINE,
                t,
                count=1,
                flags=re.MULTILINE,
            )
            if re.search(r"^Same table, with the box coming from the detector", t, re.MULTILINE)
            else None
        ),
    )
    text = OLD_BARRIER_BULLET.sub("", text)
    edit(
        "limitations",
        "Barriers are the weak class on nuScenes.",
        lambda t: (
            re.sub(
                r"(^- The detector is trained on road work imagery.*\n)",
                lambda m: m.group(1) + LIMITS,
                t,
                count=1,
                flags=re.MULTILINE,
            )
            if re.search(r"^- The detector is trained on road work imagery", t, re.MULTILINE)
            else None
        ),
    )
    edit(
        "barrier sheet",
        "docs/barrier_gallery.jpg",
        lambda t: (
            t.replace("## Reproduce", SHEET + "## Reproduce", 1) if "## Reproduce" in t else None
        ),
    )
    return text, steps


def main():
    text, steps = apply(PATH.read_text())
    PATH.write_text(text)
    print("\n".join(steps))


if __name__ == "__main__":
    main()
