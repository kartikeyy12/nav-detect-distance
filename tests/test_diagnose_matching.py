from navdet.geometry.diagnose_matching import covered, diagnose_row, summarize

NAMES = {0: "cone", 1: "barrier", 3: "drum"}


def row(image="a.jpg", name="barrier", box=(0, 0, 100, 40)):
    left, top, right, bottom = box
    return {
        "image": image,
        "class": name,
        "left_px": left,
        "top_px": top,
        "right_px": right,
        "bottom_px": bottom,
    }


def test_covered_is_fraction_of_detection_inside_ground_truth():
    assert covered((0, 0, 10, 10), (0, 0, 100, 100)) == 1.0
    assert covered((50, 0, 150, 10), (0, 0, 100, 100)) == 0.5


def test_small_box_inside_long_barrier_fails_iou_but_counts_as_inside():
    detections = [{"class": 1, "conf": 0.6, "box": (10, 0, 40, 40)}]
    result = diagnose_row(row(), detections, NAMES)
    assert not result["iou0.5_conf0.25"]
    assert result["iou0.3_conf0.25"]
    assert result["inside_conf0.25"]


def test_low_confidence_detection_only_counts_at_low_threshold():
    detections = [{"class": 1, "conf": 0.1, "box": (0, 0, 100, 40)}]
    result = diagnose_row(row(), detections, NAMES)
    assert result["iou0.5_conf0.05"]
    assert not result["iou0.5_conf0.25"]


def test_summary_names_the_class_that_overlaps_missed_boxes():
    detections = {"a.jpg": [{"class": 3, "conf": 0.9, "box": (0, 0, 100, 40)}]}
    report = summarize([row()], detections, NAMES)
    assert report["barrier"]["all"]["iou0.5_conf0.05"] == 0.0
    assert report["barrier"]["all"]["what_overlaps_missed_boxes"] == {"drum": 1}


def test_visible_day_subset_drops_occluded_and_night_rows():
    clear = {**row(), "occlusion": 0.0, "night": False}
    hidden = {**row(image="b.jpg"), "occlusion": 0.8, "night": False}
    dark = {**row(image="c.jpg"), "occlusion": 0.0, "night": True}
    hit = [{"class": 1, "conf": 0.9, "box": (0, 0, 100, 40)}]
    detections = {"a.jpg": hit, "b.jpg": [], "c.jpg": []}
    report = summarize([clear, hidden, dark], detections, NAMES)
    assert report["barrier"]["all"]["gt_boxes"] == 3
    assert report["barrier"]["visible_day"]["gt_boxes"] == 1
    assert report["barrier"]["visible_day"]["iou0.5_conf0.25"] == 1.0
