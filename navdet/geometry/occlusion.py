def occlusion_fraction(target, occluders):
    area = (target["right_px"] - target["left_px"]) * (target["bottom_px"] - target["top_px"])
    if area <= 0:
        return 0.0
    worst = 0.0
    for other in occluders:
        if other["depth_center_m"] >= target["depth_near_face_m"]:
            continue
        width = min(target["right_px"], other["right_px"]) - max(
            target["left_px"], other["left_px"]
        )
        height = min(target["bottom_px"], other["bottom_px"]) - max(
            target["top_px"], other["top_px"]
        )
        if width > 0 and height > 0:
            worst = max(worst, width * height / area)
    return min(worst, 1.0)
