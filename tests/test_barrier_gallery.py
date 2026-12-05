from navdet.geometry.barrier_gallery import crop_window, pick_rows


def test_crop_window_stays_inside_the_image():
    window = crop_window((10, 10, 60, 40), 1600, 900)
    assert window[0] == 0
    assert window[1] >= 0
    assert window[2] <= 1600
    assert window[3] <= 900


def test_pick_rows_returns_one_row_per_image_spread_out():
    rows = [{"image": f"{i // 2}.jpg"} for i in range(40)]
    picked = pick_rows(rows, 5)
    assert len(picked) == 5
    assert len({r["image"] for r in picked}) == 5
    assert picked[0]["image"] == "0.jpg"
    assert picked[-1]["image"] == "9.jpg"
