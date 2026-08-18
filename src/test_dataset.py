import sys; sys.path.insert(0, "src")

from pathlib import Path

import numpy as np

import dataset as ds


def test_parse_labels_center_to_corners():
    # 100x100 image, class 0, centre (0.5,0.5), size (0.2,0.4) -> (40,30,60,70)
    truths = ds.parse_labels("0 0.5 0.5 0.2 0.4", ["bottle"], 100, 100)
    assert len(truths) == 1
    x1, y1, x2, y2 = truths[0].box
    assert (round(x1), round(y1), round(x2), round(y2)) == (40, 30, 60, 70)
    assert truths[0].label == "bottle"


def test_parse_skips_malformed_and_out_of_range():
    assert ds.parse_labels("garbage\n9 0.5 0.5 0.1 0.1", ["bottle"], 100, 100) == []


def test_subset_filters_by_name():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    s1 = ds.Sample(Path("a.jpg"), img, [])
    s2 = ds.Sample(Path("b.jpg"), img, [])
    assert [s.name for s in ds.subset([s1, s2], ["a.jpg"])] == ["a.jpg"]
