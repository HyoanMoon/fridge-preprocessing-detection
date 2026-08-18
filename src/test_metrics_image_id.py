import sys; sys.path.insert(0, "src")

import metrics as m


def test_no_cross_image_matching():
    # An identical box in two different images: a prediction in image 0 must
    # NOT be credited against the truth in image 1 (the reference bug this fixes).
    box = (0, 0, 10, 10)
    preds = [m.Detection(box, "bottle", 0.9, image_id=0)]
    truths = [m.Truth(box, "bottle", image_id=1)]
    counts, _ = m.match(preds, truths)
    assert (counts.tp, counts.fp, counts.fn) == (0, 1, 1)


def test_same_image_still_matches():
    box = (0, 0, 10, 10)
    preds = [m.Detection(box, "bottle", 0.9, image_id=3)]
    truths = [m.Truth(box, "bottle", image_id=3)]
    counts, _ = m.match(preds, truths)
    assert (counts.tp, counts.fp, counts.fn) == (1, 0, 0)
