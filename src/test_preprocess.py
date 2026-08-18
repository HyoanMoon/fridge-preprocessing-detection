import sys; sys.path.insert(0, "src")

import numpy as np

import preprocess as pp


def test_baseline_is_identity():
    img = np.random.randint(0, 255, (40, 60, 3), dtype=np.uint8)
    assert np.array_equal(pp.CONDITIONS[0](img), img), "baseline must not alter the image"


def test_exactly_eight_conditions():
    assert len(pp.CONDITIONS) == 8
    assert pp.CONDITIONS[0].name.startswith("none")


def test_steps_preserve_shape_and_dtype():
    img = np.random.randint(0, 255, (40, 60, 3), dtype=np.uint8)
    for cond in pp.CONDITIONS:
        out = cond(img)
        assert out.shape == img.shape and out.dtype == img.dtype, cond.name
