import sys; sys.path.insert(0, "src")

import numpy as np

import degrade as dg


def test_shape_and_dtype_preserved():
    img = np.full((60, 40, 3), 200, dtype=np.uint8)
    out = dg.degrade(img)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_darkens_the_image():
    img = np.full((60, 40, 3), 200, dtype=np.uint8)
    assert dg.degrade(img).mean() < img.mean() - 40  # clearly darker


def test_bottom_darker_than_top_vignette():
    img = np.full((100, 40, 3), 200, dtype=np.uint8)
    out = dg.degrade(img)
    assert out[:10].mean() > out[-10:].mean()  # lamp at the top


def test_deterministic_with_seed():
    img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
    assert np.array_equal(dg.degrade(img, seed=7), dg.degrade(img, seed=7))
