"""A synthetic model of what a refrigerator does to an image.

We have clean, well-lit COCO photographs with trustworthy boxes. To ask the
project's question — does preprocessing recover detection lost to fridge
conditions — we first have to *impose* those conditions. This module does that
and only that: it dims the frame, pulls it toward the cool blue of a fridge
lamp, darkens the lower shelves the lamp cannot reach, and adds the sensor
noise that low light always brings.

Every operation is photometric — it changes pixel values, never geometry — so
the COCO boxes stay exactly valid on the degraded image. The transform is
seeded per image, so the same photo degrades the same way on every run. The
defaults are tuned to a realistic fridge severity and then held fixed: the
environment is set once, and the experiment only varies the preprocessing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fridge:
    """Parameters of the degradation.

    Tuned so a detector loses a clear, *recoverable* amount of performance —
    enough to measure, not so much that nothing can be brought back.
    """
    exposure: float = 0.60      # global brightness multiplier (<1 darkens)
    blue_gain: float = 1.15     # cool lamp: lift blue channel
    red_gain: float = 0.85      # ... and drop red
    vignette: float = 0.35      # how much darker the bottom gets than the top (0..1)
    noise_sigma: float = 6.0    # gaussian sensor noise, in 0-255 units

    def __call__(self, image: np.ndarray, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        out = image.astype(np.float32)

        # 1. cool colour cast (OpenCV is BGR): lift blue, drop red
        out[:, :, 0] *= self.blue_gain
        out[:, :, 2] *= self.red_gain

        # 2. global underexposure
        out *= self.exposure

        # 3. top-lamp vignette — bright at the top row, fading toward the bottom,
        #    the way a single lamp leaves the lower shelves in shadow
        height = out.shape[0]
        gradient = np.linspace(1.0, 1.0 - self.vignette, height, dtype=np.float32)
        out *= gradient[:, None, None]

        # 4. sensor noise, which low light always makes visible
        out += rng.normal(0.0, self.noise_sigma, out.shape).astype(np.float32)

        return np.clip(out, 0, 255).astype(np.uint8)


# The single degradation the experiment uses. One fixed instance means every
# image is degraded to the same standard.
FRIDGE = Fridge()


def degrade(image: np.ndarray, seed: int = 0) -> np.ndarray:
    """Apply the fixed fridge degradation to one image."""
    return FRIDGE(image, seed=seed)
