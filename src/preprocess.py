"""OpenCV preprocessing for refrigerator interiors.

A fridge is a hard place to see. The only light is a small lamp at the top, so
the lower shelves fall away into noise; the walls and packaging are glossy, so
highlights blow out; and the light itself is cool, which pulls everything blue.
A detector trained on ordinary photographs meets none of those conditions.

Each step here is a separate, switchable function so the experiment can ask
which ones actually help rather than applying a bundle and hoping. Steps are
deliberately ordered: exposure first, colour second, noise last — denoising
before brightening amplifies whatever the denoiser left behind.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# ── individual steps ──────────────────────────────────────────────────────
def clahe(image: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation on lightness only.

    Plain equalisation lifts the dark shelves but also stretches the noise
    already living there. CLAHE works tile by tile and caps how far any one
    tile may stretch, which is the difference between reading a label in shadow
    and turning that shadow into confetti.

    Applied in LAB so contrast changes without shifting hue — a red apple that
    turns orange is a worse input than a dark one.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    equalised = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lightness)
    return cv2.cvtColor(cv2.merge((equalised, a, b)), cv2.COLOR_LAB2BGR)


def gamma(image: np.ndarray, value: float = 1.4) -> np.ndarray:
    """Raise midtones. Values above 1 brighten, below 1 darken.

    Complements CLAHE rather than repeating it: CLAHE redistributes contrast
    locally, gamma shifts the whole tone curve. Built as a lookup table because
    a per-pixel power on a full-size frame is wasteful when there are only 256
    possible inputs.
    """
    table = np.array([((i / 255.0) ** (1.0 / value)) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)


def gray_world(image: np.ndarray) -> np.ndarray:
    """Grey-world white balance — assumes the average scene is neutral.

    Fridge lamps are cool, and the blue cast that follows moves food colours
    away from anything a model has seen. The assumption fails when one colour
    genuinely dominates the frame, which is worth remembering when a shelf is
    packed with one product.
    """
    result = image.astype(np.float32)
    means = [result[:, :, c].mean() for c in range(3)]
    target = float(np.mean(means))
    for c in range(3):
        if means[c] > 0:
            result[:, :, c] *= target / means[c]
    return np.clip(result, 0, 255).astype(np.uint8)


def denoise(image: np.ndarray, strength: int = 5) -> np.ndarray:
    """Non-local means denoising.

    Run last, and gently. Brightening a dark frame makes sensor noise visible,
    but denoising is not free — it eats the fine texture that separates a lemon
    from an orange. The experiment exists to find out whether the trade pays.
    """
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def unsharp(image: np.ndarray, amount: float = 0.6, radius: int = 5) -> np.ndarray:
    """Sharpen by subtracting a blurred copy. Recovers edges denoising softened."""
    blurred = cv2.GaussianBlur(image, (radius | 1, radius | 1), 0)
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


# ── pipeline ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Pipeline:
    """A named combination of steps, so results can be attributed to a change.

    Comparing "with preprocessing" against "without" tells you a bundle helped
    but not which part of it did, and leaves you unable to drop the parts that
    cost time without helping.
    """
    name: str
    use_clahe: bool = False
    use_gamma: bool = False
    use_white_balance: bool = False
    use_denoise: bool = False
    use_unsharp: bool = False

    clip: float = 2.0
    gamma_value: float = 1.4
    denoise_strength: int = 5

    def __call__(self, image: np.ndarray) -> np.ndarray:
        out = image
        if self.use_clahe:
            out = clahe(out, clip=self.clip)
        if self.use_gamma:
            out = gamma(out, self.gamma_value)
        if self.use_white_balance:
            out = gray_world(out)
        if self.use_denoise:
            out = denoise(out, self.denoise_strength)
        if self.use_unsharp:
            out = unsharp(out)
        return out


# The conditions the experiment compares. `baseline` must stay first and must
# stay a no-op: every other number is only meaningful next to it.
CONDITIONS: list[Pipeline] = [
    Pipeline("baseline (no preprocessing)"),
    Pipeline("clahe", use_clahe=True),
    Pipeline("gamma", use_gamma=True),
    Pipeline("white balance", use_white_balance=True),
    Pipeline("denoise", use_denoise=True),
    Pipeline("clahe + gamma", use_clahe=True, use_gamma=True),
    Pipeline("clahe + white balance", use_clahe=True, use_white_balance=True),
    Pipeline("clahe + gamma + wb", use_clahe=True, use_gamma=True, use_white_balance=True),
    Pipeline("full + denoise", use_clahe=True, use_gamma=True,
             use_white_balance=True, use_denoise=True),
    Pipeline("full + denoise + sharpen", use_clahe=True, use_gamma=True,
             use_white_balance=True, use_denoise=True, use_unsharp=True),
]


# ── image statistics, for describing the dataset ──────────────────────────
def brightness(image: np.ndarray) -> float:
    """Mean lightness, 0–255. Used to show the dataset really is dark."""
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0].mean())


def contrast(image: np.ndarray) -> float:
    """Standard deviation of lightness."""
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0].std())


def clipped_highlights(image: np.ndarray, threshold: int = 250) -> float:
    """Fraction of pixels blown out — glare from packaging and fridge walls."""
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0]
    return float((lightness >= threshold).mean())
