"""Loading images and their labels.

Labels use the YOLO text format — one line per object,
`class_id cx cy w h` with coordinates normalised to 0–1 — because that is what
every common annotation tool exports. Conversion to pixel corners happens on
load so the rest of the code never has to think about two coordinate systems.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import metrics as m

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    path: Path
    image: np.ndarray
    truths: list[m.Truth]

    @property
    def name(self) -> str:
        return self.path.name


def load_classes(path: Path) -> list[str]:
    """One class name per line, in the order the label ids refer to."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_labels(text: str, classes: list[str], width: int, height: int) -> list[m.Truth]:
    """YOLO-normalised centre/size → pixel corners.

    Malformed lines are skipped rather than crashing the run: one bad row in a
    hand-made file should not cost an entire evaluation, and the count of
    loaded objects is reported so silent loss is visible.
    """
    truths: list[m.Truth] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        if not (0 <= class_id < len(classes)):
            continue
        x1 = (cx - w / 2) * width
        y1 = (cy - h / 2) * height
        x2 = (cx + w / 2) * width
        y2 = (cy + h / 2) * height
        truths.append(m.Truth((x1, y1, x2, y2), classes[class_id]))
    return truths


def load(images_dir: Path, labels_dir: Path, classes: list[str]) -> list[Sample]:
    """Read every image that has a matching label file.

    An image without labels is ambiguous — it could be an empty shelf or an
    unlabelled one — and counting the second as the first would quietly turn
    every detection on it into a false positive. Unlabelled images are skipped
    and reported instead.
    """
    samples: list[Sample] = []
    skipped: list[str] = []

    for image_path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            skipped.append(image_path.name)
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            skipped.append(image_path.name)
            continue
        height, width = image.shape[:2]
        truths = parse_labels(label_path.read_text(encoding="utf-8"), classes, width, height)
        samples.append(Sample(image_path, image, truths))

    if skipped:
        print(f"  skipped {len(skipped)} image(s) with no usable label file: "
              f"{', '.join(skipped[:5])}{' …' if len(skipped) > 5 else ''}")
    return samples


def subset(samples: list[Sample], names) -> list[Sample]:
    """Keep only samples whose file name is in `names` — used for the dev/test split."""
    keep = set(names)
    return [s for s in samples if s.name in keep]


def describe(samples: list[Sample]) -> str:
    """Summarise the set — size, class balance, and how dark it actually is.

    Worth printing before any result. A detector that scores badly on twelve
    images of one class has told you very little, and the honest way to say so
    is to show the shape of the set next to the number.
    """
    import preprocess as pp

    if not samples:
        return "  (no samples)"

    counts: dict[str, int] = {}
    for sample in samples:
        for truth in sample.truths:
            counts[truth.label] = counts.get(truth.label, 0) + 1

    brightness = [pp.brightness(s.image) for s in samples]
    clipped = [pp.clipped_highlights(s.image) for s in samples]
    objects = sum(len(s.truths) for s in samples)

    lines = [
        f"  images            {len(samples)}",
        f"  labelled objects  {objects}  ({objects / len(samples):.1f} per image)",
        f"  mean brightness   {np.mean(brightness):.1f} / 255   "
        f"(min {min(brightness):.0f}, max {max(brightness):.0f})",
        f"  blown highlights  {np.mean(clipped) * 100:.1f}% of pixels on average",
        "  class balance",
    ]
    for label, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        share = count / objects * 100 if objects else 0
        bar = "█" * max(1, round(share / 4))
        lines.append(f"    {label:<16}{count:>4}  {share:>5.1f}%  {bar}")
    return "\n".join(lines)
