"""Download the COCO images for the labels committed to this repo.

The answer key (label files, class list, dev/test split) lives in the repo; the
images do not — they are COCO's, and re-downloading them keeps the repo small
and avoids re-hosting someone else's data. Every image the committed labels
refer to is one download away, so a fresh clone can reproduce the experiment
with:  python src/fetch_images.py  &&  python src/run_experiment.py
"""
from __future__ import annotations

from pathlib import Path

from prepare_data import download_image  # same script that curated the set

LABELS = Path("data/eval/labels")
IMAGES = Path("data/eval/images")


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    stems = [p.stem for p in sorted(LABELS.glob("*.txt"))]
    print(f"fetching {len(stems)} images from COCO ...")
    ok = sum(download_image(stem, IMAGES / f"{stem}.jpg") for stem in stems)
    print(f"done: {ok}/{len(stems)} images in {IMAGES}/")


if __name__ == "__main__":
    main()
