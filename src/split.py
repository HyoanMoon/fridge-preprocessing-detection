"""Deterministic dev/test split over the evaluation set.

Written once and read back on every run, so the same images always land in the
same half. Choosing the preprocessing condition on dev and reporting the final
numbers on test is what stops those numbers from being fitted to the data.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def make_split(images_dir: Path, out_path: Path, dev_frac: float = 0.55,
               seed: int = 0) -> dict:
    names = sorted(p.name for p in Path(images_dir).iterdir()
                   if p.suffix.lower() in IMAGE_SUFFIXES)
    random.Random(seed).shuffle(names)
    k = round(len(names) * dev_frac)
    result = {"dev": sorted(names[:k]), "test": sorted(names[k:])}
    Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_split(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    r = make_split(Path("data/eval/images"), Path("data/eval/split.json"))
    print(f"dev {len(r['dev'])}  test {len(r['test'])}  ->  data/eval/split.json")
