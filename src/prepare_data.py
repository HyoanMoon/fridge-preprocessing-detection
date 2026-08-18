"""Curate a balanced, fridge-relevant evaluation set from COCO val2017.

There was no time to photograph a real fridge, so instead of collecting and
hand-labelling images we curate them from COCO: keep only the eight
fridge-relevant classes, reuse COCO's clean ground-truth boxes, and (in
`degrade.py`) apply a synthetic fridge-degradation model to each image. This
removes both the shooting and the labelling bottleneck and lets the experiment
isolate one question — does preprocessing recover detection that the
degradation took away — on labels we can trust.

COCO stores class ids on its 80-class index; we keep only our eight and rewrite
them to 0-7 in `classes.txt` order, so nothing downstream ever sees COCO's
numbering. Images are downloaded, not committed: the repo ships this script and
the (small) label files, and anyone can reproduce the exact set by re-running it.
"""
from __future__ import annotations

import urllib.request
from collections import Counter
from pathlib import Path

# Our schema, in id order. Line number here == class id in the labels we write.
SCHEMA = ["bottle", "cup", "bowl", "apple", "orange", "banana", "carrot", "broccoli"]

# COCO 80-class id -> our 0-7 id.
COCO_TO_OURS = {39: 0, 41: 1, 45: 2, 47: 3, 49: 4, 46: 5, 51: 6, 50: 7}

SRC_LABELS = Path("data/coco_src/coco/labels/val2017")
OUT = Path("data/eval")
IMG_URL = "http://images.cocodataset.org/val2017/{stem}.jpg"

PER_CLASS_MIN = 12   # guarantee at least this many images per class
TARGET_TOTAL = 90    # then top up to roughly this many images


def our_classes_in(label_file: Path) -> set[int]:
    """The set of *our* class ids (0-7) present in one COCO label file."""
    ours: set[int] = set()
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if parts:
            coco_id = int(float(parts[0]))
            if coco_id in COCO_TO_OURS:
                ours.add(COCO_TO_OURS[coco_id])
    return ours


def select_balanced() -> tuple[list[Path], Counter]:
    """Pick images so every class clears a floor, preferring multi-class images.

    Phase 1 walks the richest images first and keeps any that still help a
    class below the floor, so rare classes (apple, broccoli) are not crowded
    out. Phase 2 tops the set up toward TARGET_TOTAL with the next richest
    images, which is what makes the dev/test split big enough to mean something.
    """
    files = sorted(SRC_LABELS.glob("*.txt"))
    file_classes = {f: our_classes_in(f) for f in files}
    files = [f for f in files if file_classes[f]]                 # drop irrelevant
    order = sorted(files, key=lambda f: -len(file_classes[f]))    # richest first

    chosen: dict[str, Path] = {}
    counts: Counter = Counter()

    for f in order:  # phase 1 — guarantee the per-class floor
        if all(counts[c] >= PER_CLASS_MIN for c in range(8)):
            break
        if any(counts[c] < PER_CLASS_MIN for c in file_classes[f]):
            chosen[f.stem] = f
            counts.update(file_classes[f])

    for f in order:  # phase 2 — top up to the target size
        if len(chosen) >= TARGET_TOTAL:
            break
        if f.stem not in chosen:
            chosen[f.stem] = f
            counts.update(file_classes[f])

    return list(chosen.values()), counts


def remap_label(label_file: Path) -> str:
    """Rewrite a COCO label file to our 0-7 ids, dropping non-schema classes."""
    out: list[str] = []
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        coco_id = int(float(parts[0]))
        if coco_id in COCO_TO_OURS:
            out.append(" ".join([str(COCO_TO_OURS[coco_id]), *parts[1:5]]))
    return "\n".join(out) + ("\n" if out else "")


def download_image(stem: str, dest: Path) -> bool:
    if dest.exists():
        return True
    req = urllib.request.Request(IMG_URL.format(stem=stem), headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            dest.write_bytes(r.read())
        return True
    except Exception as exc:  # noqa: BLE001 — one bad image should not stop the run
        print(f"  skip {stem}: {exc}")
        return False


def main() -> None:
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    (OUT / "classes.txt").write_text("\n".join(SCHEMA) + "\n", encoding="utf-8")

    chosen, counts = select_balanced()
    print(f"selected {len(chosen)} images  |  per-class image counts:")
    for c, name in enumerate(SCHEMA):
        print(f"  {name:<10}{counts[c]:>4}")

    print("downloading images from COCO ...")
    ok = 0
    for i, f in enumerate(chosen, 1):
        if download_image(f.stem, OUT / "images" / f"{f.stem}.jpg"):
            (OUT / "labels" / f"{f.stem}.txt").write_text(remap_label(f), encoding="utf-8")
            ok += 1
        if i % 20 == 0:
            print(f"  {i}/{len(chosen)}")
    print(f"done: {ok} images + labels written to {OUT}/")


if __name__ == "__main__":
    main()
