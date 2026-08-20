"""Cross-check our mAP against pycocotools — the COCO team's reference scorer.

metrics.py computes IoU / precision / recall / mAP from scratch. To show that
implementation is trustworthy — not merely self-consistent — this feeds the
*exact same* predictions and ground-truth boxes to pycocotools, the standard
library the detection field reports COCO mAP with, and prints both numbers side
by side. Close agreement means an independent third party confirms our scoring.

    python src/verify_map.py
"""
from __future__ import annotations

import sys
import zlib
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset as ds       # noqa: E402
import degrade as dg       # noqa: E402
import detect as dt        # noqa: E402
import metrics as m        # noqa: E402
import preprocess as pp    # noqa: E402
import split as sp         # noqa: E402

IOU = 0.5
SCORE = 0.25


def collect():
    """Reproduce the reported condition (denoise on the test split) once, and
    return per-image predictions + ground truth so both scorers grade identically."""
    classes = ds.load_classes(Path("data/eval/classes.txt"))
    samples = ds.load(Path("data/eval/images"), Path("data/eval/labels"), classes)
    test = ds.subset(samples, sp.load_split(Path("data/eval/split.json"))["test"])
    detector = dt.Detector()
    condition = pp.Pipeline("denoise", use_denoise=True)

    preds, gts, sizes = [], [], []
    for s in test:
        processed = condition(dg.degrade(s.image, seed=zlib.crc32(s.name.encode())))
        preds.append(detector(processed))
        gts.append(s.truths)
        h, w = s.image.shape[:2]
        sizes.append((w, h))
    return classes, preds, gts, sizes


def our_map(preds, gts):
    flat_p, flat_t = [], []
    for i, (ps, ts) in enumerate(zip(preds, gts)):
        flat_p += [replace(p, image_id=i) for p in ps]
        flat_t += [replace(t, image_id=i) for t in ts]
    return m.evaluate("denoise", flat_p, flat_t, IOU, SCORE).mean_ap


def coco_map(classes, preds, gts, sizes):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cat_id = {name: i + 1 for i, name in enumerate(classes)}   # COCO wants 1-indexed
    images, annotations, detections = [], [], []
    ann_id = 1
    for i, (ps, ts, (w, h)) in enumerate(zip(preds, gts, sizes)):
        images.append({"id": i, "width": w, "height": h})
        for t in ts:
            x1, y1, x2, y2 = t.box
            annotations.append({"id": ann_id, "image_id": i, "category_id": cat_id[t.label],
                                "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            ann_id += 1
        for p in ps:
            x1, y1, x2, y2 = p.box
            detections.append({"image_id": i, "category_id": cat_id[p.label],
                               "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(p.score)})

    gt = COCO()
    gt.dataset = {"images": images, "annotations": annotations,
                  "categories": [{"id": c, "name": n} for n, c in cat_id.items()]}
    gt.createIndex()
    evl = COCOeval(gt, gt.loadRes(detections), "bbox")
    evl.evaluate(); evl.accumulate(); evl.summarize()
    return evl.stats[1]   # AP @ IoU=0.50


def main():
    classes, preds, gts, sizes = collect()
    ours = our_map(preds, gts)
    coco = coco_map(classes, preds, gts, sizes)
    print("\n============ mAP@0.5 cross-check (test split, denoise) ============")
    print(f"  our metrics.py : {ours:.3f}")
    print(f"  pycocotools    : {coco:.3f}")
    print(f"  difference     : {abs(ours - coco):.3f}")
    print("==================================================================")
    print("(small gaps are expected — COCO uses 101-point interpolation; close")
    print(" agreement means our from-scratch scoring is independently confirmed.)")


if __name__ == "__main__":
    main()
