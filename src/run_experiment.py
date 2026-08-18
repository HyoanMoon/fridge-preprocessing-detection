"""The experiment: does preprocessing recover detection lost to fridge conditions?

    python src/run_experiment.py

Every clean COCO image is first passed through the synthetic fridge degradation
(`degrade.py`), then through one preprocessing condition, then the detector.
Only the preprocessing changes between conditions, so a difference in the table
is attributable to it and nothing else.

Protocol:
  1. score all eight conditions on the DEV split, pick the best by F1;
  2. re-score baseline and that winner on the untouched TEST split.
Choosing on dev and reporting on test is what keeps the final numbers from
being fitted to the data.
"""

from __future__ import annotations

import argparse
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

import dataset as ds  # noqa: E402
import degrade as dg  # noqa: E402
import detect as dt  # noqa: E402
import metrics as m  # noqa: E402
import preprocess as pp  # noqa: E402
import split as sp  # noqa: E402


def _seed(name: str) -> int:
    """A stable per-image seed, so a photo degrades identically on every run."""
    return zlib.crc32(name.encode())


def run(samples, detector, condition, iou_threshold, score_threshold):
    """Score one condition over a split. Returns (Report, preprocessing ms/image).

    Latency times the preprocessing step only — not the degradation (that is the
    fixed environment) nor the detector (constant across conditions). The
    question is whether a preprocessing step earns its own cost.
    """
    predictions: list[m.Detection] = []
    truths: list[m.Truth] = []
    preprocess_ms = 0.0

    for i, sample in enumerate(samples):
        degraded = dg.degrade(sample.image, seed=_seed(sample.name))
        t0 = time.perf_counter()
        processed = condition(degraded)
        preprocess_ms += (time.perf_counter() - t0) * 1000

        for d in detector(processed):
            predictions.append(replace(d, image_id=i))
        for t in sample.truths:
            truths.append(replace(t, image_id=i))

    report = m.evaluate(condition.name, predictions, truths, iou_threshold, score_threshold)
    return report, preprocess_ms / max(1, len(samples))


def save_failure_overlays(samples, detector, condition, out_dir: Path,
                          iou_threshold, score_threshold, limit: int = 15) -> int:
    """Write annotated images where the winning condition still errs.

    Numbers say whether it improved; pictures say why. Only images that carry a
    false positive or a false negative are saved — those are the ones worth
    looking at. Truth is green, predictions are red.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for sample in samples:
        processed = condition(dg.degrade(sample.image, seed=_seed(sample.name)))
        dets = detector(processed)
        counts, _ = m.match(dets, sample.truths, iou_threshold, score_threshold)
        if counts.fp or counts.fn:
            cv2.imwrite(str(out_dir / f"{sample.path.stem}.jpg"),
                        dt.draw(processed, dets, sample.truths))
            saved += 1
            if saved >= limit:
                break
    print(f"  wrote {saved} failure overlay(s) to {out_dir}")
    return saved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/eval"))
    parser.add_argument("--split", type=Path, default=Path("data/eval/split.json"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--score", type=float, default=0.25)
    args = parser.parse_args()

    classes = ds.load_classes(args.data / "classes.txt")
    all_samples = ds.load(args.data / "images", args.data / "labels", classes)
    if not all_samples:
        print("No labelled images found. Run: python src/prepare_data.py")
        return 1

    spl = sp.load_split(args.split)
    dev = ds.subset(all_samples, spl["dev"])
    test = ds.subset(all_samples, spl["test"])
    args.results.mkdir(parents=True, exist_ok=True)

    print(f"\nEvaluation set — {args.data}  (dev {len(dev)}, test {len(test)})")
    print("Images are clean COCO frames put through a synthetic fridge degradation")
    print("(dark + cool cast + top-lamp vignette + noise); boxes are COCO ground truth.")

    detector = dt.Detector(weights=args.weights)
    print(f"\nDetector: {args.weights} (COCO-pretrained, not fine-tuned)")
    print(f"Scoring:  IoU >= {args.iou}, confidence >= {args.score}\n")

    # --- DEV: every condition -------------------------------------------------
    print("DEV — all conditions:")
    dev_reports: list[m.Report] = []
    dev_ms: dict[str, float] = {}
    for condition in pp.CONDITIONS:
        report, ms = run(dev, detector, condition, args.iou, args.score)
        dev_reports.append(report)
        dev_ms[condition.name] = ms
        print(f"  ran  {condition.name:<28} {ms:>6.1f} ms/img")

    dev_table = m.format_table(dev_reports)
    print("\n" + dev_table)
    (args.results / "dev_table.txt").write_text(dev_table + "\n", encoding="utf-8")

    baseline_cond = pp.CONDITIONS[0]
    best_idx = max(range(len(dev_reports)), key=lambda i: dev_reports[i].overall.f1)
    best_cond = pp.CONDITIONS[best_idx]
    print(f"\nBest on dev: {best_cond.name} (F1 {dev_reports[best_idx].overall.f1:.3f})")

    # --- TEST: baseline + winner ---------------------------------------------
    print("\nTEST — baseline vs winner:")
    test_conditions = [baseline_cond]
    if best_cond is not baseline_cond:
        test_conditions.append(best_cond)
    test_reports: list[m.Report] = []
    test_ms: dict[str, float] = {}
    for condition in test_conditions:
        report, ms = run(test, detector, condition, args.iou, args.score)
        test_reports.append(report)
        test_ms[condition.name] = ms

    test_table = m.format_table(test_reports)
    print("\n" + test_table)
    (args.results / "test_table.txt").write_text(test_table + "\n", encoding="utf-8")

    baseline_test = test_reports[0]
    best_test = test_reports[-1]

    print(f"\nPer-class (test, {best_test.name}):")
    print(m.format_per_class(best_test))

    delta = best_test.overall.f1 - baseline_test.overall.f1
    print()
    if delta <= 0.005:
        print("=> Preprocessing did not meaningfully help on the test split. That is")
        print("   a result, not a failure: it says the detector's misses under these")
        print("   fridge conditions are not fixed by exposure or colour correction.")
    else:
        overhead = test_ms[best_test.name] - test_ms[baseline_test.name]
        print(f"=> +{delta:.3f} F1 on test for {overhead:+.1f} ms/image of preprocessing.")
        print(f"   recall {baseline_test.overall.recall:.3f} -> {best_test.overall.recall:.3f}, "
              f"precision {baseline_test.overall.precision:.3f} -> {best_test.overall.precision:.3f}")

    print("\nWhat the errors would cost in the product:")
    print("  false negative -> an item in the fridge is missing from the inventory")
    print("  false positive -> the inventory lists food that is not there")

    print()
    save_failure_overlays(test, detector, best_cond,
                          args.results / "overlays", args.iou, args.score)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
