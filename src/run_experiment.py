"""The experiment: does preprocessing change what the detector finds?

    python src/run_experiment.py --data data/eval
    python src/run_experiment.py --data data/eval --save-overlays out/

Runs the same detector over the same images under every preprocessing
condition and scores each with the same metrics. Only one thing varies between
rows, so a difference in the table can be attributed to the preprocessing and
nothing else.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

import dataset as ds  # noqa: E402
import detect as dt  # noqa: E402
import metrics as m  # noqa: E402
import preprocess as pp  # noqa: E402


def run(samples: list[ds.Sample], detector: dt.Detector, condition: pp.Pipeline,
        iou_threshold: float, score_threshold: float) -> tuple[m.Report, float]:
    """Score one condition over the whole set. Returns the report and ms/image.

    Latency is measured because preprocessing is not free. A step that adds a
    point of recall and 200 ms per frame is a different proposition on a
    refrigerator's embedded board than on a workstation.
    """
    predictions: list[m.Detection] = []
    truths: list[m.Truth] = []
    started = time.perf_counter()

    for sample in samples:
        processed = condition(sample.image)
        predictions.extend(detector(processed))
        truths.extend(sample.truths)

    elapsed_ms = (time.perf_counter() - started) * 1000 / max(1, len(samples))
    report = m.evaluate(condition.name, predictions, truths, iou_threshold, score_threshold)
    return report, elapsed_ms


def save_overlays(samples: list[ds.Sample], detector: dt.Detector,
                  condition: pp.Pipeline, out_dir: Path, limit: int = 12) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sample in samples[:limit]:
        processed = condition(sample.image)
        canvas = dt.draw(processed, detector(processed), sample.truths)
        cv2.imwrite(str(out_dir / f"{sample.path.stem}.jpg"), canvas)
    print(f"  wrote {min(limit, len(samples))} overlay(s) to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/eval"),
                        help="folder containing images/, labels/ and classes.txt")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--score", type=float, default=0.25,
                        help="confidence cut-off for precision/recall (mAP sweeps it anyway)")
    parser.add_argument("--save-overlays", type=Path, default=None,
                        help="write annotated images for the best condition")
    args = parser.parse_args()

    classes_file = args.data / "classes.txt"
    if not classes_file.exists():
        print(f"No classes.txt in {args.data}.  See LABELING.md for the expected layout.")
        return 1

    classes = ds.load_classes(classes_file)
    samples = ds.load(args.data / "images", args.data / "labels", classes)
    if not samples:
        print("No labelled images found.")
        return 1

    print(f"\nEvaluation set — {args.data}")
    print(ds.describe(samples))

    detector = dt.Detector(weights=args.weights)
    print(f"\nDetector: {args.weights} (COCO-pretrained, not fine-tuned)")
    print(f"Scoring:  IoU ≥ {args.iou}, confidence ≥ {args.score}\n")

    reports: list[m.Report] = []
    timings: dict[str, float] = {}
    for condition in pp.CONDITIONS:
        report, ms = run(samples, detector, condition, args.iou, args.score)
        reports.append(report)
        timings[condition.name] = ms
        print(f"  ran  {condition.name:<28} {ms:>7.1f} ms/image")

    print("\n" + m.format_table(reports))

    baseline = reports[0]
    best = max(reports, key=lambda r: r.overall.f1)
    print(f"\nBaseline F1 {baseline.overall.f1:.3f}  →  best "
          f"{best.overall.f1:.3f} ({best.name})")

    delta = best.overall.f1 - baseline.overall.f1
    if delta <= 0.01:
        print("→ Preprocessing did not meaningfully help on this set. That is a")
        print("  result, not a failure — it says the detector's misses are not")
        print("  caused by exposure or colour, and points at the next thing to try.")
    else:
        overhead = timings[best.name] - timings[baseline.name]
        print(f"→ +{delta:.3f} F1 for {overhead:+.1f} ms/image.")
        print(f"  Recall {baseline.overall.recall:.3f} → {best.overall.recall:.3f}, "
              f"precision {baseline.overall.precision:.3f} → {best.overall.precision:.3f}.")

    print("\nWhat the errors cost here:")
    print("  false negative → an item in the fridge is missing from the inventory")
    print("  false positive → the inventory lists food that is not there")

    if args.save_overlays:
        print()
        save_overlays(samples, detector, best, args.save_overlays)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
