"""Checks on the metrics maths. No model, no images, no network.

    python src/test_metrics.py

The scoring code is what every later claim rests on, so it is tested against
cases worked out by hand rather than against whatever the detector returns.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics as m  # noqa: E402

PASS = FAIL = 0


def check(name: str, got, want, tol: float = 1e-6) -> None:
    global PASS, FAIL
    ok = abs(got - want) <= tol if isinstance(want, float) else got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  got {got!r}, want {want!r}"))
    PASS, FAIL = (PASS + 1, FAIL) if ok else (PASS, FAIL + 1)


D, T = m.Detection, m.Truth

print("iou")
check("identical boxes", m.iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
check("no overlap", m.iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
check("touching edges only", m.iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0)
check("half overlap", m.iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
check("contained box", m.iou((0, 0, 10, 10), (0, 0, 5, 10)), 50 / 100)
check("order does not matter",
      m.iou((0, 0, 10, 10), (5, 5, 15, 15)), m.iou((5, 5, 15, 15), (0, 0, 10, 10)))
check("degenerate box", m.iou((0, 0, 0, 0), (0, 0, 10, 10)), 0.0)

print("\nmatching")
counts, _ = m.match([D((0, 0, 10, 10), "apple", 0.9)], [T((0, 0, 10, 10), "apple")])
check("clean hit → 1 TP", (counts.tp, counts.fp, counts.fn), (1, 0, 0))

counts, _ = m.match([D((0, 0, 10, 10), "apple", 0.9)], [T((0, 0, 10, 10), "bottle")])
check("right box, wrong class → FP + FN", (counts.tp, counts.fp, counts.fn), (0, 1, 1))

counts, _ = m.match([D((0, 0, 10, 10), "apple", 0.9)], [T((30, 30, 40, 40), "apple")])
check("missed object → FP + FN", (counts.tp, counts.fp, counts.fn), (0, 1, 1))

# Two predictions on one object: the extra one is spam, not a bonus.
counts, _ = m.match(
    [D((0, 0, 10, 10), "apple", 0.9), D((1, 1, 11, 11), "apple", 0.8)],
    [T((0, 0, 10, 10), "apple")],
)
check("duplicate detection → 1 TP + 1 FP", (counts.tp, counts.fp, counts.fn), (1, 1, 0))

# Confidence order decides who claims the truth box.
counts, pairs = m.match(
    [D((5, 5, 15, 15), "apple", 0.6), D((0, 0, 10, 10), "apple", 0.95)],
    [T((0, 0, 10, 10), "apple")],
)
check("higher confidence claims first", pairs[0][0].score, 0.95)

counts, _ = m.match([], [T((0, 0, 10, 10), "apple")])
check("no predictions → all FN", (counts.tp, counts.fp, counts.fn), (0, 0, 1))

counts, _ = m.match([D((0, 0, 10, 10), "apple", 0.9)], [])
check("no truth → all FP", (counts.tp, counts.fp, counts.fn), (0, 1, 0))

counts, _ = m.match(
    [D((0, 0, 10, 10), "apple", 0.9)], [T((6, 0, 16, 10), "apple")], iou_threshold=0.5
)
check("overlap below threshold rejected", counts.tp, 0)

print("\nscore threshold")
preds = [D((0, 0, 10, 10), "apple", 0.9), D((50, 50, 60, 60), "apple", 0.1)]
truth = [T((0, 0, 10, 10), "apple"), T((50, 50, 60, 60), "apple")]
lo, _ = m.match(preds, truth, score_threshold=0.0)
hi, _ = m.match(preds, truth, score_threshold=0.5)
check("low threshold finds both", lo.tp, 2)
check("high threshold drops the weak one", (hi.tp, hi.fn), (1, 1))
check("raising threshold cannot lower precision", hi.precision >= lo.precision, True)

print("\ncounts")
c = m.Counts(tp=3, fp=1, fn=2)
check("precision", c.precision, 0.75)
check("recall", c.recall, 0.6)
check("f1", c.f1, 2 * 0.75 * 0.6 / (0.75 + 0.6))
check("empty counts do not divide by zero", m.Counts().f1, 0.0)
check("counts add", (m.Counts(1, 2, 3) + m.Counts(4, 5, 6)).tp, 5)

print("\naverage precision")
check("perfect detector", m.average_precision(
    [D((0, 0, 10, 10), "a", 0.9)], [T((0, 0, 10, 10), "a")]), 1.0)
check("nothing found", m.average_precision([], [T((0, 0, 10, 10), "a")]), 0.0)
check("no ground truth", m.average_precision([D((0, 0, 10, 10), "a", 0.9)], []), 0.0)

# Half the objects found, with the correct one ranked first.
ap = m.average_precision(
    [D((0, 0, 10, 10), "a", 0.9), D((99, 99, 100, 100), "a", 0.4)],
    [T((0, 0, 10, 10), "a"), T((50, 50, 60, 60), "a")],
)
check("half found → AP about 0.5", 0.45 <= ap <= 0.55, True)

# Same detections, but a false positive ranked above the true one.
good = m.average_precision(
    [D((0, 0, 10, 10), "a", 0.9), D((99, 99, 100, 100), "a", 0.2)],
    [T((0, 0, 10, 10), "a")],
)
bad = m.average_precision(
    [D((0, 0, 10, 10), "a", 0.2), D((99, 99, 100, 100), "a", 0.9)],
    [T((0, 0, 10, 10), "a")],
)
check("confident false positive scores worse", bad < good, True)

print("\nreport")
report = m.evaluate(
    "test",
    [D((0, 0, 10, 10), "apple", 0.9), D((0, 0, 10, 10), "bottle", 0.8)],
    [T((0, 0, 10, 10), "apple"), T((40, 40, 50, 50), "bottle")],
)
check("per-class keys", sorted(report.per_class), ["apple", "bottle"])
check("overall aggregates classes", report.overall.tp, 1)
check("apple found", report.per_class["apple"].tp, 1)
check("bottle missed", report.per_class["bottle"].fn, 1)
check("mean AP averages classes", 0.0 <= report.mean_ap <= 1.0, True)

table = m.format_table([report])
check("table has a header", "precision" in table, True)
check("table has the condition name", "test" in table, True)

print("\n" + "=" * 50)
print(f"{PASS}/{PASS + FAIL} checks passed")
raise SystemExit(1 if FAIL else 0)
