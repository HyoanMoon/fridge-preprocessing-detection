"""Detection metrics — IoU matching, precision / recall / F1, mAP@0.5.

Written before any model is run. A detector's output is easy to look at and
feel good about; deciding in advance how it will be scored is what stops the
evaluation from bending toward whatever the model happens to produce.

Boxes are (x1, y1, x2, y2) in pixels. Predictions carry a class and a
confidence score; ground truth carries a class only.
"""

from __future__ import annotations

from dataclasses import dataclass, field


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    box: Box
    label: str
    score: float = 1.0
    image_id: int = 0   # a box may only match ground truth from the same image


@dataclass(frozen=True)
class Truth:
    box: Box
    label: str
    image_id: int = 0


@dataclass(frozen=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        found = self.tp + self.fp
        return self.tp / found if found else 0.0

    @property
    def recall(self) -> float:
        actual = self.tp + self.fn
        return self.tp / actual if actual else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match(
    predictions: list[Detection],
    truths: list[Truth],
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
) -> tuple[Counts, list[tuple[Detection, Truth, float]]]:
    """Greedily pair predictions to ground truth, highest confidence first.

    Each ground-truth box can be claimed once. A second prediction covering the
    same object is a false positive, not a second hit — otherwise a detector
    that fires ten boxes at everything would score well.
    """
    kept = sorted(
        (p for p in predictions if p.score >= score_threshold),
        key=lambda p: -p.score,
    )
    unclaimed = list(truths)
    pairs: list[tuple[Detection, Truth, float]] = []
    tp = fp = 0

    for pred in kept:
        best, best_iou = None, 0.0
        for truth in unclaimed:
            if truth.label != pred.label or truth.image_id != pred.image_id:
                continue
            overlap = iou(pred.box, truth.box)
            if overlap > best_iou:
                best, best_iou = truth, overlap

        if best is not None and best_iou >= iou_threshold:
            unclaimed.remove(best)
            pairs.append((pred, best, best_iou))
            tp += 1
        else:
            fp += 1

    return Counts(tp=tp, fp=fp, fn=len(unclaimed)), pairs


def average_precision(
    predictions: list[Detection],
    truths: list[Truth],
    iou_threshold: float = 0.5,
) -> float:
    """Area under the precision-recall curve, 101-point interpolation (COCO).

    Sweeping the confidence threshold instead of fixing one keeps the number
    from depending on a cut-off nobody has justified yet.
    """
    total = len(truths)
    if total == 0:
        return 0.0

    kept = sorted(predictions, key=lambda p: -p.score)
    unclaimed = list(truths)
    hits: list[int] = []

    for pred in kept:
        best, best_iou = None, 0.0
        for truth in unclaimed:
            if truth.label != pred.label or truth.image_id != pred.image_id:
                continue
            overlap = iou(pred.box, truth.box)
            if overlap > best_iou:
                best, best_iou = truth, overlap
        if best is not None and best_iou >= iou_threshold:
            unclaimed.remove(best)
            hits.append(1)
        else:
            hits.append(0)

    tp = 0
    curve: list[tuple[float, float]] = []
    for i, hit in enumerate(hits, 1):
        tp += hit
        curve.append((tp / total, tp / i))  # (recall, precision)

    # Precision is made monotonically decreasing before interpolation, so a
    # late lucky detection cannot inflate the score at lower recall.
    for i in range(len(curve) - 2, -1, -1):
        curve[i] = (curve[i][0], max(curve[i][1], curve[i + 1][1]))

    ap = 0.0
    for k in range(101):
        target = k / 100
        candidates = [p for r, p in curve if r >= target]
        ap += max(candidates) if candidates else 0.0
    return ap / 101


@dataclass
class Report:
    """Per-class and overall scores for one experimental condition."""
    name: str
    per_class: dict[str, Counts] = field(default_factory=dict)
    ap: dict[str, float] = field(default_factory=dict)

    @property
    def overall(self) -> Counts:
        total = Counts()
        for counts in self.per_class.values():
            total = total + counts
        return total

    @property
    def mean_ap(self) -> float:
        return sum(self.ap.values()) / len(self.ap) if self.ap else 0.0


def evaluate(
    name: str,
    predictions: list[Detection],
    truths: list[Truth],
    iou_threshold: float = 0.5,
    score_threshold: float = 0.25,
) -> Report:
    """Score one condition across every class present in the ground truth."""
    report = Report(name=name)
    for label in sorted({t.label for t in truths} | {p.label for p in predictions}):
        cls_pred = [p for p in predictions if p.label == label]
        cls_true = [t for t in truths if t.label == label]
        report.per_class[label], _ = match(
            cls_pred, cls_true, iou_threshold, score_threshold
        )
        report.ap[label] = average_precision(cls_pred, cls_true, iou_threshold)
    return report


def format_table(reports: list[Report]) -> str:
    """Side-by-side comparison of conditions — the point of the experiment."""
    header = f"{'condition':<28}{'precision':>10}{'recall':>9}{'F1':>8}{'mAP@.5':>9}{'TP':>5}{'FP':>5}{'FN':>5}"
    lines = [header, "-" * len(header)]
    for r in reports:
        c = r.overall
        lines.append(
            f"{r.name:<28}{c.precision:>10.3f}{c.recall:>9.3f}{c.f1:>8.3f}"
            f"{r.mean_ap:>9.3f}{c.tp:>5}{c.fp:>5}{c.fn:>5}"
        )
    return "\n".join(lines)


def format_per_class(report: Report) -> str:
    """Per-class precision / recall / F1 / AP with raw TP/FP/FN.

    The overall number says whether preprocessing helped; this says *where* —
    a gain concentrated in dark-prone classes (bottle, bowl) reads very
    differently from one spread evenly, and only the breakdown shows it.
    """
    head = f"  {'class':<12}{'P':>7}{'R':>7}{'F1':>7}{'AP':>7}{'TP':>5}{'FP':>5}{'FN':>5}"
    lines = [head, "  " + "-" * (len(head) - 2)]
    for label in sorted(report.per_class):
        c = report.per_class[label]
        lines.append(
            f"  {label:<12}{c.precision:>7.2f}{c.recall:>7.2f}{c.f1:>7.2f}"
            f"{report.ap.get(label, 0.0):>7.2f}{c.tp:>5}{c.fp:>5}{c.fn:>5}"
        )
    return "\n".join(lines)
