"""Detector wrapper.

Uses a COCO-pretrained YOLO model. Nothing is fine-tuned: the question this
project asks is whether preprocessing changes what an off-the-shelf detector
can see in a fridge, and training the model would change two things at once.

COCO already contains most of what sits in a fridge — bottle, cup, bowl,
banana, apple, orange, broccoli, carrot, sandwich, cake — so its classes are
kept as-is rather than remapped. Inventing a mapping from COCO's 80 classes to
a private label set is where a lot of quiet error creeps into projects like
this, and the labelling guide is written against COCO names for the same reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import metrics as m

# Fridge-relevant subset of COCO. Everything else the model predicts (people,
# furniture, and so on) is dropped before scoring — a sofa detected inside a
# refrigerator is noise, and counting it as a false positive would punish the
# preprocessing for something it has no bearing on.
FRIDGE_CLASSES = {
    "bottle", "cup", "bowl", "wine glass",
    "banana", "apple", "orange", "broccoli", "carrot",
    "sandwich", "hot dog", "pizza", "donut", "cake",
}


@dataclass
class Detector:
    """Lazily loaded so the module imports without the weights present."""
    weights: str = "yolov8n.pt"
    confidence: float = 0.10   # kept low; the metrics sweep the threshold
    classes: set[str] | None = None
    _model: object = None

    def __post_init__(self) -> None:
        if self.classes is None:
            self.classes = set(FRIDGE_CLASSES)

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed.  pip install ultralytics"
            ) from exc
        self._model = YOLO(self.weights)

    def __call__(self, image: np.ndarray) -> list[m.Detection]:
        """Run one image. Returns detections in pixel corner coordinates."""
        self.load()
        results = self._model.predict(image, conf=self.confidence, verbose=False)
        names = self._model.names

        detections: list[m.Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                label = names[int(box.cls[0])]
                if self.classes and label not in self.classes:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
                detections.append(m.Detection((x1, y1, x2, y2), label, float(box.conf[0])))
        return detections


def draw(image: np.ndarray, detections: list[m.Detection],
         truths: list[m.Truth] | None = None) -> np.ndarray:
    """Overlay boxes for eyeballing results. Truth in green, predictions in red.

    Numbers say whether something improved; pictures say why. Both are needed —
    a jump in recall that turns out to be the model finding the same bottle
    twice looks identical to a real gain until someone looks.
    """
    import cv2

    canvas = image.copy()
    for truth in truths or []:
        x1, y1, x2, y2 = (int(v) for v in truth.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(canvas, truth.label, (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1, cv2.LINE_AA)

    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 220), 2)
        cv2.putText(canvas, f"{det.label} {det.score:.2f}", (x1, min(canvas.shape[0] - 4, y2 + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 1, cv2.LINE_AA)
    return canvas
