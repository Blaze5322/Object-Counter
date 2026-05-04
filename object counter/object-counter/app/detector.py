"""
detector.py - YOLOv8 inference wrapper.

Provides a clean, reusable interface around Ultralytics YOLO so the rest of
the codebase never imports `ultralytics` directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """Immutable result for a single detected object."""
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def cx(self) -> int:
        return (self.x1 + self.x2) // 2

    @property
    def cy(self) -> int:
        return (self.y1 + self.y2) // 2


class ObjectDetector:
    """
    Thin wrapper around a YOLOv8 model.

    Parameters
    ----------
    model_path : str
        Path to a YOLOv8 weights file (.pt) or a model name that
        Ultralytics will auto-download (e.g. 'yolov8n.pt').
    confidence : float
        Minimum confidence score [0, 1] to keep a detection.
    iou : float
        IoU threshold for NMS.
    filter_classes : list[str]
        If non-empty, only detections whose label is in this list are kept.
    """

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.40,
        iou: float = 0.45,
        filter_classes: list[str] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO  # lazy import – keeps import graph clean
        except ImportError as exc:
            raise ImportError(
                "ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        logger.info("Loading YOLO model: %s", model_path)
        self._model      = YOLO(model_path)
        self._confidence = confidence
        self._iou        = iou
        self._filter     = set(filter_classes) if filter_classes else set()
        self.class_names: dict[int, str] = self._model.names
        logger.info(
            "Model ready. Tracking %s classes.",
            len(self._filter) if self._filter else "ALL",
        )

    # ------------------------------------------------------------------
    def predict(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single BGR frame and return detections.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from OpenCV.

        Returns
        -------
        list[Detection]
            Filtered, sorted (by confidence desc) detections.
        """
        # stream=True → YOLO yields results one result object at a time.
        # For a single image this is one iteration, but it correctly exposes
        # EVERY bounding box YOLO found (not just the highest-confidence one).
        results = self._model.predict(
            frame,
            conf=self._confidence,
            iou=self._iou,
            stream=True,        # ← critical: iterate all result objects
            verbose=False,
        )

        detections: list[Detection] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue

            # r.boxes.data → tensor of shape [N, 6]: x1,y1,x2,y2,conf,cls
            # Iterate every row = every detected object
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label  = self.class_names.get(cls_id, str(cls_id))

                # Apply optional class filter
                if self._filter and label not in self._filter:
                    continue

                conf            = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )

        # Sort highest-confidence first so overlapping boxes render in the
        # right z-order (most certain box drawn last = on top)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections