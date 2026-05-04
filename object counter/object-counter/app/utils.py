"""
utils.py - Drawing, FPS calculation, CSV logging, and snapshot utilities.
"""

from __future__ import annotations

import csv
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from app.detector import Detection

logger = logging.getLogger(__name__)

# ── Colour palette (cycles through classes automatically) ──────────────────
_PALETTE = [
    (0, 255, 128),   # vivid green
    (0, 200, 255),   # sky blue
    (255, 80,   0),  # orange
    (255,  0, 160),  # hot pink
    (160, 60, 255),  # purple
    (0,  255, 200),  # teal
    (255, 220,  0),  # yellow
    (80,  255,  0),  # lime
]
_class_color_map: dict[str, tuple[int, int, int]] = {}


def _color_for(label: str) -> tuple[int, int, int]:
    if label not in _class_color_map:
        idx = len(_class_color_map) % len(_PALETTE)
        _class_color_map[label] = _PALETTE[idx]
    return _class_color_map[label]


# ── FPS tracker ────────────────────────────────────────────────────────────
class FPSCounter:
    """Rolling-average FPS tracker."""

    def __init__(self, window: int = 30) -> None:
        self._times: list[float] = []
        self._window = window

    def tick(self) -> float:
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


# ── Drawing helpers ────────────────────────────────────────────────────────
def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels for every detection."""
    for det in detections:
        color = _color_for(det.label)
        # Box
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        # Label background
        label_text = f"{det.label} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        cv2.rectangle(
            frame,
            (det.x1, det.y1 - th - baseline - 4),
            (det.x1 + tw + 4, det.y1),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label_text,
            (det.x1 + 2, det.y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return frame


def draw_stats_overlay(
    frame: np.ndarray,
    counts: Dict[str, int],
    fps: float,
    max_counts: Dict[str, int],
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Draw a semi-transparent stats panel in the top-left corner showing:
    - FPS
    - Per-class frame count (and session max in parentheses)
    - Total objects this frame
    """
    h, w = frame.shape[:2]
    lines = [f"FPS: {fps:.1f}"]
    lines += [
        f"{lbl}: {cnt}  (max {max_counts.get(lbl, cnt)})"
        for lbl, cnt in sorted(counts.items())
    ]
    if counts:
        lines.append(f"─────────────")
        lines.append(f"Total: {sum(counts.values())}")

    padding   = 8
    line_h    = 22
    panel_w   = 220
    panel_h   = padding * 2 + line_h * len(lines)

    # Clamp to frame boundaries
    panel_w = min(panel_w, w)
    panel_h = min(panel_h, h)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    for i, line in enumerate(lines):
        y = padding + (i + 1) * line_h
        color = (0, 255, 128) if i == 0 else (230, 230, 230)
        cv2.putText(
            frame, line, (padding, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA,
        )
    return frame


# ── CSV Logger ─────────────────────────────────────────────────────────────
class CSVLogger:
    """
    Appends per-frame count snapshots to a CSV file at a configurable interval.

    CSV columns: timestamp, class_name, frame_count, session_max
    """

    def __init__(self, log_file: Path, interval_sec: float = 1.0) -> None:
        self._log_file    = log_file
        self._interval    = interval_sec
        self._last_logged = 0.0

        log_file.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if not self._log_file.exists() or self._log_file.stat().st_size == 0:
            with open(self._log_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "class_name", "frame_count", "session_max"])
            logger.info("Created log file: %s", self._log_file)

    def log(
        self,
        counts: Dict[str, int],
        max_counts: Dict[str, int],
    ) -> bool:
        """
        Write a row per class if the logging interval has elapsed.

        Returns True if data was written, False otherwise.
        """
        now = time.monotonic()
        if now - self._last_logged < self._interval:
            return False

        self._last_logged = now
        ts = datetime.now().isoformat(timespec="seconds")

        with open(self._log_file, "a", newline="") as f:
            writer = csv.writer(f)
            if counts:
                for label, cnt in counts.items():
                    writer.writerow([ts, label, cnt, max_counts.get(label, cnt)])
            else:
                writer.writerow([ts, "none", 0, 0])

        return True


# ── Snapshot helper ────────────────────────────────────────────────────────
def save_snapshot(frame: np.ndarray, snapshot_dir: Path) -> Path:
    """Save the current frame as a PNG snapshot and return the path."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = snapshot_dir / f"snapshot_{ts}.png"
    cv2.imwrite(str(out_path), frame)
    logger.info("Snapshot saved: %s", out_path)
    return out_path
