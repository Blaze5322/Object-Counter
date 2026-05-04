"""
counter.py - Stateful object-count tracker.

Keeps per-frame counts and rolling max counts across the lifetime of a session.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from app.detector import Detection


class ObjectCounter:
    """
    Accumulates per-frame detection counts and maintains running maximums.

    Usage
    -----
    counter = ObjectCounter()
    for frame_detections in stream:
        frame_counts = counter.update(frame_detections)
    summary = counter.max_counts   # highest simultaneous count for each class
    """

    def __init__(self) -> None:
        self._max_counts: Dict[str, int]   = defaultdict(int)
        self._frame_counts: Dict[str, int] = {}
        self._total_frames: int            = 0

    # ------------------------------------------------------------------
    def update(self, detections: List[Detection]) -> Dict[str, int]:
        """
        Process one frame's detections.

        Parameters
        ----------
        detections : list[Detection]
            All detections for the current frame.

        Returns
        -------
        dict[str, int]
            Per-class counts for this frame (excludes classes not present).
        """
        self._total_frames += 1
        counts: Dict[str, int] = defaultdict(int)

        for det in detections:
            counts[det.label] += 1

        # Persist and update maximums
        self._frame_counts = dict(counts)
        for label, count in counts.items():
            if count > self._max_counts[label]:
                self._max_counts[label] = count

        return self._frame_counts

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset all counters (but keeps max_counts for session history)."""
        self._frame_counts = {}

    def full_reset(self) -> None:
        """Reset everything including max counts."""
        self._max_counts   = defaultdict(int)
        self._frame_counts = {}
        self._total_frames = 0

    # ------------------------------------------------------------------
    @property
    def frame_counts(self) -> Dict[str, int]:
        """Counts for the most recently processed frame."""
        return dict(self._frame_counts)

    @property
    def max_counts(self) -> Dict[str, int]:
        """Highest simultaneous count seen for each class this session."""
        return dict(self._max_counts)

    @property
    def total_frames(self) -> int:
        return self._total_frames

    @property
    def total_objects_this_frame(self) -> int:
        return sum(self._frame_counts.values())
