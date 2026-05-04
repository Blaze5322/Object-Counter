"""
tests/test_counter.py - Unit tests for ObjectCounter.

Run with:
    pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.counter import ObjectCounter
from app.detector import Detection


# ── Fixtures ───────────────────────────────────────────────────────────────
def make_detection(label: str, conf: float = 0.9) -> Detection:
    return Detection(label=label, confidence=conf, x1=0, y1=0, x2=100, y2=100)


# ── Tests ──────────────────────────────────────────────────────────────────
class TestObjectCounter:

    def test_empty_frame_returns_empty_counts(self):
        counter = ObjectCounter()
        counts = counter.update([])
        assert counts == {}

    def test_single_detection(self):
        counter = ObjectCounter()
        counts = counter.update([make_detection("person")])
        assert counts == {"person": 1}

    def test_multiple_same_class(self):
        counter = ObjectCounter()
        dets = [make_detection("car")] * 3
        counts = counter.update(dets)
        assert counts["car"] == 3

    def test_multiple_classes(self):
        counter = ObjectCounter()
        dets = [make_detection("person"), make_detection("dog"), make_detection("person")]
        counts = counter.update(dets)
        assert counts["person"] == 2
        assert counts["dog"] == 1

    def test_max_counts_update(self):
        counter = ObjectCounter()
        counter.update([make_detection("person")] * 2)
        counter.update([make_detection("person")] * 5)
        counter.update([make_detection("person")] * 3)
        assert counter.max_counts["person"] == 5

    def test_max_counts_never_decrease(self):
        counter = ObjectCounter()
        counter.update([make_detection("cat")] * 4)
        counter.update([make_detection("cat")] * 1)   # fewer this frame
        assert counter.max_counts["cat"] == 4

    def test_frame_counts_reflect_latest_frame(self):
        counter = ObjectCounter()
        counter.update([make_detection("bird")] * 3)
        counter.update([make_detection("bird")] * 1)   # only 1 this frame
        assert counter.frame_counts["bird"] == 1

    def test_total_frames_increments(self):
        counter = ObjectCounter()
        for _ in range(7):
            counter.update([])
        assert counter.total_frames == 7

    def test_total_objects_this_frame(self):
        counter = ObjectCounter()
        counter.update(
            [make_detection("person")] * 2 + [make_detection("car")] * 3
        )
        assert counter.total_objects_this_frame == 5

    def test_full_reset_clears_everything(self):
        counter = ObjectCounter()
        counter.update([make_detection("person")] * 5)
        counter.full_reset()
        assert counter.frame_counts == {}
        assert counter.max_counts == {}
        assert counter.total_frames == 0

    def test_soft_reset_keeps_max(self):
        counter = ObjectCounter()
        counter.update([make_detection("person")] * 5)
        counter.reset()
        assert counter.frame_counts == {}
        assert counter.max_counts["person"] == 5   # still retained

    def test_max_counts_across_classes_independent(self):
        counter = ObjectCounter()
        counter.update([make_detection("cat")] * 3 + [make_detection("dog")] * 1)
        counter.update([make_detection("cat")] * 1 + [make_detection("dog")] * 4)
        assert counter.max_counts["cat"] == 3
        assert counter.max_counts["dog"] == 4
