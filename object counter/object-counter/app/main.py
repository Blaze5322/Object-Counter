"""
main.py - Real-Time Object Counter entry point.

Architecture: 3-thread pipeline
─────────────────────────────────────────────────────────────
  Thread 1 (capture_thread)   → reads frames from camera/file
                                 puts raw frames into frame_q
  Thread 2 (inference_thread) → pulls frames from frame_q
                                 runs YOLO, puts (frame, detections) into result_q
  Thread 3 (main / display)   → pulls results from result_q
                                 draws, shows, logs — never blocked by inference
─────────────────────────────────────────────────────────────

This means:
  • The display never waits for inference to finish (no lag/stutter)
  • YOLO sees EVERY object in each frame (returns all boxes, not just one)
  • FPS is limited only by the slowest stage, not the sum of all stages

Usage
-----
    python app/main.py                          # default webcam
    INPUT_SOURCE=video.mp4 python app/main.py   # video file
    INPUT_SOURCE=1 python app/main.py           # second camera
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    CONFIDENCE_THRESH,
    FILTER_CLASSES,
    INPUT_SOURCE,
    IOU_THRESH,
    LOG_FILE,
    LOG_INTERVAL_SEC,
    MODEL_PATH,
    QUIT_KEY,
    SNAPSHOT_DIR,
    SNAPSHOT_KEY,
    WINDOW_TITLE,
)
from app.counter import ObjectCounter
from app.detector import Detection, ObjectDetector
from app.utils import (
    CSVLogger,
    FPSCounter,
    draw_detections,
    draw_stats_overlay,
    save_snapshot,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Sentinel object — signals threads to shut down
_STOP = object()

# ── Queue sizes ────────────────────────────────────────────────────────────
# Small queues = low latency (old frames are dropped, not queued up)
FRAME_Q_SIZE  = 2   # capture  → inference
RESULT_Q_SIZE = 2   # inference → display


# ── Thread 1: Capture ──────────────────────────────────────────────────────
def capture_thread(
    source: int | str,
    frame_q: queue.Queue,
    stop_event: threading.Event,
) -> None:
    """
    Continuously reads frames and puts them on frame_q.
    Drops the oldest frame if the queue is full (keeps inference fed with
    the LATEST frame, not a stale backlog).
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open source: %s", source)
        stop_event.set()
        return

    logger.info("[capture] Opened source: %s", source)

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            logger.warning("[capture] Stream ended or read failed.")
            stop_event.set()
            break

        # Non-blocking put: if queue is full, drop the oldest frame
        if frame_q.full():
            try:
                frame_q.get_nowait()   # discard stale frame
            except queue.Empty:
                pass

        frame_q.put(frame)

    cap.release()
    frame_q.put(_STOP)   # wake up inference thread
    logger.info("[capture] Thread exited.")


# ── Thread 2: Inference ────────────────────────────────────────────────────
def inference_thread(
    detector: ObjectDetector,
    frame_q: queue.Queue,
    result_q: queue.Queue,
    stop_event: threading.Event,
) -> None:
    """
    Pulls frames from frame_q, runs YOLO on each one (detecting ALL objects),
    puts (frame, detections) onto result_q.
    """
    logger.info("[inference] Thread started.")

    while not stop_event.is_set():
        try:
            item = frame_q.get(timeout=1.0)
        except queue.Empty:
            continue

        if item is _STOP:
            break

        frame: np.ndarray = item

        # YOLO returns ALL detected objects in one forward pass.
        # predict() already iterates over every box and returns a flat list.
        detections: List[Detection] = detector.predict(frame)

        # Non-blocking put to result_q — drop stale results if display is slow
        if result_q.full():
            try:
                result_q.get_nowait()
            except queue.Empty:
                pass

        result_q.put((frame, detections))

    result_q.put(_STOP)   # wake up display loop
    logger.info("[inference] Thread exited.")


# ── Main thread: Display ───────────────────────────────────────────────────
def run() -> None:
    logger.info("Starting Real-Time Object Counter  (threaded pipeline)")
    logger.info("  Model      : %s", MODEL_PATH)
    logger.info("  Confidence : %.2f", CONFIDENCE_THRESH)
    logger.info("  Source     : %s", INPUT_SOURCE)
    logger.info("  Filter     : %s", FILTER_CLASSES or "ALL classes")
    logger.info("  Press 'q' to quit | 's' to save snapshot")

    detector   = ObjectDetector(
        model_path=MODEL_PATH,
        confidence=CONFIDENCE_THRESH,
        iou=IOU_THRESH,
        filter_classes=FILTER_CLASSES,
    )
    counter    = ObjectCounter()
    fps_ctr    = FPSCounter(window=30)
    csv_logger = CSVLogger(log_file=LOG_FILE, interval_sec=LOG_INTERVAL_SEC)

    stop_event = threading.Event()
    frame_q    = queue.Queue(maxsize=FRAME_Q_SIZE)
    result_q   = queue.Queue(maxsize=RESULT_Q_SIZE)

    # Start background threads
    t_capture = threading.Thread(
        target=capture_thread,
        args=(INPUT_SOURCE, frame_q, stop_event),
        daemon=True,
        name="capture",
    )
    t_infer = threading.Thread(
        target=inference_thread,
        args=(detector, frame_q, result_q, stop_event),
        daemon=True,
        name="inference",
    )
    t_capture.start()
    t_infer.start()

    try:
        while True:
            # Grab the latest result — block for up to 2 s before giving up
            try:
                item = result_q.get(timeout=2.0)
            except queue.Empty:
                if stop_event.is_set():
                    break
                continue

            if item is _STOP:
                break

            frame: np.ndarray
            detections: List[Detection]
            frame, detections = item

            # Count ALL detections returned by YOLO
            frame_counts = counter.update(detections)
            fps          = fps_ctr.tick()

            # Draw every bounding box (one per detected object)
            frame = draw_detections(frame, detections)
            frame = draw_stats_overlay(
                frame,
                counts=frame_counts,
                fps=fps,
                max_counts=counter.max_counts,
            )

            csv_logger.log(frame_counts, counter.max_counts)

            cv2.imshow(WINDOW_TITLE, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == QUIT_KEY:
                logger.info("Quit key pressed.")
                stop_event.set()
                break
            elif key == SNAPSHOT_KEY:
                saved = save_snapshot(frame, SNAPSHOT_DIR)
                logger.info("Snapshot → %s", saved)

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        stop_event.set()
        t_capture.join(timeout=3)
        t_infer.join(timeout=3)
        cv2.destroyAllWindows()
        logger.info(
            "Done. %d frames processed. Session max counts: %s",
            counter.total_frames,
            counter.max_counts,
        )


if __name__ == "__main__":
    run()