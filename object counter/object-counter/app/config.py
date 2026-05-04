"""
config.py - Centralised configuration for the Real-Time Object Counter.
All values can be overridden via environment variables (see .env.example).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
LOG_FILE   = Path(os.getenv("LOG_FILE", str(DATA_DIR / "logs.csv")))

# ── Model ──────────────────────────────────────────────────────────────────
MODEL_PATH        = os.getenv("MODEL_PATH", "yolov8n.pt")   # auto-downloaded
CONFIDENCE_THRESH = float(os.getenv("CONFIDENCE_THRESH", "0.40"))
IOU_THRESH        = float(os.getenv("IOU_THRESH", "0.45"))

# ── Input source ───────────────────────────────────────────────────────────
# "0" → default webcam | any integer → that camera index | file path → video
_raw_source = os.getenv("INPUT_SOURCE", "0")
try:
    INPUT_SOURCE = int(_raw_source)
except ValueError:
    INPUT_SOURCE = _raw_source          # treat as file path

# ── Class filter ───────────────────────────────────────────────────────────
# Comma-separated class names to track. Empty string means track ALL classes.
_raw_classes = os.getenv("FILTER_CLASSES", "")
FILTER_CLASSES = (
    [c.strip() for c in _raw_classes.split(",") if c.strip()]
    if _raw_classes else []
)

# ── Display ────────────────────────────────────────────────────────────────
WINDOW_TITLE      = "Real-Time Object Counter"
BOX_COLOR         = (0, 255, 128)       # BGR  – vivid green
TEXT_COLOR        = (255, 255, 255)     # white
OVERLAY_BG_ALPHA  = 0.45               # transparency of stats overlay
FONT              = 0                  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE        = 0.55
FONT_THICKNESS    = 1

# ── Logging ────────────────────────────────────────────────────────────────
LOG_INTERVAL_SEC  = float(os.getenv("LOG_INTERVAL_SEC", "1.0"))   # write every N seconds

# ── Snapshot ───────────────────────────────────────────────────────────────
SNAPSHOT_DIR      = BASE_DIR / "snapshots"
SNAPSHOT_KEY      = ord("s")           # press 's' to save snapshot
QUIT_KEY          = ord("q")           # press 'q' to quit
