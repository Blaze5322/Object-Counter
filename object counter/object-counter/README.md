# 🎯 Real-Time Object Counter using YOLOv8

> Detect, count, and track objects from a webcam or video file — with live overlays, CSV logging, and a Streamlit analytics dashboard.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📸 Demo

<!-- Replace with your own GIF/screenshot after recording a demo -->
![Demo GIF](assets/demo.gif)

---

## ✨ Features

| Feature | Details |
|---|---|
| 🔍 Detection | YOLOv8 — 80 COCO classes out of the box |
| 📦 Counting | Per-frame count + session max for every class |
| 🎨 Overlays | Colour-coded bounding boxes, labels, confidence |
| 📊 Stats panel | Live FPS + count overlay on the video feed |
| 🗂 Class filter | Track only the classes you care about |
| 💾 CSV logging | Timestamped counts written every N seconds |
| 📸 Snapshots | Press `s` to save the current frame as PNG |
| 📈 Dashboard | Streamlit app with line charts, bar charts, raw data export |
| ⚙️ Config | All parameters via `.env` — no code changes needed |
| 🧪 Tests | 12 unit tests covering counter edge cases |

---

## 📁 Project Structure

```
object-counter/
├── app/
│   ├── __init__.py
│   ├── main.py          # Entry point & main loop
│   ├── detector.py      # YOLOv8 wrapper → Detection dataclass
│   ├── counter.py       # Stateful frame & max-count tracker
│   ├── utils.py         # Drawing, FPS, CSV logging, snapshots
│   └── config.py        # Centralised config (reads .env)
├── dashboard/
│   └── streamlit_app.py # Analytics dashboard
├── data/
│   └── logs.csv         # Auto-created on first run
├── snapshots/           # Auto-created when you press 's'
├── tests/
│   └── test_counter.py  # Unit tests (pytest)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

### 1 — Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/object-counter.git
cd object-counter

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> YOLOv8 weights (`yolov8n.pt`) are downloaded automatically on first run (~6 MB).

### 2 — Configure (optional)

```bash
cp .env.example .env
# Edit .env to change model, source, confidence, class filter, etc.
```

### 3 — Run the detector

```bash
# Webcam (default)
python app/main.py

# Specific camera index
INPUT_SOURCE=1 python app/main.py

# Video file
INPUT_SOURCE=path/to/video.mp4 python app/main.py
```

### 4 — Run the dashboard (separate terminal)

```bash
streamlit run dashboard/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ⌨️ Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit the detector |
| `s` | Save a snapshot PNG to `snapshots/` |

---

## ⚙️ Configuration Reference

All values set in `.env` (copy from `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `yolov8n.pt` | YOLO weights — n/s/m/l/x |
| `CONFIDENCE_THRESH` | `0.40` | Min detection confidence |
| `IOU_THRESH` | `0.45` | NMS IoU threshold |
| `INPUT_SOURCE` | `0` | Webcam index or video path |
| `FILTER_CLASSES` | *(empty)* | Comma-separated classes to track |
| `LOG_INTERVAL_SEC` | `1.0` | CSV write frequency |
| `LOG_FILE` | `data/logs.csv` | Log destination |

**Track only people and cars:**
```
FILTER_CLASSES=person,car
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

Expected output:
```
tests/test_counter.py::TestObjectCounter::test_empty_frame_returns_empty_counts PASSED
tests/test_counter.py::TestObjectCounter::test_single_detection PASSED
...
12 passed in 0.05s
```

---

## 🛠 Tech Stack

- **[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)** — state-of-the-art real-time object detection
- **[OpenCV](https://opencv.org/)** — video capture and drawing
- **[Streamlit](https://streamlit.io/)** — analytics dashboard
- **[pandas](https://pandas.pydata.org/)** — CSV data handling
- **[python-dotenv](https://github.com/theskumar/python-dotenv)** — environment config

---

## 🔮 Future Improvements

- [ ] **Object tracking** (ByteTrack / DeepSORT) — assign persistent IDs across frames
- [ ] **Line / zone crossing counter** — count objects entering/leaving a region
- [ ] **WebRTC browser stream** — deploy as a web app via `streamlit-webrtc`
- [ ] **Alert system** — send email/Slack notification when count exceeds a threshold
- [ ] **Custom model support** — plug in a fine-tuned YOLO model for domain-specific objects
- [ ] **Multi-camera support** — aggregate counts from N cameras
- [ ] **Docker deployment** — containerise for edge devices (Raspberry Pi, Jetson Nano)

---

## 📄 License

MIT © 2024 — free to use, modify, and distribute.

---

*Built with ❤️ using Python, YOLOv8, and OpenCV.*
