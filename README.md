# 🏀 Basketball Analysis System

> An end-to-end computer-vision pipeline that analyses basketball game footage to extract rich player and team performance metrics — automatically, frame by frame.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-orange?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-darkgreen?logo=yolo&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-purple)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Motivation](#-motivation)
- [Features](#-features)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Output](#-output)
- [Technical Deep-Dive](#-technical-deep-dive)
- [Configuration](#-configuration)
- [Running Tests](#-running-tests)
- [Future Improvements](#-future-improvements)

---

## 🔭 Overview

The Basketball Analysis System takes a raw basketball game video and automatically produces:

- An **annotated output video** with player bounding boxes (coloured by team), ball indicator, possession markers, speed/distance labels, a ball possession progress bar, pass/interception event counts, and a bird's-eye tactical view overlay.
- A **self-contained HTML match report** with embedded possession charts, player leaderboard, and team performance summaries.
- **Gaussian KDE heatmaps** (PNG) showing where each team spent time on the court.

All expensive inference steps (YOLO detection, team classification) are **cached** so subsequent runs on the same video are near-instant.

---

## 💡 Motivation

Basketball analysis has traditionally required either expensive proprietary software or manual tagging by analysts.  This project demonstrates how modern open-source computer-vision tools — YOLO object detection, ByteTrack multi-object tracking, and CLIP vision-language models — can be combined into a fully automated analysis pipeline that runs on consumer-grade GPU hardware.

The codebase is designed to be:
- **Production-style**: modular `src/` layout, type hints throughout, structured logging, error handling.
- **Extensible**: adding a new drawer, a new metric, or a new CLI flag requires changing exactly one file.
- **Interview-friendly**: every algorithm is documented with complexity analysis and design rationale.

---

## ✨ Features

### Core Analysis
| Feature | Description |
|---------|-------------|
| **Player Tracking** | YOLO object detection + ByteTrack multi-object tracking for persistent player IDs across frames |
| **Ball Tracking** | YOLO detection with erratic-detection filtering and linear interpolation for smooth trajectory |
| **Court Keypoints** | YOLO pose-style model detects 18 court landmarks used for homography projection |
| **Team Classification** | Zero-shot jersey classification via fashion-CLIP (no labelled basketball data needed) |
| **Ball Possession** | 11-frame temporal consensus rule with containment + proximity ranking |
| **Pass Detection** | Same-team possession transfer events |
| **Interception Detection** | Cross-team possession transfer events |
| **Tactical View** | Per-frame homography from broadcast camera to flat bird's-eye canvas |
| **Speed & Distance** | Sliding-window speed calculation (km/h) and cumulative ground distance (m) |

### New Features
| Feature | Description |
|---------|-------------|
| **Match Statistics** | Possession %, pass counts, interception counts, player leaderboards |
| **Player Comparison** | Side-by-side DataFrame of any player subset ranked by any metric |
| **Team Performance Summary** | Aggregate team-level distance, speed, and possession |
| **Possession Trend** | Rolling possession % over time — shows momentum shifts |
| **Gaussian KDE Heatmaps** | Team and player position density maps exported as PNG |
| **HTML Match Report** | Dark-themed self-contained report with embedded charts |
| **Rich CLI** | Verbose logging, team description overrides, stub bypass, output control |
| **Unit Test Suite** | 30+ tests covering all pure-logic modules (no GPU required) |

---

## 🏗️ Architecture

```
basketball_analysis/
├── main.py                         ← Pipeline orchestrator (6 stages)
├── configs/
│   └── settings.py                 ← Centralised AppConfig dataclass
├── src/
│   ├── utils/
│   │   ├── video_io.py             ← read_video / save_video
│   │   ├── geometry.py             ← bbox helpers, IoU, containment ratio
│   │   ├── cache.py                ← pickle-based inference cache
│   │   └── logger.py               ← Rich-formatted structured logging
│   ├── tracking/
│   │   ├── base_tracker.py         ← Abstract base class (Template Method)
│   │   ├── player_tracker.py       ← YOLO + ByteTrack
│   │   └── ball_tracker.py         ← YOLO + filtering + interpolation
│   ├── detection/
│   │   ├── court_keypoint_detector.py  ← YOLO pose model
│   │   └── team_classifier.py          ← fashion-CLIP zero-shot
│   ├── analytics/
│   │   ├── ball_acquisition.py     ← Possession detection (containment + proximity)
│   │   ├── event_detector.py       ← Passes + interceptions
│   │   ├── statistics.py           ← MatchStatistics dataclass + aggregation
│   │   └── player_comparison.py    ← Leaderboards + comparison tables
│   ├── processing/
│   │   ├── homography.py           ← DLT homography wrapper
│   │   ├── tactical_view.py        ← Keypoint validation + player projection
│   │   └── motion_analyzer.py      ← Distance + speed (sliding window)
│   ├── visualization/
│   │   ├── drawing_utils.py        ← Primitives (ellipse, triangle, panel, bar)
│   │   ├── player_drawer.py        ← Team-coloured player indicators
│   │   ├── ball_drawer.py          ← Ball triangle
│   │   ├── court_drawer.py         ← Keypoint dots + labels
│   │   ├── stats_overlay_drawer.py ← Unified HUD (possession, events, speed)
│   │   ├── tactical_drawer.py      ← Bird's-eye overlay
│   │   └── heatmap_generator.py    ← Gaussian KDE heatmaps
│   └── reports/
│       └── report_generator.py     ← HTML report (embedded charts)
├── data/
│   ├── input/                      ← Place input video here
│   ├── output/                     ← Annotated video written here
│   └── stubs/                      ← Cached inference results (auto-generated)
├── models/                         ← YOLO .pt weight files (not committed)
├── images/                         ← basketball_court.png for tactical overlay
├── reports/                        ← Generated HTML report + heatmap PNGs
├── notebooks/                      ← Training notebooks for each model
├── tests/
│   └── test_core.py                ← 30+ unit tests (no GPU needed)
├── requirements.txt
└── Dockerfile
```

### Pipeline Flow

```
Input Video
  │
  ▼ Stage 0: read_video()
  │
  ├─ Stage 1: Tracking
  │     ├── PlayerTracker  (YOLO + ByteTrack)  → player_tracks
  │     └── BallTracker    (YOLO + filter + interpolate) → ball_tracks
  │
  ├─ Stage 2: Detection
  │     ├── CourtKeypointDetector → court_keypoints
  │     └── TeamClassifier (fashion-CLIP) → team_assignments
  │
  ├─ Stage 3: Analytics
  │     ├── BallPossessionDetector  → possession[]
  │     ├── EventDetector           → passes[], interceptions[]
  │     ├── TacticalViewTransformer → tactical_positions[]
  │     ├── MotionAnalyzer          → distances[], speeds[]
  │     └── build_match_statistics  → MatchStatistics
  │
  ├─ Stage 4: Visualization
  │     ├── PlayerDrawer
  │     ├── BallDrawer
  │     ├── CourtDrawer
  │     ├── StatsOverlayDrawer
  │     └── TacticalDrawer
  │
  ├─ Stage 5: save_video()  → data/output/output_video.avi
  │
  └─ Stage 6: Reports
        ├── HeatmapGenerator  → reports/heatmaps/
        └── ReportGenerator   → reports/match_report.html
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.11+
- A CUDA-capable GPU is strongly recommended for reasonable inference speed.
  (CPU-only inference works but will be slow on long videos.)

### 1. Clone the repository
```bash
git clone https://github.com/your-username/basketball_analysis.git
cd basketball_analysis
```

### 2. Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add model weights

Download the three pre-trained YOLO model weights and place them in `models/`:

| File | Description |
|------|-------------|
| `models/player_detector.pt` | YOLOv11 fine-tuned on basketball player detection |
| `models/ball_detector_model.pt` | YOLOv5 fine-tuned on basketball ball detection |
| `models/court_keypoint_detector.pt` | YOLOv8 fine-tuned on 18 court keypoints |

> Training notebooks for each model are available in `notebooks/`.

### 5. Add input video
Place your basketball game video in `data/input/`:
```bash
cp /path/to/your/game.avi data/input/
```

### Docker (optional)
```bash
docker build -t basketball-analysis .
docker run --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  basketball-analysis data/input/game.avi
```

---

## 🚀 Usage

### Basic run
```bash
python main.py data/input/game_clip.avi
```

### All options
```
usage: main.py [-h] [--output OUTPUT] [--stubs STUBS] [--no-stubs]
               [--team1 TEAM1] [--team2 TEAM2] [--fps FPS] [--conf CONF]
               [--no-report] [--no-heatmaps] [--reports-dir REPORTS_DIR]
               [--verbose]
               input_video

positional arguments:
  input_video            Path to the input basketball game video file.

optional arguments:
  --output OUTPUT        Output video path (default: data/output/output_video.avi)
  --stubs STUBS          Stub cache directory (default: stubs)
  --no-stubs             Ignore existing stubs and re-run all inference
  --team1 TEAM1          CLIP jersey description for Team 1 (default: "white shirt")
  --team2 TEAM2          CLIP jersey description for Team 2 (default: "dark blue shirt")
  --fps FPS              Output video FPS (default: 24)
  --conf CONF            YOLO detection confidence threshold (default: 0.5)
  --no-report            Skip HTML match report
  --no-heatmaps          Skip heatmap generation
  --reports-dir DIR      Reports output directory (default: reports)
  --verbose              Enable DEBUG logging
```

### Examples

```bash
# Override team jersey descriptions for a red vs white game
python main.py data/input/game.avi \
    --team1 "red jersey" --team2 "white jersey"

# Force full re-run (clear cache) with verbose output
python main.py data/input/game.avi --no-stubs --verbose

# Custom output path, skip report
python main.py data/input/game.avi \
    --output data/output/annotated_game.avi \
    --no-report
```

---

## 📊 Output

After a successful run you will find:

| Path | Description |
|------|-------------|
| `data/output/output_video.avi` | Annotated game video |
| `reports/match_report.html` | Interactive HTML match summary |
| `reports/heatmaps/team_1_heatmap.png` | Team 1 position density heatmap |
| `reports/heatmaps/team_2_heatmap.png` | Team 2 position density heatmap |
| `stubs/*.pkl` | Cached inference results for fast re-runs |
| `logs/analysis.log` | Full run log |

### Output Video Annotations
- **Coloured ellipses** at each player's feet (team colour)
- **Player ID** number above each player
- **Green triangle** above the ball
- **Possession triangle** above the ball-holder
- **Bottom-left panel** — cumulative pass and interception counts
- **Bottom-right panel** — possession % progress bar (live)
- **Per-player labels** — speed (km/h) and total distance (m)
- **Top-right** — frame counter
- **Top-left corner** — 300×161 px tactical view with player dots

---

## 🔬 Technical Deep-Dive

### Ball Possession Algorithm
Determining who has the ball requires:

1. **Containment check** (priority): if ≥ 80% of the ball's bounding box area lies inside a player's bounding box, that player is immediately assigned possession. This handles close dribbles where the ball is literally in the player's hands.

2. **Proximity check** (fallback): we sample ~14 key points distributed around the player's bounding box (corners, edge midpoints, expanded outward regions near hands/arms) and take the minimum distance from any point to the ball's centre. The nearest player within 50 px wins.

3. **Temporal smoothing**: a player must satisfy the above criterion for **11 consecutive frames** (~0.46 s at 24 fps) before possession is officially assigned. This eliminates flicker caused by mid-air ball frames.

**Complexity**: O(N × P) where N = frames, P = players per frame.

### Homography Transform
Each frame's 18 detected court keypoints are matched to their known positions on the 300 × 161 tactical canvas.  OpenCV's `findHomography` uses the Direct Linear Transform (DLT) algorithm to find the 3 × 3 projective matrix H.

Player foot positions (bottom-centre of bounding box) are then mapped through H:
```
p' = H × [x, y, 1]ᵀ;   (x', y') = (p'[0]/p'[2], p'[1]/p'[2])
```

Keypoints are validated before use: if a detected point's proportional distance from the court anchor differs from the expected ratio by more than 80%, it is discarded. Frames with fewer than 4 valid keypoints skip the homography.

### Speed Calculation
Raw frame-to-frame speed is noisy (1 px positional jitter at 24 fps ≈ 0.26 km/h of artificial speed).  We use a sliding window of 15 frames (stride = 3):

```
speed_ms = Δdistance / (15 / 24)
speed_kmh = speed_ms × 3.6
```

A correction factor of 0.4 is applied to pixel-to-metre conversion to account for systematic foreshortening in the homography projection near frame edges.

### Team Classification (fashion-CLIP)
Each player crop is encoded by `patrickjohncyh/fashion-clip` and compared against two text prompts.  The softmax over the similarity scores determines which team the player belongs to.

The in-memory assignment cache is reset every 50 frames to handle substitutions.  Results are pickle-cached for the entire video to avoid re-running the model on subsequent runs.

---

## ⚙️ Configuration

All parameters are in `configs/settings.py` as a typed `AppConfig` dataclass.

```python
from configs import AppConfig

cfg = AppConfig(
    fps=30,
    detection_confidence=0.6,
    team1_description="red jersey",
    team2_description="white jersey",
    min_possession_frames=8,
    generate_heatmaps=True,
)
```

Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `fps` | 24 | Output video frame rate |
| `detection_confidence` | 0.5 | YOLO detection threshold |
| `possession_threshold_px` | 50 | Max distance (px) for proximity possession |
| `min_possession_frames` | 11 | Frames required to confirm possession |
| `containment_threshold` | 0.8 | Min ball-in-player area fraction |
| `speed_window_frames` | 15 | Sliding window for speed smoothing |
| `pixel_meter_correction` | 0.4 | Homography scale correction |

---

## 🧪 Running Tests

```bash
# Install test dependency
pip install pytest

# Run all tests (no GPU needed)
python -m pytest tests/ -v

# Run a specific test class
python -m pytest tests/test_core.py::TestGeometry -v
```

The test suite covers:
- Geometry utilities (bbox, IoU, containment)
- Event detection (passes, interceptions)
- Statistics aggregation (possession %, trends)
- Player comparison (leaderboards, team summaries)
- Config validation
- Ball possession logic (unit-tested without model)

---

## 🔮 Future Improvements

- [ ] **Shot detection**: classify possessions ending in a shot attempt
- [ ] **Zone analysis**: identify offensive/defensive zone positioning
- [ ] **REST API**: serve analysis results via a FastAPI endpoint
- [ ] **Web dashboard**: real-time frame-by-frame stats browser (React + WebSockets)
- [ ] **Multi-camera support**: stitch views from multiple broadcast angles
- [ ] **Player re-identification**: robust cross-camera identity matching
- [ ] **GPU-accelerated video I/O**: use NVDEC for faster frame decoding
- [ ] **Streaming mode**: process video in chunks without loading all frames to RAM
- [ ] **Export to CSV/JSON**: machine-readable output for downstream analysis

---

## 📁 Project Layout Summary

```
basketball_analysis/
├── main.py              ← Entry point
├── configs/             ← All config parameters
├── src/                 ← Full source package
│   ├── analytics/       ← Possession, events, statistics, comparison
│   ├── detection/       ← Court keypoints, team classification
│   ├── processing/      ← Homography, tactical view, motion analysis
│   ├── tracking/        ← Player + ball tracker
│   ├── utils/           ← Video I/O, geometry, cache, logging
│   ├── visualization/   ← All drawers + heatmaps
│   └── reports/         ← HTML report generator
├── tests/               ← Unit test suite
├── data/                ← Input videos, output videos, stub caches
├── models/              ← YOLO weight files (not committed)
├── images/              ← Court diagram
├── notebooks/           ← Model training notebooks
└── reports/             ← Generated HTML report + heatmaps
```
