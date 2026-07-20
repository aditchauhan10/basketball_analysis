"""
Centralized configuration for the Basketball Analysis System.

All tuneable parameters live here as a single dataclass so that nothing
is hardcoded across the pipeline.  Construct AppConfig() to get defaults
or pass keyword arguments to override specific values at runtime.

Usage
-----
from configs import AppConfig, get_config

cfg = get_config()            # default config (singleton)
cfg = AppConfig(fps=30)       # custom config
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


# ---------------------------------------------------------------------------
# Colour palette (BGR order, as used by OpenCV)
# ---------------------------------------------------------------------------
_TEAM1_COLOUR_BGR: Tuple[int, int, int] = (60, 200, 255)   # vibrant amber/gold
_TEAM2_COLOUR_BGR: Tuple[int, int, int] = (230, 100, 50)   # deep blue


@dataclass
class AppConfig:
    """
    All configurable parameters for the basketball analysis pipeline.

    Parameters
    ----------
    player_detector_path : str
        Path to the YOLO player-detection model weights (.pt).
    ball_detector_path : str
        Path to the YOLO ball-detection model weights (.pt).
    court_keypoint_detector_path : str
        Path to the YOLO court-keypoint model weights (.pt).
    output_video_path : str
        Destination path for the annotated output video.
    stubs_path : str
        Directory used to cache expensive inference results (pickle files).
    fps : int
        Frames-per-second for the output video writer.
    batch_size : int
        Number of frames processed per YOLO inference call.
    detection_confidence : float
        Minimum confidence score for YOLO detections.
    possession_threshold_px : int
        Maximum pixel distance between ball centre and player for possession.
    min_possession_frames : int
        Consecutive frames a player must hold the ball to confirm possession.
    containment_threshold : float
        Minimum ball-area-inside-player-bbox fraction to trigger containment.
    team1_description : str
        CLIP text prompt describing Team 1 jersey (e.g. "white shirt").
    team2_description : str
        CLIP text prompt describing Team 2 jersey (e.g. "dark blue shirt").
    team1_color : Tuple[int, int, int]
        Team 1 overlay colour in BGR.
    team2_color : Tuple[int, int, int]
        Team 2 overlay colour in BGR.
    tactical_court_width : int
        Width in pixels of the tactical-view canvas.
    tactical_court_height : int
        Height in pixels of the tactical-view canvas.
    court_width_meters : float
        Real-world court width in metres (standard NBA: 28 m).
    court_height_meters : float
        Real-world court height in metres (standard NBA: 15 m).
    speed_window_frames : int
        Sliding-window size (in frames) used for speed averaging.
    speed_stride : int
        Step size between speed-calculation windows.
    pixel_meter_correction : float
        Empirical correction factor for pixel-to-metre conversion.
    keypoint_error_tolerance : float
        Maximum relative error allowed when validating court keypoints.
    court_image_path : str
        Path to the basketball court diagram used in tactical overlay.
    generate_report : bool
        Whether to produce an HTML match-summary report.
    generate_heatmaps : bool
        Whether to export player heatmap PNG files.
    reports_dir : str
        Directory where HTML report and heatmap PNGs are saved.
    verbose : bool
        Enable detailed logging output.
    """

    # --- Model paths ---------------------------------------------------------
    player_detector_path: str = "models/player_detector.pt"
    ball_detector_path: str = "models/ball_detector_model.pt"
    court_keypoint_detector_path: str = "models/court_keypoint_detector.pt"

    # --- I/O -----------------------------------------------------------------
    output_video_path: str = "data/output/output_video.avi"
    stubs_path: str = "stubs"
    court_image_path: str = "images/basketball_court.png"
    reports_dir: str = "reports"

    # --- Video ---------------------------------------------------------------
    fps: int = 24

    # --- YOLO inference ------------------------------------------------------
    batch_size: int = 20
    detection_confidence: float = 0.5

    # --- Ball possession ------------------------------------------------------
    possession_threshold_px: int = 50
    min_possession_frames: int = 11
    containment_threshold: float = 0.8

    # --- Team classification -------------------------------------------------
    team1_description: str = "white shirt"
    team2_description: str = "dark blue shirt"
    team1_color: Tuple[int, int, int] = field(default_factory=lambda: _TEAM1_COLOUR_BGR)
    team2_color: Tuple[int, int, int] = field(default_factory=lambda: _TEAM2_COLOUR_BGR)

    # --- Tactical view -------------------------------------------------------
    tactical_court_width: int = 300
    tactical_court_height: int = 161
    court_width_meters: float = 28.0
    court_height_meters: float = 15.0

    # --- Motion analysis -----------------------------------------------------
    # Sliding window of `speed_window_frames` with a stride of `speed_stride`.
    # At 30 fps, a window of 15 frames ≈ 0.5 s — smooth yet responsive.
    speed_window_frames: int = 15
    speed_stride: int = 3
    # Empirical scale correction derived by comparing GPS ground truth to
    # homography-projected distances on the 300×161 tactical canvas.
    pixel_meter_correction: float = 0.4

    # --- Keypoint validation -------------------------------------------------
    keypoint_error_tolerance: float = 0.8

    # --- Output toggles ------------------------------------------------------
    generate_report: bool = True
    generate_heatmaps: bool = True
    verbose: bool = False


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------
_global_config: AppConfig | None = None


def get_config() -> AppConfig:
    """Return the global AppConfig singleton (default values)."""
    global _global_config
    if _global_config is None:
        _global_config = AppConfig()
    return _global_config


def set_config(cfg: AppConfig) -> None:
    """Override the global config (used by main.py after CLI parsing)."""
    global _global_config
    _global_config = cfg
