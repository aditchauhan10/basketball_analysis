"""
Ball detection, filtering, and position interpolation.

Why not ByteTrack for the ball?
--------------------------------
There is only one ball, so multi-object tracking is unnecessary.  Instead
we keep the single highest-confidence detection per frame and apply two
post-processing steps:

  1. ``filter_erratic_detections`` — removes detections that jumped too far
     from the previous valid position (likely a misdetection on the crowd
     or jersey logos).

  2. ``interpolate_positions`` — fills frames where the ball was not detected
     using pandas linear interpolation, then back-fills any remaining NaNs
     at the start.

This produces a smooth, continuous ball trajectory even in frames where the
ball is occluded (player body, going out of frame briefly).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import supervision as sv

from src.tracking.base_tracker import BaseTracker
from src.utils.logger import get_logger

logger = get_logger(__name__)

_BALL_CLASS_LABEL = "Ball"

# A ball that moves more than ``_MAX_FRAME_DISTANCE`` × (frame gap) pixels
# in a single step is almost certainly a misdetection.  25 px/frame is a
# generous allowance for fast passes and high-resolution video.
_MAX_PIXELS_PER_FRAME = 25


class BallTracker(BaseTracker):
    """
    Detects, filters, and interpolates ball positions across video frames.

    Inherits batched inference and caching from ``BaseTracker``.

    Parameters
    ----------
    model_path : str
        Path to YOLO ball-detection weights (.pt).
    batch_size : int
        Frames per YOLO inference call.
    confidence : float
        Minimum detection confidence (0–1).
    max_pixels_per_frame : int
        Maximum allowed ball displacement per frame for erratic detection
        filtering.
    """

    def __init__(
        self,
        model_path: str,
        batch_size: int = 20,
        confidence: float = 0.5,
        max_pixels_per_frame: int = _MAX_PIXELS_PER_FRAME,
    ) -> None:
        super().__init__(model_path, batch_size, confidence)
        self.max_pixels_per_frame = max_pixels_per_frame

    def _extract_tracks_from_detections(
        self, detections: List[Any]
    ) -> List[Dict[int, Dict]]:
        """
        Pick the highest-confidence "Ball" detection per frame.

        When multiple ball detections exist (noise on referees' shirts, etc.)
        we keep only the most confident one, since there is physically only
        one ball in play.

        Returns
        -------
        List[Dict[int, Dict]]
            Each dict is either ``{1: {"bbox": [x1,y1,x2,y2]}}`` (ball found)
            or ``{}`` (no ball detected).

        Time Complexity  : O(N × D)  — N frames, D detections per frame
        Space Complexity : O(N)
        """
        all_tracks: List[Dict[int, Dict]] = []

        for detection in detections:
            class_names_by_id: Dict[int, str] = detection.names
            class_id_by_name = {v: k for k, v in class_names_by_id.items()}
            ball_class_id = class_id_by_name.get(_BALL_CLASS_LABEL, -1)

            sv_detections = sv.Detections.from_ultralytics(detection)

            best_bbox: List[float] | None = None
            best_confidence: float = 0.0

            for det in sv_detections:
                bbox = det[0].tolist()
                class_id = int(det[3])
                conf = float(det[2])

                if class_id == ball_class_id and conf > best_confidence:
                    best_bbox = bbox
                    best_confidence = conf

            frame_dict: Dict[int, Dict] = {}
            if best_bbox is not None:
                frame_dict[1] = {"bbox": best_bbox}
            all_tracks.append(frame_dict)

        logger.info("BallTracker: built tracks for %d frames", len(all_tracks))
        return all_tracks

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    def filter_erratic_detections(
        self, ball_positions: List[Dict]
    ) -> List[Dict]:
        """
        Remove ball detections that jump an implausible distance.

        Algorithm
        ---------
        Maintain a pointer to the last *valid* frame.  For each new
        detection, check whether the top-left corner displacement exceeds
        ``max_pixels_per_frame × frame_gap``.  If so, the current detection
        is treated as a false positive and zeroed out.

        The ``frame_gap`` multiplier allows larger jumps over longer gaps
        (e.g. the ball moves more between frames 1 and 10 than between
        consecutive frames).

        Parameters
        ----------
        ball_positions : List[Dict]
            Raw per-frame ball tracks from ``get_tracks()``.

        Returns
        -------
        List[Dict]
            Filtered ball positions with erratic detections removed.

        Time Complexity  : O(N)
        Space Complexity : O(1)  (in-place modification)
        """
        last_valid_idx = -1

        for i, frame_data in enumerate(ball_positions):
            current_bbox = frame_data.get(1, {}).get("bbox", [])
            if not current_bbox:
                continue

            if last_valid_idx == -1:
                last_valid_idx = i
                continue

            last_bbox = ball_positions[last_valid_idx].get(1, {}).get("bbox", [])
            frame_gap = i - last_valid_idx
            max_allowed = self.max_pixels_per_frame * frame_gap

            displacement = np.linalg.norm(
                np.array(last_bbox[:2]) - np.array(current_bbox[:2])
            )

            if displacement > max_allowed:
                ball_positions[i] = {}
                logger.debug(
                    "Erratic ball detection removed at frame %d "
                    "(displacement=%.1f px, max=%.1f px)",
                    i, displacement, max_allowed,
                )
            else:
                last_valid_idx = i

        return ball_positions

    def interpolate_positions(
        self, ball_positions: List[Dict]
    ) -> List[Dict]:
        """
        Fill missing ball positions using linear interpolation.

        Algorithm
        ---------
        1. Extract bbox coordinates into a pandas DataFrame (NaN for missing).
        2. Apply ``DataFrame.interpolate()`` — linear interpolation between
           known values fills interior NaNs.
        3. Apply ``bfill()`` — back-fill NaNs at the start (no prior anchor).

        This gives a physically plausible ball trajectory even when the ball
        is momentarily hidden behind a player or out of frame.

        Parameters
        ----------
        ball_positions : List[Dict]
            Per-frame ball tracks (may contain empty dicts).

        Returns
        -------
        List[Dict]
            Ball positions with all gaps filled.

        Time Complexity  : O(N)
        Space Complexity : O(N)  — DataFrame copy
        """
        raw = [frame.get(1, {}).get("bbox", []) for frame in ball_positions]
        df = pd.DataFrame(raw, columns=["x1", "y1", "x2", "y2"])
        df = df.interpolate().bfill()

        interpolated = [
            {1: {"bbox": row.tolist()}}
            for row in df.to_numpy()
        ]
        return interpolated
