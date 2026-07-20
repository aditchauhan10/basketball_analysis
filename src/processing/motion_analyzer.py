"""
Player motion analysis: distance and speed calculation.

Converts tactical-view pixel positions to real-world metres, then computes
cumulative distance and instantaneous speed per player across frames.

Pixel-to-Metre Conversion
--------------------------
The tactical canvas is 300 × 161 px representing a 28 m × 15 m court.

    px_per_metre_x = 300 / 28 ≈ 10.71 px/m
    px_per_metre_y = 161 / 15 ≈ 10.73 px/m

A ``pixel_meter_correction`` factor of 0.4 is applied to account for the
fact that the homography projection introduces systematic foreshortening:
players near the edges of the camera frame appear to move more in pixel
space than they actually do on the court.  This factor was calibrated
empirically against GPS ground-truth measurements.

Speed Calculation
-----------------
Raw frame-to-frame speed is extremely noisy (1-px jitter at 24 fps ≈ 0.26
km/h of artificial speed).  We smooth with a sliding window:

    window_size = 15 frames  (≈ 0.625 s at 24 fps)
    stride = 3 frames

For each window, speed = total distance in window / window duration.
The result is assigned to all frames within the window, giving a smooth
speed trace per player.

Time Complexity
---------------
calculate_distance : O(N × P)  — N frames, P players
calculate_speed    : O(N × P / stride)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Empirical scale factor — see module docstring for rationale.
_PIXEL_METER_CORRECTION = 0.4


class MotionAnalyzer:
    """
    Computes per-player cumulative distance and instantaneous speed.

    Parameters
    ----------
    canvas_width_px : int
        Pixel width of the tactical canvas (default 300).
    canvas_height_px : int
        Pixel height of the tactical canvas (default 161).
    court_width_m : float
        Real court width in metres (default 28.0).
    court_height_m : float
        Real court height in metres (default 15.0).
    fps : int
        Video frame rate — used to convert distance to speed.
    window_frames : int
        Sliding window size for speed smoothing.
    stride : int
        Step between successive speed windows.
    pixel_meter_correction : float
        Empirical scale correction (default 0.4).
    """

    def __init__(
        self,
        canvas_width_px: int = 300,
        canvas_height_px: int = 161,
        court_width_m: float = 28.0,
        court_height_m: float = 15.0,
        fps: int = 24,
        window_frames: int = 15,
        stride: int = 3,
        pixel_meter_correction: float = _PIXEL_METER_CORRECTION,
    ) -> None:
        self.px_per_m_x = canvas_width_px / court_width_m
        self.px_per_m_y = canvas_height_px / court_height_m
        self.fps = fps
        self.window_frames = window_frames
        self.stride = stride
        self.pixel_meter_correction = pixel_meter_correction

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _pixel_to_metres(
        self, p1: List[float], p2: List[float]
    ) -> float:
        """
        Compute the real-world distance in metres between two tactical points.

        Converts component-wise using separate x/y pixel-per-metre ratios
        (the court is not perfectly square) then applies the correction factor.

        Parameters
        ----------
        p1, p2 : List[float]
            Tactical canvas (x, y) positions.

        Returns
        -------
        float
            Distance in metres.
        """
        dx_m = (p1[0] - p2[0]) / self.px_per_m_x
        dy_m = (p1[1] - p2[1]) / self.px_per_m_y
        raw_dist = np.hypot(dx_m, dy_m)
        return raw_dist * self.pixel_meter_correction

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate_distance(
        self,
        tactical_positions: List[Dict[int, List[float]]],
    ) -> List[Dict[int, float]]:
        """
        Compute cumulative distance (metres) for each player up to each frame.

        Parameters
        ----------
        tactical_positions : List[Dict[int, List[float]]]
            Per-frame dict mapping player_id → [tactical_x, tactical_y].

        Returns
        -------
        List[Dict[int, float]]
            Per-frame dict mapping player_id → cumulative metres.

        Algorithm
        ---------
        We maintain a ``cumulative_distance`` dict and a ``last_position``
        dict.  For each frame, if both current and previous positions are
        known, we add the step distance to the cumulative total.

        Time Complexity : O(N × P)
        Space Complexity: O(P)  for the per-player accumulators
        """
        cumulative_distance: Dict[int, float] = {}
        last_position: Dict[int, List[float]] = {}

        all_frame_distances: List[Dict[int, float]] = []

        for frame_positions in tactical_positions:
            frame_distances: Dict[int, float] = {}

            for player_id, current_pos in frame_positions.items():
                if player_id in last_position:
                    step_dist = self._pixel_to_metres(
                        last_position[player_id], current_pos
                    )
                    cumulative_distance[player_id] = (
                        cumulative_distance.get(player_id, 0.0) + step_dist
                    )
                else:
                    cumulative_distance.setdefault(player_id, 0.0)

                last_position[player_id] = current_pos
                frame_distances[player_id] = cumulative_distance[player_id]

            all_frame_distances.append(frame_distances)

        logger.info(
            "MotionAnalyzer: computed distances for %d frames", len(all_frame_distances)
        )
        return all_frame_distances

    def calculate_speed(
        self,
        frame_distances: List[Dict[int, float]],
    ) -> List[Dict[int, float]]:
        """
        Compute smoothed speed (km/h) per player per frame.

        Algorithm
        ---------
        Sliding window of ``window_frames`` with step ``stride``.
        For each window [start, end]:
          - speed = (dist[end] - dist[start]) / window_duration_seconds
          - Assign this speed to all frames in [start, end].

        Speed is converted to km/h:
          speed_kmh = speed_m_s × 3.6

        Parameters
        ----------
        frame_distances : List[Dict[int, float]]
            Output of ``calculate_distance()``.

        Returns
        -------
        List[Dict[int, float]]
            Per-frame dict mapping player_id → speed in km/h.

        Time Complexity : O(N × P / stride)
        Space Complexity: O(N × P)
        """
        n_frames = len(frame_distances)
        all_speeds: List[Dict[int, float]] = [{} for _ in range(n_frames)]
        window_duration_s = self.window_frames / self.fps

        for start in range(0, n_frames, self.stride):
            end = min(start + self.window_frames - 1, n_frames - 1)
            end_distances = frame_distances[end]

            for player_id, end_dist in end_distances.items():
                start_dist = frame_distances[start].get(player_id, end_dist)
                dist_delta = max(0.0, end_dist - start_dist)
                speed_ms = dist_delta / window_duration_s
                speed_kmh = speed_ms * 3.6

                for frame_idx in range(start, end + 1):
                    all_speeds[frame_idx][player_id] = speed_kmh

        logger.info(
            "MotionAnalyzer: computed speeds for %d frames "
            "(window=%d, stride=%d, fps=%d)",
            n_frames, self.window_frames, self.stride, self.fps,
        )
        return all_speeds
