"""
Ball possession detection.

Determines which player (if any) has possession of the ball in each frame.

Algorithm Overview
------------------
For each frame we:
  1. Find the best candidate player using two criteria (in priority order):
       a. **Containment** — if the ball bounding box overlaps the player bbox
          by ≥ containment_threshold (default 80%), that player is the clear
          possessor regardless of distance.
       b. **Proximity** — of all players within ``possession_threshold_px``
          pixels, pick the one whose nearest key-point is closest to the
          ball centre.

  2. Apply a **temporal smoothing** filter: a player must hold the ball for
     ``min_possession_frames`` (default 11) consecutive frames before we
     officially assign possession.  This prevents noisy frame-by-frame
     flickering when the ball is mid-air.

Key-point sampling strategy
----------------------------
Instead of measuring distance from the ball to just the player's bounding
box centre, we sample ~14 points distributed across the player silhouette
(corners, edge midpoints, expanded regions near hands/feet).  Taking the
minimum distance from any of these points to the ball centre makes possession
detection robust to varied player poses.

Why 11 frames?
--------------
At 24 fps, 11 frames ≈ 0.46 seconds — just under a half-second.  This is
long enough to be unambiguous (a dribble contact is ≥ 0.1 s, a catch is
≥ 0.2 s) but short enough not to miss quick passes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.utils.geometry import BBox, Point, euclidean_distance, compute_ball_containment_ratio
from src.utils.logger import get_logger

logger = get_logger(__name__)

NO_POSSESSION = -1   # sentinel value: ball is loose / undetected


class BallPossessionDetector:
    """
    Detects ball possession per frame with temporal smoothing.

    Parameters
    ----------
    possession_threshold_px : int
        Maximum pixel distance from player key-point to ball centre for
        proximity-based possession.
    min_possession_frames : int
        Minimum consecutive frames required to confirm possession.
    containment_threshold : float
        Minimum ball-in-player bbox containment ratio for containment-based
        possession (faster and more reliable than proximity for close dribbles).
    """

    def __init__(
        self,
        possession_threshold_px: int = 50,
        min_possession_frames: int = 11,
        containment_threshold: float = 0.8,
    ) -> None:
        self.possession_threshold_px = possession_threshold_px
        self.min_possession_frames = min_possession_frames
        self.containment_threshold = containment_threshold

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sample_player_keypoints(
        self, player_bbox: BBox, ball_center: Point
    ) -> List[Point]:
        """
        Generate candidate contact points distributed over the player bbox.

        Samples corners, edge midpoints, and radial expansions around the
        player bounding box to approximate likely hand/body positions.

        Parameters
        ----------
        player_bbox : BBox
            Player bounding box [x1, y1, x2, y2].
        ball_center : Point
            Ball centre (x, y) in frame pixels.

        Returns
        -------
        List[Point]
            ~14 candidate points spanning the player's silhouette.
        """
        x1, y1, x2, y2 = player_bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1

        expand_x = w * 0.2
        expand_y = h * 0.2

        points: List[Point] = [
            (int(x1), int(y1)),
            (int(x2), int(y1)),
            (int(x1), int(y2)),
            (int(x2), int(y2)),
            (int(cx), int(y1)),
            (int(cx), int(y2)),
            (int(x1), int(cy)),
            (int(x2), int(cy)),
            (int(x1 - expand_x), int(cy)),
            (int(x2 + expand_x), int(cy)),
            (int(cx), int(y1 - expand_y)),
            (int(cx), int(y2 + expand_y)),
            (int(x1 - expand_x), int(y1 - expand_y)),
            (int(x2 + expand_x), int(y2 + expand_y)),
        ]
        return points

    def _min_distance_to_ball(
        self, player_bbox: BBox, ball_center: Point
    ) -> float:
        """
        Return the minimum distance from any player key-point to the ball.

        Parameters
        ----------
        player_bbox : BBox
            Player bounding box.
        ball_center : Point
            Ball centre coordinates.

        Returns
        -------
        float
            Minimum Euclidean distance in pixels.
        """
        key_points = self._sample_player_keypoints(player_bbox, ball_center)
        return min(euclidean_distance(kp, ball_center) for kp in key_points)

    def _find_best_candidate(
        self,
        ball_center: Point,
        ball_bbox: BBox,
        player_tracks_frame: Dict[int, Dict],
    ) -> int:
        """
        Identify the player most likely to have possession in one frame.

        Priority:
          1. Any player whose bbox *contains* ≥ containment_threshold of the
             ball is immediately returned (containment beats proximity).
          2. Among remaining players, return the one within
             possession_threshold_px pixels (if any).

        Parameters
        ----------
        ball_center : Point
            Ball centre (x, y).
        ball_bbox : BBox
            Full ball bounding box.
        player_tracks_frame : Dict[int, Dict]
            All tracked players in the current frame.

        Returns
        -------
        int
            Track ID of the possessing player, or ``NO_POSSESSION``.
        """
        best_player_id = NO_POSSESSION
        min_dist = float("inf")

        for player_id, track_data in player_tracks_frame.items():
            player_bbox = track_data["bbox"]

            # Priority 1: containment check
            containment = compute_ball_containment_ratio(player_bbox, ball_bbox)
            if containment >= self.containment_threshold:
                return player_id

            # Priority 2: proximity check
            dist = self._min_distance_to_ball(player_bbox, ball_center)
            if dist < self.possession_threshold_px and dist < min_dist:
                min_dist = dist
                best_player_id = player_id

        return best_player_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_possession(
        self,
        player_tracks: List[Dict[int, Dict]],
        ball_tracks: List[Dict[int, Dict]],
    ) -> List[int]:
        """
        Return per-frame ball possession (player_id or NO_POSSESSION).

        Algorithm
        ---------
        Pass 1 — Raw candidates:
            For each frame, find the best candidate player using containment
            and proximity rules.

        Pass 2 — Temporal smoothing:
            Slide through the candidate list counting consecutive frames
            attributed to the same player.  Only emit that player once the
            streak reaches ``min_possession_frames``.  This removes flicker
            caused by mid-air ball frames and borderline distance readings.

        Parameters
        ----------
        player_tracks : List[Dict]
            Per-frame player tracks.
        ball_tracks : List[Dict]
            Per-frame ball positions.

        Returns
        -------
        List[int]
            Per-frame player_id (or ``NO_POSSESSION = -1``).

        Time Complexity  : O(N × P) — N frames, P players per frame
        Space Complexity : O(N)
        """
        n_frames = len(player_tracks)
        raw_candidates: List[int] = [NO_POSSESSION] * n_frames

        # Pass 1: per-frame candidate detection
        for frame_idx, (player_frame, ball_frame) in enumerate(
            zip(player_tracks, ball_tracks)
        ):
            ball_data = ball_frame.get(1, {})
            ball_bbox = ball_data.get("bbox", [])
            if not ball_bbox:
                continue

            bx1, by1, bx2, by2 = ball_bbox
            ball_center: Point = (int((bx1 + bx2) / 2), int((by1 + by2) / 2))

            raw_candidates[frame_idx] = self._find_best_candidate(
                ball_center, ball_bbox, player_frame
            )

        # Pass 2: temporal smoothing
        possession: List[int] = [NO_POSSESSION] * n_frames
        streak_player = NO_POSSESSION
        streak_count = 0
        streak_start = 0

        for i, candidate in enumerate(raw_candidates):
            if candidate == streak_player and candidate != NO_POSSESSION:
                streak_count += 1
                if streak_count >= self.min_possession_frames:
                    # Retroactively fill from start of streak
                    for j in range(streak_start, i + 1):
                        possession[j] = streak_player
            else:
                streak_player = candidate
                streak_count = 1
                streak_start = i

        logger.info(
            "BallPossessionDetector: possession computed for %d frames "
            "(smoothing window: %d frames)",
            n_frames, self.min_possession_frames,
        )
        return possession
