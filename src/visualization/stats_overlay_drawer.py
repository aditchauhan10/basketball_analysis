"""
Unified statistics overlay drawer.

Replaces the three separate drawers (TeamBallControlDrawer,
PassInterceptionDrawer, SpeedAndDistanceDrawer) with a single cohesive
HUD panel.

Layout
------
  Bottom-left panel  — Pass and interception counts per team
  Bottom-right panel — Possession percentage with animated progress bar
  Player labels      — Speed (km/h) and distance (m) below each player bbox
  Top-right          — Frame counter

Design rationale: having three separate drawers caused overlapping panels
with inconsistent styling.  A single drawer ensures visual consistency and
makes it easy to add or remove stats without touching multiple files.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.visualization.drawing_utils import (
    draw_transparent_rect,
    draw_text,
    draw_horizontal_bar,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

_WHITE = (255, 255, 255)
_LIGHT_GREY = (200, 200, 200)


class StatsOverlayDrawer:
    """
    Renders a comprehensive stats HUD over the video frames.

    Parameters
    ----------
    team1_colour : Tuple[int, int, int]
        BGR colour for Team 1 (used in possession bar and text).
    team2_colour : Tuple[int, int, int]
        BGR colour for Team 2.
    panel_alpha : float
        Opacity of the HUD panel backgrounds (0–1).
    """

    def __init__(
        self,
        team1_colour: Tuple[int, int, int] = (60, 200, 255),
        team2_colour: Tuple[int, int, int] = (230, 100, 50),
        panel_alpha: float = 0.65,
    ) -> None:
        self.team1_colour = team1_colour
        self.team2_colour = team2_colour
        self.panel_alpha = panel_alpha

    def draw(
        self,
        frames: List[np.ndarray],
        player_tracks: List[Dict[int, Dict]],
        team_assignments: List[Dict[int, int]],
        possession: List[int],
        passes: List[int],
        interceptions: List[int],
        player_distances: List[Dict[int, float]],
        player_speeds: List[Dict[int, float]],
    ) -> List[np.ndarray]:
        """
        Annotate all frames with the full stats HUD.

        Parameters
        ----------
        frames : List[np.ndarray]
            Input video frames.
        player_tracks : List[Dict]
            Per-frame player bounding boxes.
        team_assignments : List[Dict]
            Per-frame player_id → team_id.
        possession : List[int]
            Per-frame ball holder player_id (-1 = none).
        passes : List[int]
            Per-frame pass indicator (1, 2, or -1).
        interceptions : List[int]
            Per-frame interception indicator (1, 2, or -1).
        player_distances : List[Dict]
            Per-frame cumulative distance per player (metres).
        player_speeds : List[Dict]
            Per-frame speed per player (km/h).

        Returns
        -------
        List[np.ndarray]
            Annotated frames.
        """
        output = []

        # Cumulative accumulators
        t1_possess = t2_possess = 0
        t1_passes = t2_passes = 0
        t1_intercepts = t2_intercepts = 0

        for frame_idx, frame in enumerate(frames):
            annotated = frame.copy()
            h, w = annotated.shape[:2]

            # --- Update cumulative counters ---
            holder = possession[frame_idx]
            if holder != -1:
                team = team_assignments[frame_idx].get(holder, -1)
                if team == 1:
                    t1_possess += 1
                elif team == 2:
                    t2_possess += 1

            if passes[frame_idx] == 1:
                t1_passes += 1
            elif passes[frame_idx] == 2:
                t2_passes += 1

            if interceptions[frame_idx] == 1:
                t1_intercepts += 1
            elif interceptions[frame_idx] == 2:
                t2_intercepts += 1

            total_possess = t1_possess + t2_possess
            t1_pct = (t1_possess / total_possess * 100) if total_possess > 0 else 50.0
            t2_pct = 100.0 - t1_pct

            # --- Possession panel (bottom-right) ---
            px1 = int(w * 0.60)
            px2 = w - 12
            py1 = int(h * 0.76)
            py2 = int(h * 0.93)
            draw_transparent_rect(annotated, px1, py1, px2, py2, alpha=self.panel_alpha)

            bar_x = px1 + 10
            bar_y = py1 + 14
            bar_w = px2 - px1 - 20
            bar_h = 12

            draw_horizontal_bar(
                annotated, bar_x, bar_y, bar_w, bar_h,
                fill_fraction=t1_pct / 100,
                fill_colour=self.team1_colour,
                bg_colour=self.team2_colour,
            )
            # Divider
            mid_x = bar_x + int(bar_w * t1_pct / 100)
            cv2_safe_rect(annotated, mid_x - 1, bar_y, mid_x + 1, bar_y + bar_h, _WHITE)

            draw_text(annotated, "POSSESSION", bar_x, bar_y - 2, _LIGHT_GREY, 0.40)
            draw_text(annotated,
                      f"Team 1  {t1_pct:.1f}%",
                      bar_x, bar_y + bar_h + 14,
                      self.team1_colour, 0.45)
            draw_text(annotated,
                      f"Team 2  {t2_pct:.1f}%",
                      bar_x + bar_w // 2, bar_y + bar_h + 14,
                      self.team2_colour, 0.45)

            # --- Events panel (bottom-left) ---
            ex1 = 12
            ex2 = int(w * 0.38)
            ey1 = int(h * 0.76)
            ey2 = int(h * 0.93)
            draw_transparent_rect(annotated, ex1, ey1, ex2, ey2, alpha=self.panel_alpha)

            draw_text(annotated, "EVENTS", ex1 + 10, ey1 + 14, _LIGHT_GREY, 0.40)
            draw_text(annotated,
                      f"Passes     T1: {t1_passes}   T2: {t2_passes}",
                      ex1 + 10, ey1 + 32, _WHITE, 0.42)
            draw_text(annotated,
                      f"Intercepts T1: {t1_intercepts}  T2: {t2_intercepts}",
                      ex1 + 10, ey1 + 50, _WHITE, 0.42)

            # --- Per-player speed & distance labels ---
            player_frame = player_tracks[frame_idx]
            frame_speeds = player_speeds[frame_idx] if frame_idx < len(player_speeds) else {}
            frame_dists = player_distances[frame_idx] if frame_idx < len(player_distances) else {}

            for player_id, track_data in player_frame.items():
                bbox = track_data["bbox"]
                x1, y1, x2, y2 = map(int, bbox)
                cx = (x1 + x2) // 2

                speed = frame_speeds.get(player_id, 0.0)
                dist = frame_dists.get(player_id, 0.0)

                label = f"{speed:.1f}km/h  {dist:.0f}m"
                draw_text(annotated, label, cx - 30, y2 + 14, _LIGHT_GREY, 0.35)

            # --- Frame counter (top-right) ---
            draw_text(
                annotated,
                f"Frame {frame_idx}",
                w - 110, 22,
                _LIGHT_GREY, 0.42,
            )

            output.append(annotated)

        return output


def cv2_safe_rect(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    colour: Tuple[int, int, int],
) -> None:
    """Draw a filled rectangle, clipping coordinates to frame bounds."""
    import cv2
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 > x1 and y2 > y1:
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, -1)
