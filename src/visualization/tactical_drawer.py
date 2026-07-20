"""
Tactical view overlay drawer.

Composites a top-down court diagram onto the bottom corner of each frame
and plots player positions as coloured dots, with a red ring around the
ball holder.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)

_OVERLAY_X = 20
_OVERLAY_Y = 40
_DOT_RADIUS = 5


class TacticalDrawer:
    """
    Overlays the tactical (bird's-eye) view on each video frame.

    Parameters
    ----------
    court_image_path : str
        Path to the 300 × 161 court diagram PNG.
    canvas_width : int
        Width of the tactical canvas in pixels.
    canvas_height : int
        Height of the tactical canvas in pixels.
    tactical_keypoints : List[Tuple[int, int]]
        Canonical keypoint positions on the tactical canvas.
    team1_colour : Tuple[int, int, int]
        BGR colour for Team 1 player dots.
    team2_colour : Tuple[int, int, int]
        BGR colour for Team 2 player dots.
    overlay_alpha : float
        Opacity of the tactical court overlay (0–1).
    """

    def __init__(
        self,
        court_image_path: str,
        canvas_width: int = 300,
        canvas_height: int = 161,
        tactical_keypoints: Optional[List[Tuple[int, int]]] = None,
        team1_colour: Tuple[int, int, int] = (60, 200, 255),
        team2_colour: Tuple[int, int, int] = (230, 100, 50),
        overlay_alpha: float = 0.7,
    ) -> None:
        self.court_image_path = court_image_path
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.tactical_keypoints = tactical_keypoints or []
        self.team1_colour = team1_colour
        self.team2_colour = team2_colour
        self.overlay_alpha = overlay_alpha
        self._court_img: Optional[np.ndarray] = None

    def _load_court_image(self) -> Optional[np.ndarray]:
        """Load and cache the court diagram image."""
        if self._court_img is not None:
            return self._court_img
        if not os.path.exists(self.court_image_path):
            logger.warning(
                "TacticalDrawer: court image not found at %s — "
                "tactical overlay will be skipped.",
                self.court_image_path,
            )
            return None
        img = cv2.imread(self.court_image_path)
        self._court_img = cv2.resize(img, (self.canvas_width, self.canvas_height))
        return self._court_img

    def draw(
        self,
        frames: List[np.ndarray],
        tactical_positions: List[Dict[int, List[float]]],
        team_assignments: List[Dict[int, int]],
        possession: List[int],
    ) -> List[np.ndarray]:
        """
        Annotate frames with the tactical view overlay.

        Parameters
        ----------
        frames : List[np.ndarray]
            Input video frames.
        tactical_positions : List[Dict[int, List[float]]]
            Per-frame tactical-canvas positions from TacticalViewTransformer.
        team_assignments : List[Dict[int, int]]
            Per-frame player_id → team_id.
        possession : List[int]
            Per-frame ball-holder player_id.

        Returns
        -------
        List[np.ndarray]
            Annotated frames.
        """
        court_img = self._load_court_image()
        output = []

        for frame_idx, frame in enumerate(frames):
            annotated = frame.copy()
            fh, fw = annotated.shape[:2]

            if court_img is None:
                output.append(annotated)
                continue

            # Overlay base court image
            ox, oy = _OVERLAY_X, _OVERLAY_Y
            region = annotated[oy: oy + self.canvas_height, ox: ox + self.canvas_width]
            if region.shape[:2] == (self.canvas_height, self.canvas_width):
                blended = cv2.addWeighted(
                    court_img, self.overlay_alpha, region, 1 - self.overlay_alpha, 0
                )
                annotated[oy: oy + self.canvas_height, ox: ox + self.canvas_width] = blended

            # Draw player dots
            ball_holder = possession[frame_idx]
            team_frame = team_assignments[frame_idx]

            for player_id, (tx, ty) in tactical_positions[frame_idx].items():
                px = ox + int(tx)
                py = oy + int(ty)
                team_id = team_frame.get(player_id, 1)
                colour = self.team1_colour if team_id == 1 else self.team2_colour

                cv2.circle(annotated, (px, py), _DOT_RADIUS, colour, -1)
                cv2.circle(annotated, (px, py), _DOT_RADIUS, (255, 255, 255), 1)

                if player_id == ball_holder:
                    cv2.circle(annotated, (px, py), _DOT_RADIUS + 3, (0, 0, 230), 2)

            output.append(annotated)

        return output
