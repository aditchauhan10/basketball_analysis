"""
Player track visualization.

Draws per-player bounding box indicators (ellipses) coloured by team,
and marks the ball-holder with a possession triangle.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.visualization.drawing_utils import (
    draw_player_ellipse,
    draw_possession_triangle,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Default team colours in BGR — can be overridden via AppConfig
_DEFAULT_TEAM_COLOURS: Dict[int, Tuple[int, int, int]] = {
    1: (60, 200, 255),    # warm gold/amber
    2: (230, 100, 50),    # deep sky blue
}


class PlayerDrawer:
    """
    Annotates video frames with player tracking indicators.

    Parameters
    ----------
    team1_colour : Tuple[int, int, int]
        BGR colour for Team 1 players.
    team2_colour : Tuple[int, int, int]
        BGR colour for Team 2 players.
    possession_colour : Tuple[int, int, int]
        BGR colour of the possession triangle marker.
    """

    def __init__(
        self,
        team1_colour: Tuple[int, int, int] = _DEFAULT_TEAM_COLOURS[1],
        team2_colour: Tuple[int, int, int] = _DEFAULT_TEAM_COLOURS[2],
        possession_colour: Tuple[int, int, int] = (0, 0, 230),
    ) -> None:
        self.team_colours = {1: team1_colour, 2: team2_colour}
        self.possession_colour = possession_colour

    def draw(
        self,
        frames: List[np.ndarray],
        player_tracks: List[Dict[int, Dict]],
        team_assignments: List[Dict[int, int]],
        possession: List[int],
    ) -> List[np.ndarray]:
        """
        Annotate all frames with player ellipses and possession markers.

        Parameters
        ----------
        frames : List[np.ndarray]
            Input video frames (not modified in place; copies are made).
        player_tracks : List[Dict[int, Dict]]
            Per-frame player tracks with ``{"bbox": [...]}`` entries.
        team_assignments : List[Dict[int, int]]
            Per-frame player_id → team_id (1 or 2).
        possession : List[int]
            Per-frame player_id of ball possessor (-1 = no possession).

        Returns
        -------
        List[np.ndarray]
            Annotated frames.
        """
        output_frames = []

        for frame_idx, frame in enumerate(frames):
            annotated = frame.copy()
            player_frame = player_tracks[frame_idx]
            team_frame = team_assignments[frame_idx]
            ball_holder = possession[frame_idx]

            for player_id, track_data in player_frame.items():
                bbox = track_data["bbox"]
                team_id = team_frame.get(player_id, 1)
                colour = self.team_colours.get(team_id, self.team_colours[1])

                draw_player_ellipse(annotated, bbox, colour, track_id=player_id)

                if player_id == ball_holder:
                    draw_possession_triangle(annotated, bbox, self.possession_colour)

            output_frames.append(annotated)

        return output_frames
