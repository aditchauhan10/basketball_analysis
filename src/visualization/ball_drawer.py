"""Ball track visualization."""
from __future__ import annotations
from typing import Dict, List
import numpy as np
from src.visualization.drawing_utils import draw_ball_triangle


class BallDrawer:
    """Draws a triangle indicator above the ball's bounding box each frame."""

    COLOUR = (50, 230, 50)   # vivid green

    def draw(
        self,
        frames: List[np.ndarray],
        ball_tracks: List[Dict[int, Dict]],
    ) -> List[np.ndarray]:
        output = []
        for frame, ball_frame in zip(frames, ball_tracks):
            annotated = frame.copy()
            ball_data = ball_frame.get(1, {})
            if "bbox" in ball_data:
                draw_ball_triangle(annotated, ball_data["bbox"], self.COLOUR)
            output.append(annotated)
        return output
