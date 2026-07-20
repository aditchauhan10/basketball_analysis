"""
Court keypoint visualization.

Renders the detected court keypoints as numbered dots on each frame.
Useful for debugging the keypoint detector and validating the homography.
"""

from __future__ import annotations

from typing import Any, List

import cv2
import numpy as np
import supervision as sv

from src.utils.logger import get_logger

logger = get_logger(__name__)

_KP_COLOUR = sv.Color.from_hex("#FF3C3C")   # bright red


class CourtDrawer:
    """
    Draws detected court keypoints on video frames using supervision annotators.

    Parameters
    ----------
    radius : int
        Pixel radius of each keypoint dot.
    """

    def __init__(self, radius: int = 8) -> None:
        self._vertex_annotator = sv.VertexAnnotator(color=_KP_COLOUR, radius=radius)
        self._label_annotator = sv.VertexLabelAnnotator(
            color=_KP_COLOUR, text_color=sv.Color.WHITE
        )

    def draw(
        self,
        frames: List[np.ndarray],
        court_keypoints: List[Any],
    ) -> List[np.ndarray]:
        """
        Annotate frames with court keypoint dots and index labels.

        Parameters
        ----------
        frames : List[np.ndarray]
            Input frames.
        court_keypoints : List
            Raw keypoints from CourtKeypointDetector.

        Returns
        -------
        List[np.ndarray]
            Annotated frames.
        """
        output = []
        for frame, kp_obj in zip(frames, court_keypoints):
            annotated = frame.copy()
            try:
                if kp_obj is not None and kp_obj.xy is not None and len(kp_obj.xy) > 0:
                    kp_sv = sv.KeyPoints(xy=kp_obj.xy)
                    annotated = self._vertex_annotator.annotate(annotated, kp_sv)
                    labels = [str(i) for i in range(len(kp_obj.xy[0]))]
                    annotated = self._label_annotator.annotate(annotated, kp_sv, labels=labels)
            except Exception as exc:
                logger.debug("CourtDrawer: skipping frame — %s", exc)
            output.append(annotated)
        return output
