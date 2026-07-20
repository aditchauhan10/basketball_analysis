"""
Homography transform wrapper.

A homography (or projective transform) is a 3×3 matrix H that maps points
from one 2-D plane to another.  In this pipeline it maps detected player
positions in camera-view pixel coordinates to positions on a flat top-down
court diagram (the "tactical view").

Mathematics
-----------
Given N ≥ 4 corresponding point pairs {(src_i, dst_i)}, OpenCV's
``findHomography`` computes H using the Direct Linear Transform (DLT)
algorithm, optionally with RANSAC outlier rejection.

For a point p in the source plane:
    p' = H × [p.x, p.y, 1]ᵀ   (homogeneous coordinates)
    result = (p'[0]/p'[2], p'[1]/p'[2])   (perspective division)

Why ≥ 4 points?
---------------
A homography has 8 degrees of freedom (9 matrix entries, normalised so
H[2,2] = 1).  Each point correspondence provides 2 equations, so we need
at least 4 non-collinear point pairs for a unique solution.

Reference: Hartley & Zisserman, "Multiple View Geometry in Computer Vision",
           Chapter 2.

Time Complexity : O(N) for the DLT solve (N = number of correspondences)
Space Complexity: O(1) — stores only the 3×3 matrix
"""

from __future__ import annotations

import cv2
import numpy as np


class Homography:
    """
    Wraps a 3×3 perspective transform matrix for point mapping.

    Parameters
    ----------
    source_points : np.ndarray
        Shape (N, 2) — points in the source (camera) plane.
    target_points : np.ndarray
        Shape (N, 2) — corresponding points in the target (tactical) plane.

    Raises
    ------
    ValueError
        If fewer than 4 point pairs are provided, or if OpenCV cannot
        compute a valid homography (degenerate/collinear configuration).
    """

    MIN_POINTS = 4

    def __init__(
        self,
        source_points: np.ndarray,
        target_points: np.ndarray,
    ) -> None:
        if len(source_points) < self.MIN_POINTS:
            raise ValueError(
                f"Homography requires at least {self.MIN_POINTS} point "
                f"pairs; got {len(source_points)}."
            )

        src = source_points.astype(np.float32)
        dst = target_points.astype(np.float32)

        self._matrix, _ = cv2.findHomography(src, dst)

        if self._matrix is None:
            raise ValueError(
                "Homography matrix could not be computed.  "
                "Check for collinear or near-duplicate point pairs."
            )

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """
        Map *points* from the source plane to the target plane.

        Parameters
        ----------
        points : np.ndarray
            Shape (N, 2) — points in the source coordinate system.

        Returns
        -------
        np.ndarray
            Shape (N, 2) float32 — transformed points in the target system.

        Notes
        -----
        ``cv2.perspectiveTransform`` applies the perspective division
        internally so the output is in Euclidean (non-homogeneous) coords.
        """
        pts = points.reshape(-1, 1, 2).astype(np.float32)
        transformed = cv2.perspectiveTransform(pts, self._matrix)
        return transformed.reshape(-1, 2).astype(np.float32)

    @property
    def matrix(self) -> np.ndarray:
        """The underlying 3×3 homography matrix."""
        return self._matrix.copy()
