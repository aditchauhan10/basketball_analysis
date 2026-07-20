"""
Geometry and bounding-box utilities.

All functions operate on bounding boxes in [x1, y1, x2, y2] format
(top-left and bottom-right corners), which is the format produced by
both YOLO and supervision.

Design Notes
------------
- Pure Python / NumPy — no OpenCV dependency so these helpers can be used
  in any layer of the pipeline.
- All functions are typed and handle edge cases (zero-area boxes, etc.)
- Complexity: every function is O(1) on individual boxes.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
BBox = List[float]           # [x1, y1, x2, y2]
Point = Tuple[int, int]      # (x, y) integer pixel coordinate


# ---------------------------------------------------------------------------
# Bounding-box helpers
# ---------------------------------------------------------------------------

def get_bbox_center(bbox: BBox) -> Point:
    """
    Return the integer (x, y) centre of *bbox*.

    Parameters
    ----------
    bbox : BBox
        Bounding box as [x1, y1, x2, y2].

    Returns
    -------
    Point
        Centre coordinates rounded to the nearest pixel.
    """
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def get_bbox_width(bbox: BBox) -> float:
    """Return the pixel width of *bbox*."""
    return bbox[2] - bbox[0]


def get_bbox_height(bbox: BBox) -> float:
    """Return the pixel height of *bbox*."""
    return bbox[3] - bbox[1]


def get_bbox_area(bbox: BBox) -> float:
    """Return the pixel area of *bbox*.  Returns 0 for degenerate boxes."""
    w = get_bbox_width(bbox)
    h = get_bbox_height(bbox)
    return max(0.0, w * h)


def get_foot_position(bbox: BBox) -> Point:
    """
    Return the bottom-centre of *bbox* as a proxy for a player's foot
    contact point on the court.

    This is used instead of the full bbox centre because:
    - The foot position maps more accurately to the court surface.
    - It is robust to different player heights / crouching stances.
    """
    x1, y1, x2, y2 = bbox
    return int((x1 + x2) / 2), int(y2)


def scale_bbox(bbox: BBox, scale: float) -> BBox:
    """
    Scale *bbox* uniformly around its centre by *scale*.

    Useful for slightly expanding a player bbox before containment checks.
    """
    cx, cy = get_bbox_center(bbox)
    w = get_bbox_width(bbox) * scale / 2
    h = get_bbox_height(bbox) * scale / 2
    return [cx - w, cy - h, cx + w, cy + h]


# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------

def euclidean_distance(p1: Point, p2: Point) -> float:
    """
    Euclidean distance between two 2-D points.

    Parameters
    ----------
    p1, p2 : Point
        Integer or float (x, y) coordinates.

    Returns
    -------
    float
        Pixel distance.  O(1) time and space.
    """
    return float(np.linalg.norm(np.array(p1, dtype=float) - np.array(p2, dtype=float)))


def measure_xy_distance(p1: Point, p2: Point) -> Tuple[float, float]:
    """
    Return signed component-wise distance (Δx, Δy) from *p2* to *p1*.

    Useful for directional velocity calculations.
    """
    return float(p1[0] - p2[0]), float(p1[1] - p2[1])


# ---------------------------------------------------------------------------
# Intersection-over-Union (IoU)
# ---------------------------------------------------------------------------

def compute_iou(bbox_a: BBox, bbox_b: BBox) -> float:
    """
    Compute the Intersection-over-Union of two bounding boxes.

    Parameters
    ----------
    bbox_a, bbox_b : BBox
        Two bounding boxes in [x1, y1, x2, y2] format.

    Returns
    -------
    float
        IoU ∈ [0, 1].  Returns 0 if either box has zero area.

    Algorithm
    ---------
    1. Clip the intersection rectangle.
    2. IoU = intersection_area / union_area, where
       union_area = area_a + area_b - intersection_area.

    This is the standard metric used in object detection evaluation (PASCAL VOC).
    Time Complexity: O(1)
    """
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = get_bbox_area(bbox_a)
    area_b = get_bbox_area(bbox_b)
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def compute_ball_containment_ratio(player_bbox: BBox, ball_bbox: BBox) -> float:
    """
    Fraction of the ball's area that lies within the player's bounding box.

    Unlike IoU, this is asymmetric: a small ball fully inside a large player
    bbox returns 1.0, which is exactly what we want for possession detection.

    Parameters
    ----------
    player_bbox : BBox
        Bounding box of the player.
    ball_bbox : BBox
        Bounding box of the ball.

    Returns
    -------
    float
        Containment ratio ∈ [0, 1].

    Time Complexity: O(1)
    """
    x1 = max(player_bbox[0], ball_bbox[0])
    y1 = max(player_bbox[1], ball_bbox[1])
    x2 = min(player_bbox[2], ball_bbox[2])
    y2 = min(player_bbox[3], ball_bbox[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ball_area = get_bbox_area(ball_bbox)

    if ball_area <= 0:
        return 0.0
    return intersection / ball_area
