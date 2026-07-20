"""
Public API for the src.utils package.
"""
# video_io requires cv2 — imported lazily to avoid breaking pure-Python modules
# when OpenCV is not installed (e.g. in test environments).
def read_video(path):
    from .video_io import read_video as _rv
    return _rv(path)

def save_video(frames, path, fps=24):
    from .video_io import save_video as _sv
    return _sv(frames, path, fps)

from .geometry import (
    get_bbox_center,
    get_bbox_width,
    get_bbox_height,
    get_bbox_area,
    get_foot_position,
    scale_bbox,
    euclidean_distance,
    measure_xy_distance,
    compute_iou,
    compute_ball_containment_ratio,
)
from .cache import save_cache, load_cache
from .logger import get_logger, setup_logging

__all__ = [
    # video I/O
    "read_video",
    "save_video",
    # geometry
    "get_bbox_center",
    "get_bbox_width",
    "get_bbox_height",
    "get_bbox_area",
    "get_foot_position",
    "scale_bbox",
    "euclidean_distance",
    "measure_xy_distance",
    "compute_iou",
    "compute_ball_containment_ratio",
    # cache
    "save_cache",
    "load_cache",
    # logger
    "get_logger",
    "setup_logging",
]
