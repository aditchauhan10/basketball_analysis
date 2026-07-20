"""
Video I/O utilities for the Basketball Analysis System.

Provides thin, well-typed wrappers around OpenCV's VideoCapture and
VideoWriter so that the rest of the pipeline never imports cv2 directly
for I/O concerns.
"""

from __future__ import annotations

import os
from typing import List

import cv2
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


def read_video(video_path: str) -> List[np.ndarray]:
    """
    Read every frame from a video file into memory.

    Parameters
    ----------
    video_path : str
        Absolute or relative path to the source video.

    Returns
    -------
    List[np.ndarray]
        Ordered list of BGR frames (shape: H × W × 3, dtype uint8).

    Raises
    ------
    FileNotFoundError
        If *video_path* does not exist on disk.
    RuntimeError
        If OpenCV cannot open the file (corrupt codec, wrong extension, etc.).

    Notes
    -----
    Loading all frames into RAM is intentional: downstream modules need
    random-access to any frame (e.g. stub caching, team-assignment sampling).
    For very long videos (> ~10 min at 1080p) consider a streaming approach.

    Time Complexity  : O(N)  — N = number of frames
    Space Complexity : O(N)  — each frame ≈ W×H×3 bytes
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path!r}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path!r}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    logger.info(
        "Reading video: %s  (%d frames @ %.1f fps)", video_path, total, fps_src
    )

    frames: List[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    logger.info("Loaded %d frames into memory", len(frames))
    return frames


def save_video(
    frames: List[np.ndarray],
    output_path: str,
    fps: int = 24,
) -> None:
    """
    Write a list of BGR frames to an AVI video file.

    Parameters
    ----------
    frames : List[np.ndarray]
        Ordered sequence of BGR frames to write.
    output_path : str
        Destination file path (directory is created if it does not exist).
    fps : int
        Frames-per-second for the output file.  Defaults to 24.

    Raises
    ------
    ValueError
        If *frames* is empty.
    RuntimeError
        If OpenCV fails to open the VideoWriter (bad codec, permission, etc.).

    Notes
    -----
    Uses the XVID codec which produces AVI files playable on all major
    platforms without GPU decoding requirements.
    """
    if not frames:
        raise ValueError("No frames provided to save_video().")

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(
            f"OpenCV VideoWriter failed to open: {output_path!r}. "
            "Check codec availability and write permissions."
        )

    logger.info(
        "Saving %d frames → %s  (%dx%d @ %d fps)",
        len(frames), output_path, width, height, fps,
    )

    for frame in frames:
        writer.write(frame)

    writer.release()
    logger.info("Video saved successfully: %s", output_path)
