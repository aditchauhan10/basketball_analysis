"""
Player detection and multi-object tracking.

Uses YOLO for per-frame detection and ByteTrack (via the supervision library)
for maintaining consistent player IDs across frames.

Why ByteTrack?
--------------
ByteTrack is a high-performance, association-based multi-object tracker.
It maintains identity even through brief occlusions by using a two-stage
matching strategy:

  Stage 1 — High-confidence detections matched to existing tracks via IoU.
  Stage 2 — Low-confidence detections used to recover lost tracks.

This is far superior to naive IoU matching and handles the frequent player
occlusions in basketball (screens, box-outs, drives to the basket).

Reference: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating
Every Detection Box", ECCV 2022.
"""

from __future__ import annotations

from typing import Any, Dict, List

import supervision as sv

from src.tracking.base_tracker import BaseTracker
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Class label expected from the player-detection model
_PLAYER_CLASS_LABEL = "Player"


class PlayerTracker(BaseTracker):
    """
    Tracks all players across video frames using YOLO + ByteTrack.

    Inherits batched inference and caching from ``BaseTracker``.

    Parameters
    ----------
    model_path : str
        Path to YOLO player-detection weights (.pt).
    batch_size : int
        Frames per YOLO inference call.
    confidence : float
        Minimum detection confidence (0–1).
    """

    def __init__(
        self,
        model_path: str,
        batch_size: int = 20,
        confidence: float = 0.5,
    ) -> None:
        super().__init__(model_path, batch_size, confidence)
        # ByteTrack instance — one shared tracker maintains state across frames
        self.byte_tracker = sv.ByteTrack()

    def _extract_tracks_from_detections(
        self, detections: List[Any]
    ) -> List[Dict[int, Dict]]:
        """
        Convert YOLO detections into per-frame player track dicts using ByteTrack.

        Algorithm
        ---------
        For each frame:
          1. Convert YOLO result → supervision Detections object.
          2. Feed into ByteTrack which assigns / maintains track IDs.
          3. For every detection labelled "Player", record:
               track_id → {"bbox": [x1, y1, x2, y2]}

        Parameters
        ----------
        detections : List[Results]
            Raw YOLO outputs from detect_frames().

        Returns
        -------
        List[Dict[int, Dict]]
            One dict per frame mapping track_id → bbox dict.

        Time Complexity  : O(N × D log D)  — N frames, D detections/frame
                          (ByteTrack's Hungarian assignment is O(D log D))
        Space Complexity : O(N × D)
        """
        all_tracks: List[Dict[int, Dict]] = []

        for frame_num, detection in enumerate(detections):
            class_names_by_id: Dict[int, str] = detection.names
            class_id_by_name = {v: k for k, v in class_names_by_id.items()}

            sv_detections = sv.Detections.from_ultralytics(detection)
            tracked = self.byte_tracker.update_with_detections(sv_detections)

            frame_tracks: Dict[int, Dict] = {}
            for tracked_detection in tracked:
                bbox = tracked_detection[0].tolist()
                class_id = int(tracked_detection[3])
                track_id = int(tracked_detection[4])

                if class_id == class_id_by_name.get(_PLAYER_CLASS_LABEL, -1):
                    frame_tracks[track_id] = {"bbox": bbox}

            all_tracks.append(frame_tracks)

        logger.info("PlayerTracker: built tracks for %d frames", len(all_tracks))
        return all_tracks
