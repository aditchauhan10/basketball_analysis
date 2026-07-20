"""
Tactical (bird's-eye) view transformer.

Converts player positions from broadcast-camera pixel space to a flat,
top-down court diagram — the "tactical view".

How the Tactical View Works
---------------------------
1. A fine-tuned YOLO model detects 18 court keypoints (corners, free-throw
   line intersections, midcourt circle, etc.) in each frame.
2. We validate each frame's keypoints by comparing the proportional distances
   between detected points to the expected distances on a standard court.
   Keypoints whose distance ratios deviate by more than ``error_tolerance``
   are set to zero (invalid).
3. Frames with ≥ 4 valid keypoints get a per-frame homography computed
   between the valid camera-space keypoints and their known positions on the
   tactical canvas.
4. Player foot positions are transformed through this homography into
   tactical-canvas coordinates.
5. Players whose transformed positions fall outside the canvas are filtered
   out (they were detected off-court).

Standard Basketball Court Dimensions (FIBA / NBA)
--------------------------------------------------
    Length : 28 m   (91.9 ft)
    Width  : 15 m   (49.2 ft)

The 300 × 161 px tactical canvas preserves this aspect ratio exactly:
    300 / 161 ≈ 1.864   vs.   28 / 15 ≈ 1.867  ✓
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.processing.homography import Homography
from src.utils.geometry import get_foot_position, BBox
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 18 canonical tactical-view keypoints (x, y) in the 300 × 161 canvas.
# These correspond to the same 18 court landmarks the YOLO keypoint model
# was trained to detect.  Order must match the model's output ordering.
# ---------------------------------------------------------------------------
TACTICAL_KEYPOINTS: List[Tuple[int, int]] = [
    (0, 0),       # 0  — Top-left corner
    (0, 10),      # 1  — Top-left, near baseline
    (0, 56),      # 2  — Left free-throw lane top-left
    (0, 107),     # 3  — Left free-throw lane bottom-left
    (0, 152),     # 4  — Bottom-left, near baseline
    (0, 161),     # 5  — Bottom-left corner
    (150, 161),   # 6  — Bottom midcourt
    (150, 0),     # 7  — Top midcourt
    (62, 56),     # 8  — Left free-throw lane top-right
    (62, 107),    # 9  — Left free-throw lane bottom-right
    (300, 161),   # 10 — Bottom-right corner
    (300, 152),   # 11 — Bottom-right, near baseline
    (300, 107),   # 12 — Right free-throw lane bottom-right
    (300, 56),    # 13 — Right free-throw lane top-right
    (300, 10),    # 14 — Top-right, near baseline
    (300, 0),     # 15 — Top-right corner
    (238, 56),    # 16 — Right free-throw lane top-left
    (238, 107),   # 17 — Right free-throw lane bottom-left
]


class TacticalViewTransformer:
    """
    Transforms player positions into a top-down tactical view.

    Parameters
    ----------
    court_image_path : str
        Path to the 300 × 161 court diagram PNG used for the overlay.
    canvas_width : int
        Pixel width of the tactical canvas (default 300).
    canvas_height : int
        Pixel height of the tactical canvas (default 161).
    court_width_m : float
        Real court width in metres (default 28.0 — standard FIBA/NBA).
    court_height_m : float
        Real court height in metres (default 15.0).
    error_tolerance : float
        Maximum relative error for keypoint validation (default 0.8 = 80%).
    """

    def __init__(
        self,
        court_image_path: str,
        canvas_width: int = 300,
        canvas_height: int = 161,
        court_width_m: float = 28.0,
        court_height_m: float = 15.0,
        error_tolerance: float = 0.8,
    ) -> None:
        self.court_image_path = court_image_path
        self.width = canvas_width
        self.height = canvas_height
        self.actual_width_in_meters = court_width_m
        self.actual_height_in_meters = court_height_m
        self.error_tolerance = error_tolerance
        self.key_points = TACTICAL_KEYPOINTS

    # ------------------------------------------------------------------
    # Keypoint validation
    # ------------------------------------------------------------------

    def validate_keypoints(
        self, keypoints_per_frame: List[Any]
    ) -> List[Any]:
        """
        Validate detected court keypoints by checking proportional consistency.

        Algorithm
        ---------
        For each frame:
          - Extract the 18 detected keypoint (x, y) pairs.
          - For each keypoint i, measure its distance to keypoint 0 in both
            the detected frame coordinates and in the canonical tactical canvas.
          - Compute the relative error: |d_frame / d_tactical − 1|.
          - If any keypoint's error > error_tolerance, zero out that keypoint
            (mark it invalid).

        This rejects keypoints that the model detected in the wrong location,
        which would corrupt the homography calculation.

        Parameters
        ----------
        keypoints_per_frame : List[Any]
            Raw keypoints from ``CourtKeypointDetector.get_court_keypoints()``.

        Returns
        -------
        List[Any]
            Same structure with bad keypoints zeroed out.

        Time Complexity : O(N × K²)  — N frames, K keypoints (K=18 → O(N))
        """
        validated = []
        for kp_obj in keypoints_per_frame:
            kp_xy = kp_obj.xy[0].tolist() if (
                kp_obj is not None and kp_obj.xy is not None and len(kp_obj.xy) > 0
            ) else []

            if len(kp_xy) < len(TACTICAL_KEYPOINTS):
                validated.append(kp_obj)
                continue

            anchor_det = np.array(kp_xy[0])
            anchor_tac = np.array(TACTICAL_KEYPOINTS[0])

            for i in range(1, len(TACTICAL_KEYPOINTS)):
                det_pt = np.array(kp_xy[i])
                tac_pt = np.array(TACTICAL_KEYPOINTS[i])

                d_det = np.linalg.norm(det_pt - anchor_det)
                d_tac = np.linalg.norm(tac_pt - anchor_tac)

                if d_tac == 0:
                    continue

                ratio_error = abs(d_det / d_tac - 1.0)
                if ratio_error > self.error_tolerance:
                    kp_xy[i] = [0.0, 0.0]

            # Write back (mutating the tensor's data via a copy is complex;
            # we store as a patched list structure)
            try:
                kp_obj.xy[0] = kp_xy
            except Exception:
                pass  # Some supervision versions return read-only tensors
            validated.append(kp_obj)

        logger.debug(
            "TacticalViewTransformer: validated keypoints for %d frames",
            len(validated),
        )
        return validated

    # ------------------------------------------------------------------
    # Player position transformation
    # ------------------------------------------------------------------

    def transform_players(
        self,
        keypoints_per_frame: List[Any],
        player_tracks: List[Dict[int, Dict]],
    ) -> List[Dict[int, List[float]]]:
        """
        Project player foot positions onto the tactical canvas.

        For each frame:
          1. Extract valid (non-zero) keypoint pairs from the detected frame
             and the canonical tactical layout.
          2. If ≥ 4 valid pairs exist, compute a per-frame homography.
          3. Transform all player foot positions through the homography.
          4. Discard positions that fall outside the canvas bounds.

        Parameters
        ----------
        keypoints_per_frame : List
            Validated keypoints from ``validate_keypoints()``.
        player_tracks : List[Dict]
            Per-frame player tracks with ``{"bbox": [...]}`` entries.

        Returns
        -------
        List[Dict[int, List[float]]]
            Per-frame dict: player_id → [tactical_x, tactical_y].

        Time Complexity: O(N × P)  — N frames, P players per frame
        """
        all_tactical_positions: List[Dict[int, List[float]]] = []

        for frame_idx, (kp_obj, player_frame) in enumerate(
            zip(keypoints_per_frame, player_tracks)
        ):
            frame_positions: Dict[int, List[float]] = {}

            # Extract valid keypoint correspondences
            try:
                kp_xy = kp_obj.xy[0].tolist() if (
                    kp_obj is not None and len(kp_obj.xy) > 0
                ) else []
            except Exception:
                kp_xy = []

            src_pts, dst_pts = [], []
            for i, (det_pt, tac_pt) in enumerate(
                zip(kp_xy, TACTICAL_KEYPOINTS)
            ):
                if det_pt[0] != 0 or det_pt[1] != 0:
                    src_pts.append(det_pt)
                    dst_pts.append(tac_pt)

            if len(src_pts) < Homography.MIN_POINTS:
                all_tactical_positions.append(frame_positions)
                continue

            try:
                homography = Homography(
                    np.array(src_pts), np.array(dst_pts)
                )
            except ValueError as exc:
                logger.debug("Frame %d: homography failed — %s", frame_idx, exc)
                all_tactical_positions.append(frame_positions)
                continue

            # Transform player foot positions
            for player_id, track_data in player_frame.items():
                foot_x, foot_y = get_foot_position(track_data["bbox"])
                transformed = homography.transform_points(
                    np.array([[foot_x, foot_y]])
                )
                tx, ty = float(transformed[0][0]), float(transformed[0][1])

                # Filter out-of-bounds positions
                if 0 <= tx <= self.width and 0 <= ty <= self.height:
                    frame_positions[player_id] = [tx, ty]

            all_tactical_positions.append(frame_positions)

        logger.info(
            "TacticalViewTransformer: transformed positions for %d frames",
            len(all_tactical_positions),
        )
        return all_tactical_positions
