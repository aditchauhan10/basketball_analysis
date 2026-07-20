"""
Court keypoint detection using a YOLO pose-style model.

The model outputs 18 keypoints per frame that correspond to fixed locations
on a standard basketball court (corners, free-throw line intersections,
midcourt line, etc.).  These keypoints are used downstream to compute a
homography transform from camera view to tactical (bird's-eye) view.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional

from ultralytics import YOLO

from src.utils.cache import load_cache, save_cache
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CourtKeypointDetector:
    """
    Detects court keypoints in every frame using a fine-tuned YOLO model.

    Parameters
    ----------
    model_path : str
        Path to the YOLO court-keypoint weights (.pt).
    batch_size : int
        Frames per inference call.
    confidence : float
        Minimum detection confidence.

    Raises
    ------
    FileNotFoundError
        If *model_path* does not exist.
    """

    def __init__(
        self,
        model_path: str,
        batch_size: int = 20,
        confidence: float = 0.5,
    ) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Court keypoint model not found: {model_path!r}"
            )
        self.model = YOLO(model_path)
        self.batch_size = batch_size
        self.confidence = confidence
        logger.debug("CourtKeypointDetector initialised — model: %s", model_path)

    def get_court_keypoints(
        self,
        frames: List[Any],
        use_cache: bool = False,
        cache_path: Optional[str] = None,
    ) -> List[Any]:
        """
        Detect court keypoints in every frame.

        Parameters
        ----------
        frames : List[np.ndarray]
            BGR video frames.
        use_cache : bool
            Load from pickle cache if available.
        cache_path : str or None
            Path to the ``.pkl`` cache file.

        Returns
        -------
        List[ultralytics.engine.results.Keypoints]
            One keypoints object per frame (18 points each).

        Notes
        -----
        The model is a YOLO-pose variant trained on labelled court images.
        It directly regresses keypoint coordinates, which are then used to
        compute a per-frame homography (see processing.tactical_view).

        Time Complexity  : O(ceil(N / B) × T_yolo)
        Space Complexity : O(N)
        """
        cached = load_cache(use_cache, cache_path)
        if cached is not None and len(cached) == len(frames):
            logger.info(
                "CourtKeypointDetector: loaded %d frames from cache", len(cached)
            )
            return cached

        logger.info(
            "CourtKeypointDetector: detecting keypoints in %d frames…", len(frames)
        )

        all_keypoints: List[Any] = []
        total_batches = (len(frames) + self.batch_size - 1) // self.batch_size

        for batch_idx, start in enumerate(range(0, len(frames), self.batch_size)):
            batch = frames[start: start + self.batch_size]
            results = self.model.predict(batch, conf=self.confidence, verbose=False)
            for result in results:
                all_keypoints.append(result.keypoints)

            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == total_batches:
                logger.debug(
                    "CourtKeypointDetector: batch %d / %d",
                    batch_idx + 1, total_batches,
                )

        save_cache(cache_path, all_keypoints)
        logger.info(
            "CourtKeypointDetector: extracted keypoints for %d frames",
            len(all_keypoints),
        )
        return all_keypoints
