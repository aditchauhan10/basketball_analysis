"""
Zero-shot team classification via vision-language model (fashion-CLIP).

How it works
------------
We use the ``patrickjohncyh/fashion-clip`` model — a CLIP variant fine-tuned
on fashion images — to classify each player's jersey colour without any
supervised training on basketball footage.

For each player crop, we compute CLIP similarity scores against two text
prompts (e.g. "white shirt" and "dark blue shirt") and assign the player to
the team with the higher score.

Why fashion-CLIP?
-----------------
Standard CLIP conflates object categories; asking "white shirt" returns
features biased towards the object being a shirt *and* white.  Fashion-CLIP
was trained specifically on clothing images, making its text-image alignment
substantially more accurate for jersey colour discrimination.

Caching strategy
-----------------
Team assignments are expensive (one CLIP forward pass per player per frame).
We cache results as a pickle file.  Additionally, the ``player_team_dict``
cache is cleared every 50 frames to handle substitutions and camera angle
changes that might confuse an otherwise persistent assignment.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from src.utils.cache import load_cache, save_cache
from src.utils.geometry import BBox
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MODEL_NAME = "patrickjohncyh/fashion-clip"
_RESET_INTERVAL = 50   # frames between player_team_dict cache resets


class TeamClassifier:
    """
    Classifies each tracked player into one of two teams using fashion-CLIP.

    Parameters
    ----------
    team1_description : str
        Natural-language description of Team 1 jersey (e.g. "white shirt").
    team2_description : str
        Natural-language description of Team 2 jersey (e.g. "dark blue shirt").
    reset_interval : int
        Number of frames between re-evaluations of persistent assignments.
        Lower values are more robust to substitutions but slower.

    Attributes
    ----------
    team_id_map : Dict[int, int]
        Maps player_id → team_id (1 or 2).  Persisted within a session to
        avoid redundant CLIP calls for players already classified.
    """

    TEAM_1_ID = 1
    TEAM_2_ID = 2

    def __init__(
        self,
        team1_description: str = "white shirt",
        team2_description: str = "dark blue shirt",
        reset_interval: int = _RESET_INTERVAL,
    ) -> None:
        self.team1_description = team1_description
        self.team2_description = team2_description
        self.reset_interval = reset_interval

        # Loaded lazily to avoid downloading the model on import
        self._model: Optional[CLIPModel] = None
        self._processor: Optional[CLIPProcessor] = None

        # Per-player assignment cache (cleared every reset_interval frames)
        self.team_id_map: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """Download and load the fashion-CLIP model (once per session)."""
        if self._model is not None:
            return
        logger.info("Loading fashion-CLIP model (%s)…", _MODEL_NAME)
        self._model = CLIPModel.from_pretrained(_MODEL_NAME)
        self._processor = CLIPProcessor.from_pretrained(_MODEL_NAME)
        logger.info("fashion-CLIP model loaded successfully")

    # ------------------------------------------------------------------
    # Core classification
    # ------------------------------------------------------------------

    def _classify_player_crop(
        self, frame: np.ndarray, bbox: BBox
    ) -> int:
        """
        Classify a single player crop as Team 1 or Team 2.

        Parameters
        ----------
        frame : np.ndarray
            Full video frame (BGR).
        bbox : BBox
            Player bounding box [x1, y1, x2, y2].

        Returns
        -------
        int
            ``TEAM_1_ID`` or ``TEAM_2_ID``.

        Algorithm
        ---------
        1. Crop the player region from the frame.
        2. Convert BGR → RGB → PIL Image.
        3. Encode both text prompts and the image with fashion-CLIP.
        4. Compute softmax over the two similarity scores.
        5. Return the team corresponding to the argmax.

        Time Complexity  : O(T_clip)  per player per frame (dominated by CLIP)
        Space Complexity : O(1)
        """
        x1, y1, x2, y2 = map(int, bbox)
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return self.TEAM_1_ID  # degenerate bbox — default to Team 1

        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_crop)

        prompts = [self.team1_description, self.team2_description]
        inputs = self._processor(
            text=prompts,
            images=pil_image,
            return_tensors="pt",
            padding=True,
        )
        outputs = self._model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)
        team_idx = int(probs.argmax(dim=1)[0])
        return self.TEAM_1_ID if team_idx == 0 else self.TEAM_2_ID

    def get_player_team(
        self,
        frame: np.ndarray,
        player_bbox: BBox,
        player_id: int,
    ) -> int:
        """
        Return the team ID for *player_id*, using the in-memory cache.

        Parameters
        ----------
        frame : np.ndarray
            Current video frame.
        player_bbox : BBox
            Bounding box of the player in *frame*.
        player_id : int
            ByteTrack assigned player identifier.

        Returns
        -------
        int
            1 or 2.
        """
        if player_id in self.team_id_map:
            return self.team_id_map[player_id]

        team_id = self._classify_player_crop(frame, player_bbox)
        self.team_id_map[player_id] = team_id
        return team_id

    # ------------------------------------------------------------------
    # Full-video assignment
    # ------------------------------------------------------------------

    def classify_players_across_frames(
        self,
        video_frames: List[np.ndarray],
        player_tracks: List[Dict[int, Dict]],
        use_cache: bool = False,
        cache_path: Optional[str] = None,
    ) -> List[Dict[int, int]]:
        """
        Return per-frame team assignments for all tracked players.

        Parameters
        ----------
        video_frames : List[np.ndarray]
            All video frames (must align with *player_tracks* indices).
        player_tracks : List[Dict[int, Dict]]
            Per-frame player tracks from ``PlayerTracker.get_tracks()``.
        use_cache : bool
            Load from pickle cache if available.
        cache_path : str or None
            Path to the ``.pkl`` cache file.

        Returns
        -------
        List[Dict[int, int]]
            One dict per frame mapping player_id → team_id (1 or 2).
        """
        cached = load_cache(use_cache, cache_path)
        if cached is not None and len(cached) == len(video_frames):
            logger.info(
                "TeamClassifier: loaded assignments for %d frames from cache",
                len(cached),
            )
            return cached

        self._load_model()
        logger.info(
            "TeamClassifier: classifying players across %d frames…",
            len(video_frames),
        )

        assignments: List[Dict[int, int]] = []

        for frame_num, (frame, track) in enumerate(
            zip(video_frames, player_tracks)
        ):
            # Periodically reset the per-player cache to handle substitutions
            if frame_num % self.reset_interval == 0:
                self.team_id_map = {}

            frame_assignment: Dict[int, int] = {}
            for player_id, track_data in track.items():
                team_id = self.get_player_team(
                    frame, track_data["bbox"], player_id
                )
                frame_assignment[player_id] = team_id

            assignments.append(frame_assignment)

            if frame_num % 100 == 0:
                logger.info(
                    "TeamClassifier: frame %d / %d", frame_num, len(video_frames)
                )

        save_cache(cache_path, assignments)
        logger.info("TeamClassifier: completed team assignment for all frames")
        return assignments
