"""
Player position heatmap generator.

Uses 2-D Gaussian Kernel Density Estimation (KDE) to visualise where
each player (or team) spent the most time on the court.

Why Gaussian KDE?
-----------------
Raw position counts create a discrete histogram that looks blocky and is
sensitive to bin boundaries.  Gaussian KDE smooths each observed position
with a Gaussian kernel (σ = bandwidth), giving a continuous density
estimate that reveals spatial patterns intuitively:
  - Bright regions → player spent a lot of time there
  - Dark regions   → rarely visited areas

The output is a colour-mapped image (matplotlib 'hot' colormap by default)
that can be overlaid on the court diagram.

Algorithm
---------
For N observed positions {(x_i, y_i)}:
  1. Create a 2-D grid of size canvas_height × canvas_width.
  2. For each grid cell (r, c), sum:
         Σ_i  exp(−((c−x_i)² + (r−y_i)²) / (2σ²))
  3. Normalise to [0, 1].
  4. Apply colourmap.

We use scipy.stats.gaussian_kde for an efficient vectorised implementation.

Time Complexity  : O(N × H × W) — N positions, H×W canvas
Space Complexity : O(H × W)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)

try:
    from scipy.stats import gaussian_kde
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False
    logger.warning(
        "scipy not installed — heatmaps will use histogram fallback. "
        "Install with: pip install scipy"
    )


class HeatmapGenerator:
    """
    Generates 2-D Gaussian KDE heatmaps of player positions.

    Parameters
    ----------
    canvas_width : int
        Width of the tactical canvas (pixels).
    canvas_height : int
        Height of the tactical canvas (pixels).
    court_image_path : str or None
        Optional path to the court diagram PNG for the background.
    output_dir : str
        Directory where heatmap PNGs are saved.
    colourmap : int
        OpenCV colourmap constant (default COLORMAP_HOT).
    """

    def __init__(
        self,
        canvas_width: int = 300,
        canvas_height: int = 161,
        court_image_path: Optional[str] = None,
        output_dir: str = "reports/heatmaps",
        colourmap: int = cv2.COLORMAP_HOT,
    ) -> None:
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.court_image_path = court_image_path
        self.output_dir = output_dir
        self.colourmap = colourmap
        self._court_img: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Core density computation
    # ------------------------------------------------------------------

    def _compute_density(self, positions: List[Tuple[float, float]]) -> np.ndarray:
        """
        Compute a 2-D density map from a list of (x, y) positions.

        Parameters
        ----------
        positions : List[Tuple[float, float]]
            Tactical-canvas positions to analyse.

        Returns
        -------
        np.ndarray
            Normalised density map of shape (canvas_height, canvas_width),
            dtype float32, values in [0, 1].
        """
        if len(positions) < 2:
            return np.zeros((self.canvas_height, self.canvas_width), dtype=np.float32)

        xs = np.array([p[0] for p in positions])
        ys = np.array([p[1] for p in positions])

        if _SCIPY_AVAILABLE:
            xy = np.vstack([xs, ys])
            kde = gaussian_kde(xy, bw_method="silverman")

            xx, yy = np.meshgrid(
                np.linspace(0, self.canvas_width, self.canvas_width),
                np.linspace(0, self.canvas_height, self.canvas_height),
            )
            grid_pts = np.vstack([xx.ravel(), yy.ravel()])
            density = kde(grid_pts).reshape(self.canvas_height, self.canvas_width)
        else:
            # Fallback: 2-D histogram
            density, _, _ = np.histogram2d(
                xs, ys,
                bins=(self.canvas_width, self.canvas_height),
                range=[[0, self.canvas_width], [0, self.canvas_height]],
            )
            density = density.T

        # Normalise to [0, 1]
        if density.max() > 0:
            density = (density - density.min()) / (density.max() - density.min())
        return density.astype(np.float32)

    def _density_to_image(self, density: np.ndarray) -> np.ndarray:
        """Convert a normalised density map to a colour-mapped BGR image."""
        uint8_map = (density * 255).astype(np.uint8)
        return cv2.applyColorMap(uint8_map, self.colourmap)

    def _load_court(self) -> Optional[np.ndarray]:
        if self._court_img is not None:
            return self._court_img
        if self.court_image_path and os.path.exists(self.court_image_path):
            img = cv2.imread(self.court_image_path)
            self._court_img = cv2.resize(img, (self.canvas_width, self.canvas_height))
        return self._court_img

    def _overlay_on_court(
        self, heatmap_img: np.ndarray, alpha: float = 0.6
    ) -> np.ndarray:
        """Blend the heatmap over the court diagram."""
        court = self._load_court()
        if court is None:
            return heatmap_img
        return cv2.addWeighted(heatmap_img, alpha, court, 1 - alpha, 0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_player_heatmap(
        self,
        tactical_positions: List[Dict[int, List[float]]],
        player_id: int,
        save: bool = True,
    ) -> np.ndarray:
        """
        Generate and optionally save a heatmap for a single player.

        Parameters
        ----------
        tactical_positions : List[Dict[int, List[float]]]
            Per-frame tactical positions from TacticalViewTransformer.
        player_id : int
            Target player ID.
        save : bool
            If True, save PNG to ``output_dir/player_{player_id}_heatmap.png``.

        Returns
        -------
        np.ndarray
            BGR heatmap image of shape (canvas_height, canvas_width, 3).
        """
        positions = [
            (pos[0], pos[1])
            for frame in tactical_positions
            if player_id in frame
            for pos in [frame[player_id]]
        ]

        logger.info(
            "Generating heatmap for player %d (%d position samples)",
            player_id, len(positions),
        )

        density = self._compute_density(positions)
        heatmap_img = self._density_to_image(density)
        result = self._overlay_on_court(heatmap_img)

        if save:
            path = os.path.join(self.output_dir, f"player_{player_id}_heatmap.png")
            os.makedirs(self.output_dir, exist_ok=True)
            cv2.imwrite(path, result)
            logger.info("Player heatmap saved: %s", path)

        return result

    def generate_team_heatmap(
        self,
        tactical_positions: List[Dict[int, List[float]]],
        team_assignments: List[Dict[int, int]],
        team_id: int,
        save: bool = True,
    ) -> np.ndarray:
        """
        Generate and optionally save a combined heatmap for an entire team.

        Aggregates all position samples from all players on the team.

        Parameters
        ----------
        tactical_positions : List[Dict[int, List[float]]]
            Per-frame tactical positions.
        team_assignments : List[Dict[int, int]]
            Per-frame player_id → team_id mapping.
        team_id : int
            Team to visualise (1 or 2).
        save : bool
            Save to ``output_dir/team_{team_id}_heatmap.png`` if True.

        Returns
        -------
        np.ndarray
            BGR heatmap image.
        """
        positions: List[Tuple[float, float]] = []
        for frame_idx, frame_positions in enumerate(tactical_positions):
            team_frame = team_assignments[frame_idx] if frame_idx < len(team_assignments) else {}
            for pid, pos in frame_positions.items():
                if team_frame.get(pid) == team_id:
                    positions.append((pos[0], pos[1]))

        logger.info(
            "Generating team %d heatmap (%d position samples)",
            team_id, len(positions),
        )

        density = self._compute_density(positions)
        heatmap_img = self._density_to_image(density)
        result = self._overlay_on_court(heatmap_img)

        if save:
            path = os.path.join(self.output_dir, f"team_{team_id}_heatmap.png")
            os.makedirs(self.output_dir, exist_ok=True)
            cv2.imwrite(path, result)
            logger.info("Team %d heatmap saved: %s", team_id, path)

        return result

    def generate_all_heatmaps(
        self,
        tactical_positions: List[Dict[int, List[float]]],
        team_assignments: List[Dict[int, int]],
    ) -> None:
        """
        Generate team heatmaps for both teams.

        Parameters
        ----------
        tactical_positions : List[Dict]
            Per-frame tactical positions.
        team_assignments : List[Dict]
            Per-frame team assignments.
        """
        for team_id in (1, 2):
            self.generate_team_heatmap(tactical_positions, team_assignments, team_id)
        logger.info("All heatmaps generated in: %s", self.output_dir)
