"""
Match statistics engine.

Aggregates per-frame raw data into human-readable match statistics:
  - Ball possession percentages
  - Pass completion counts per team
  - Interception counts per team
  - Per-player motion statistics (distance, top speed, average speed)
  - Team-level rolling possession trends (for time-series charts)

All functions are pure (no side effects) — they take raw lists/dicts and
return typed dataclass instances or DataFrames.

Design Notes
------------
This module intentionally has *zero* dependency on OpenCV, YOLO, or any
other heavy library.  This makes it trivial to unit-test independently of
the full pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

NO_POSSESSION = -1
NO_EVENT = -1


# ---------------------------------------------------------------------------
# Data classes for structured statistics output
# ---------------------------------------------------------------------------

@dataclass
class PossessionStats:
    """Ball possession breakdown for both teams."""
    total_frames: int
    team1_frames: int
    team2_frames: int
    contested_frames: int   # ball loose / mid-air

    @property
    def team1_pct(self) -> float:
        """Percentage of total frames where Team 1 has possession."""
        if self.total_frames == 0:
            return 0.0
        return round(100.0 * self.team1_frames / self.total_frames, 1)

    @property
    def team2_pct(self) -> float:
        """Percentage of total frames where Team 2 has possession."""
        if self.total_frames == 0:
            return 0.0
        return round(100.0 * self.team2_frames / self.total_frames, 1)

    @property
    def contested_pct(self) -> float:
        """Percentage of frames where neither team has possession."""
        if self.total_frames == 0:
            return 0.0
        return round(100.0 * self.contested_frames / self.total_frames, 1)


@dataclass
class EventStats:
    """Pass and interception counts."""
    team1_passes: int = 0
    team2_passes: int = 0
    team1_interceptions: int = 0
    team2_interceptions: int = 0

    @property
    def total_passes(self) -> int:
        return self.team1_passes + self.team2_passes

    @property
    def total_interceptions(self) -> int:
        return self.team1_interceptions + self.team2_interceptions


@dataclass
class PlayerMotionStats:
    """Per-player motion metrics over the entire clip."""
    player_id: int
    team_id: int
    total_distance_m: float        # total ground distance in metres
    top_speed_kmh: float           # peak instantaneous speed
    avg_speed_kmh: float           # mean speed (over frames with movement)
    possession_frames: int = 0     # frames with confirmed ball possession

    @property
    def possession_seconds(self) -> float:
        """Approximate possession time at 24 fps."""
        return round(self.possession_frames / 24.0, 1)


@dataclass
class MatchStatistics:
    """
    Aggregated statistics for the entire video clip.

    This is the single object passed to the report generator.
    """
    possession: PossessionStats
    events: EventStats
    player_stats: Dict[int, PlayerMotionStats] = field(default_factory=dict)
    team1_possession_trend: List[float] = field(default_factory=list)
    team2_possession_trend: List[float] = field(default_factory=list)
    fps: int = 24

    @property
    def duration_seconds(self) -> float:
        return round(self.possession.total_frames / self.fps, 1)


# ---------------------------------------------------------------------------
# Computation functions
# ---------------------------------------------------------------------------

def compute_possession_stats(
    possession: List[int],
    team_assignments: List[Dict[int, int]],
) -> PossessionStats:
    """
    Aggregate ball possession into team-level percentages.

    Parameters
    ----------
    possession : List[int]
        Per-frame player_id with possession (-1 = no one).
    team_assignments : List[Dict[int, int]]
        Per-frame mapping of player_id → team_id.

    Returns
    -------
    PossessionStats

    Time Complexity: O(N)
    """
    team1 = team2 = contested = 0

    for frame_idx, player_id in enumerate(possession):
        if player_id == NO_POSSESSION:
            contested += 1
        else:
            team_id = team_assignments[frame_idx].get(player_id, -1)
            if team_id == 1:
                team1 += 1
            elif team_id == 2:
                team2 += 1
            else:
                contested += 1

    return PossessionStats(
        total_frames=len(possession),
        team1_frames=team1,
        team2_frames=team2,
        contested_frames=contested,
    )


def compute_event_stats(
    passes: List[int],
    interceptions: List[int],
) -> EventStats:
    """
    Count passes and interceptions per team.

    Parameters
    ----------
    passes : List[int]
        Per-frame pass indicator (1, 2, or NO_EVENT).
    interceptions : List[int]
        Per-frame interception indicator (1, 2, or NO_EVENT).

    Returns
    -------
    EventStats
    """
    return EventStats(
        team1_passes=passes.count(1),
        team2_passes=passes.count(2),
        team1_interceptions=interceptions.count(1),
        team2_interceptions=interceptions.count(2),
    )


def compute_player_motion_stats(
    player_distances: List[Dict[int, float]],
    player_speeds: List[Dict[int, float]],
    possession: List[int],
    team_assignments: List[Dict[int, int]],
) -> Dict[int, PlayerMotionStats]:
    """
    Build per-player motion statistics from frame-level distance and speed data.

    Parameters
    ----------
    player_distances : List[Dict[int, float]]
        Per-frame cumulative distance in metres per player.
    player_speeds : List[Dict[int, float]]
        Per-frame speed in km/h per player.
    possession : List[int]
        Per-frame player_id with possession.
    team_assignments : List[Dict[int, int]]
        Per-frame player_id → team_id mapping.

    Returns
    -------
    Dict[int, PlayerMotionStats]
        Maps player_id → PlayerMotionStats.

    Algorithm
    ---------
    - Total distance: taken from the *last frame* in which a player appears
      (cumulative distances are already accumulated by MotionAnalyzer).
    - Top speed: max across all per-frame speed readings for the player.
    - Average speed: mean of non-zero speed readings.
    - Possession frames: count of frames where possession == player_id.

    Time Complexity: O(N × P) — N frames, P players
    """
    all_player_ids: set[int] = set()
    for frame_speeds in player_speeds:
        all_player_ids.update(frame_speeds.keys())

    # Aggregate per-player data
    max_distances: Dict[int, float] = {}
    all_speed_readings: Dict[int, List[float]] = {pid: [] for pid in all_player_ids}

    for frame_idx, frame_speeds in enumerate(player_speeds):
        for pid, spd in frame_speeds.items():
            all_speed_readings[pid].append(spd)

    for frame_distances in player_distances:
        for pid, dist in frame_distances.items():
            max_distances[pid] = max(max_distances.get(pid, 0.0), dist)

    # Possession counts
    possession_counts: Dict[int, int] = {}
    for frame_idx, player_id in enumerate(possession):
        if player_id != NO_POSSESSION:
            possession_counts[player_id] = possession_counts.get(player_id, 0) + 1

    # Team lookup (use last seen assignment)
    team_lookup: Dict[int, int] = {}
    for frame_assignments in team_assignments:
        team_lookup.update(frame_assignments)

    stats: Dict[int, PlayerMotionStats] = {}
    for player_id in all_player_ids:
        speeds = [s for s in all_speed_readings[player_id] if s > 0]
        stats[player_id] = PlayerMotionStats(
            player_id=player_id,
            team_id=team_lookup.get(player_id, -1),
            total_distance_m=round(max_distances.get(player_id, 0.0), 2),
            top_speed_kmh=round(max(speeds) if speeds else 0.0, 2),
            avg_speed_kmh=round(float(np.mean(speeds)) if speeds else 0.0, 2),
            possession_frames=possession_counts.get(player_id, 0),
        )

    return stats


def compute_possession_trend(
    possession: List[int],
    team_assignments: List[Dict[int, int]],
    window_frames: int = 150,
) -> Tuple[List[float], List[float]]:
    """
    Compute rolling possession percentage for both teams over time.

    This is used to generate time-series trend charts in the HTML report,
    showing which team dominated at different stages of the game.

    Parameters
    ----------
    possession : List[int]
        Per-frame possession data.
    team_assignments : List[Dict[int, int]]
        Per-frame team assignments.
    window_frames : int
        Rolling window size in frames.  Default 150 frames ≈ 6.25 s at 24 fps.

    Returns
    -------
    Tuple[List[float], List[float]]
        (team1_trend, team2_trend) — rolling possession % per frame.

    Algorithm
    ---------
    Uses pandas rolling mean on binary indicator arrays.
    Time Complexity: O(N) with pandas vectorised operations.
    """
    n = len(possession)
    team1_indicator = np.zeros(n, dtype=float)
    team2_indicator = np.zeros(n, dtype=float)

    for i, player_id in enumerate(possession):
        if player_id != NO_POSSESSION:
            team_id = team_assignments[i].get(player_id, -1)
            if team_id == 1:
                team1_indicator[i] = 1.0
            elif team_id == 2:
                team2_indicator[i] = 1.0

    s1 = pd.Series(team1_indicator)
    s2 = pd.Series(team2_indicator)

    trend1 = (s1.rolling(window=window_frames, min_periods=1).mean() * 100).tolist()
    trend2 = (s2.rolling(window=window_frames, min_periods=1).mean() * 100).tolist()

    return trend1, trend2


def build_match_statistics(
    possession: List[int],
    team_assignments: List[Dict[int, int]],
    passes: List[int],
    interceptions: List[int],
    player_distances: List[Dict[int, float]],
    player_speeds: List[Dict[int, float]],
    fps: int = 24,
) -> MatchStatistics:
    """
    Convenience function that computes all statistics and returns a single
    ``MatchStatistics`` object ready for reporting.

    Parameters
    ----------
    (see individual functions above for parameter documentation)

    Returns
    -------
    MatchStatistics
    """
    logger.info("Computing match statistics…")

    poss_stats = compute_possession_stats(possession, team_assignments)
    event_stats = compute_event_stats(passes, interceptions)
    player_stats = compute_player_motion_stats(
        player_distances, player_speeds, possession, team_assignments
    )
    trend1, trend2 = compute_possession_trend(possession, team_assignments)

    match_stats = MatchStatistics(
        possession=poss_stats,
        events=event_stats,
        player_stats=player_stats,
        team1_possession_trend=trend1,
        team2_possession_trend=trend2,
        fps=fps,
    )

    logger.info(
        "Match statistics: duration=%.1fs, Team1 poss=%.1f%%, "
        "Team2 poss=%.1f%%, passes=%d, interceptions=%d",
        match_stats.duration_seconds,
        poss_stats.team1_pct,
        poss_stats.team2_pct,
        event_stats.total_passes,
        event_stats.total_interceptions,
    )
    return match_stats
