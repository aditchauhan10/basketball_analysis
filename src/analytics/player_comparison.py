"""
Player comparison and leaderboard analytics.

Provides functions to compare individual players side-by-side and to
identify top performers across key metrics.

Use Cases
---------
- Identify which player covered the most ground (effort / conditioning)
- Find the fastest player (explosive speed / transition game)
- Rank players by possession time (ball dominance / playmaking role)
- Generate a comparison table for any arbitrary subset of players

All functions accept the ``Dict[int, PlayerMotionStats]`` output from
``statistics.compute_player_motion_stats()``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.analytics.statistics import PlayerMotionStats
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Metrics available for comparison / ranking
AVAILABLE_METRICS = [
    "total_distance_m",
    "top_speed_kmh",
    "avg_speed_kmh",
    "possession_frames",
]


def build_player_comparison_table(
    player_stats: Dict[int, PlayerMotionStats],
    player_ids: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Build a side-by-side comparison DataFrame for selected players.

    Parameters
    ----------
    player_stats : Dict[int, PlayerMotionStats]
        All player statistics from ``compute_player_motion_stats()``.
    player_ids : List[int] or None
        Specific player IDs to include.  If None, all players are included.

    Returns
    -------
    pd.DataFrame
        Rows = players, columns = metrics.
        Sorted by total_distance_m descending so the hardest workers appear
        first.

    Example Output
    --------------
    | player_id | team | distance_m | top_speed | avg_speed | possession_s |
    |-----------|------|------------|-----------|-----------|--------------|
    |     7     |  1   |   312.4    |   28.1    |   12.3    |     18.2     |
    |    12     |  2   |   298.7    |   31.5    |   11.8    |      9.4     |
    """
    target_ids = player_ids or list(player_stats.keys())

    rows = []
    for pid in target_ids:
        if pid not in player_stats:
            logger.warning("Player %d not found in stats — skipping", pid)
            continue
        s = player_stats[pid]
        rows.append({
            "player_id": s.player_id,
            "team": s.team_id,
            "distance_m": s.total_distance_m,
            "top_speed_kmh": s.top_speed_kmh,
            "avg_speed_kmh": s.avg_speed_kmh,
            "possession_s": s.possession_seconds,
        })

    df = pd.DataFrame(rows).sort_values("distance_m", ascending=False)
    df = df.reset_index(drop=True)
    return df


def get_top_performers(
    player_stats: Dict[int, PlayerMotionStats],
    metric: str = "total_distance_m",
    n: int = 3,
    team_id: Optional[int] = None,
) -> List[Tuple[int, float]]:
    """
    Return the top-N players ranked by *metric*.

    Parameters
    ----------
    player_stats : Dict[int, PlayerMotionStats]
        All player statistics.
    metric : str
        One of: ``'total_distance_m'``, ``'top_speed_kmh'``,
        ``'avg_speed_kmh'``, ``'possession_frames'``.
    n : int
        Number of top players to return.
    team_id : int or None
        Filter to a single team (1 or 2).  None = all players.

    Returns
    -------
    List[Tuple[int, float]]
        List of (player_id, metric_value) sorted descending.

    Raises
    ------
    ValueError
        If *metric* is not one of the available metrics.
    """
    if metric not in AVAILABLE_METRICS:
        raise ValueError(
            f"Unknown metric {metric!r}.  Choose from: {AVAILABLE_METRICS}"
        )

    candidates = [
        s for s in player_stats.values()
        if team_id is None or s.team_id == team_id
    ]

    ranked = sorted(
        candidates,
        key=lambda s: getattr(s, metric),
        reverse=True,
    )[:n]

    return [(s.player_id, getattr(s, metric)) for s in ranked]


def summarise_team_performance(
    player_stats: Dict[int, PlayerMotionStats],
    team_id: int,
) -> Dict[str, Any]:
    """
    Aggregate individual player stats into team-level summary metrics.

    Parameters
    ----------
    player_stats : Dict[int, PlayerMotionStats]
        All player statistics.
    team_id : int
        Team to summarise (1 or 2).

    Returns
    -------
    Dict[str, Any]
        Keys:
        - ``player_count`` : number of tracked players on the team
        - ``total_distance_m`` : combined distance run by all players
        - ``avg_distance_m`` : average distance per player
        - ``team_top_speed_kmh`` : fastest player on the team
        - ``avg_possession_s`` : average possession time per player
    """
    team_players = [s for s in player_stats.values() if s.team_id == team_id]

    if not team_players:
        logger.warning("No players found for team %d", team_id)
        return {}

    distances = [p.total_distance_m for p in team_players]
    speeds = [p.top_speed_kmh for p in team_players]
    poss_times = [p.possession_seconds for p in team_players]

    return {
        "player_count": len(team_players),
        "total_distance_m": round(sum(distances), 2),
        "avg_distance_m": round(sum(distances) / len(distances), 2),
        "team_top_speed_kmh": round(max(speeds), 2),
        "avg_possession_s": round(sum(poss_times) / len(poss_times), 2),
    }
