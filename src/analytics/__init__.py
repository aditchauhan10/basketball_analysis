"""Public API for the analytics package."""
from .ball_acquisition import BallPossessionDetector, NO_POSSESSION
from .event_detector import EventDetector, NO_EVENT
from .statistics import (
    MatchStatistics,
    PossessionStats,
    EventStats,
    PlayerMotionStats,
    build_match_statistics,
    compute_possession_stats,
    compute_event_stats,
    compute_player_motion_stats,
    compute_possession_trend,
)
from .player_comparison import (
    build_player_comparison_table,
    get_top_performers,
    summarise_team_performance,
)

__all__ = [
    "BallPossessionDetector",
    "NO_POSSESSION",
    "EventDetector",
    "NO_EVENT",
    "MatchStatistics",
    "PossessionStats",
    "EventStats",
    "PlayerMotionStats",
    "build_match_statistics",
    "compute_possession_stats",
    "compute_event_stats",
    "compute_player_motion_stats",
    "compute_possession_trend",
    "build_player_comparison_table",
    "get_top_performers",
    "summarise_team_performance",
]
