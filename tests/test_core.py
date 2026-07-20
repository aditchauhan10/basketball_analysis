"""
Unit tests for the basketball analysis system.

These tests cover pure-Python logic and do NOT require model weights,
video files, or GPU resources.  They run in < 5 seconds on any machine.

Run with:
    python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.utils.geometry import (
    get_bbox_center,
    get_bbox_width,
    get_bbox_height,
    get_bbox_area,
    get_foot_position,
    euclidean_distance,
    compute_iou,
    compute_ball_containment_ratio,
)
from src.analytics.event_detector import EventDetector, NO_EVENT
from src.analytics.statistics import (
    compute_possession_stats,
    compute_event_stats,
    compute_player_motion_stats,
    compute_possession_trend,
    PossessionStats,
    EventStats,
)
from src.analytics.player_comparison import (
    build_player_comparison_table,
    get_top_performers,
    summarise_team_performance,
    AVAILABLE_METRICS,
)
from src.analytics.ball_acquisition import BallPossessionDetector, NO_POSSESSION
from configs.settings import AppConfig


# ===========================================================================
# Geometry tests
# ===========================================================================

class TestGeometry:
    def test_bbox_center(self):
        assert get_bbox_center([10, 20, 30, 40]) == (20, 30)

    def test_bbox_center_fractional(self):
        cx, cy = get_bbox_center([10.5, 20.5, 30.5, 40.5])
        assert cx == 20
        assert cy == 30

    def test_bbox_width(self):
        assert get_bbox_width([10, 20, 50, 60]) == 40

    def test_bbox_height(self):
        assert get_bbox_height([10, 20, 50, 60]) == 40

    def test_bbox_area(self):
        assert get_bbox_area([0, 0, 10, 20]) == 200.0

    def test_bbox_area_degenerate(self):
        assert get_bbox_area([10, 10, 10, 10]) == 0.0

    def test_foot_position(self):
        # foot = bottom-centre of bbox
        assert get_foot_position([10, 20, 30, 80]) == (20, 80)

    def test_euclidean_distance(self):
        # 3-4-5 right triangle
        assert abs(euclidean_distance((0, 0), (3, 4)) - 5.0) < 1e-9

    def test_euclidean_distance_same_point(self):
        assert euclidean_distance((5, 7), (5, 7)) == 0.0

    def test_iou_identical_boxes(self):
        box = [0, 0, 10, 10]
        assert abs(compute_iou(box, box) - 1.0) < 1e-9

    def test_iou_no_overlap(self):
        assert compute_iou([0, 0, 5, 5], [10, 10, 20, 20]) == 0.0

    def test_iou_partial_overlap(self):
        # Two 10×10 boxes overlapping 5×10 = 50 px²
        # Union = 100 + 100 - 50 = 150 px²
        iou = compute_iou([0, 0, 10, 10], [5, 0, 15, 10])
        assert abs(iou - 50 / 150) < 1e-6

    def test_ball_containment_full(self):
        # Ball entirely inside player
        assert abs(compute_ball_containment_ratio(
            [0, 0, 100, 100], [10, 10, 20, 20]
        ) - 1.0) < 1e-9

    def test_ball_containment_none(self):
        assert compute_ball_containment_ratio(
            [0, 0, 10, 10], [50, 50, 60, 60]
        ) == 0.0

    def test_ball_containment_zero_area(self):
        assert compute_ball_containment_ratio(
            [0, 0, 10, 10], [5, 5, 5, 5]
        ) == 0.0


# ===========================================================================
# Event detector tests
# ===========================================================================

class TestEventDetector:
    def _make_assignments(self, n, team_map):
        """Create per-frame team assignments from a simple dict."""
        return [team_map.copy() for _ in range(n)]

    def test_detect_passes_same_team(self):
        # Player 1 → Player 2, both on Team 1
        possession = [-1, 1, 1, 1, 2, 2, 2, 2]
        assignments = self._make_assignments(8, {1: 1, 2: 1})
        detector = EventDetector()
        passes = detector.detect_passes(possession, assignments)
        # Pass should be on the frame where possession changes to player 2
        assert passes[4] == 1

    def test_detect_interceptions_different_teams(self):
        # Player 1 (Team 1) → Player 2 (Team 2)
        possession = [-1, 1, 1, 1, 2, 2, 2]
        assignments = self._make_assignments(7, {1: 1, 2: 2})
        detector = EventDetector()
        interceptions = detector.detect_interceptions(possession, assignments)
        assert interceptions[4] == 2   # Team 2 gains possession

    def test_no_event_no_possession_change(self):
        possession = [1, 1, 1, 1]
        assignments = self._make_assignments(4, {1: 1})
        detector = EventDetector()
        passes = detector.detect_passes(possession, assignments)
        assert all(p == NO_EVENT for p in passes)

    def test_no_event_all_no_possession(self):
        possession = [-1, -1, -1]
        assignments = self._make_assignments(3, {})
        detector = EventDetector()
        passes = detector.detect_passes(possession, assignments)
        assert all(p == NO_EVENT for p in passes)


# ===========================================================================
# Statistics tests
# ===========================================================================

class TestStatistics:
    def test_possession_stats_basic(self):
        possession = [1, 1, 2, 2, -1]
        assignments = [{1: 1}, {1: 1}, {2: 2}, {2: 2}, {}]
        stats = compute_possession_stats(possession, assignments)

        assert stats.team1_frames == 2
        assert stats.team2_frames == 2
        assert stats.contested_frames == 1
        assert stats.total_frames == 5
        assert stats.team1_pct == 40.0
        assert stats.team2_pct == 40.0

    def test_possession_stats_empty(self):
        stats = compute_possession_stats([], [])
        assert stats.total_frames == 0
        assert stats.team1_pct == 0.0

    def test_event_stats_counts(self):
        passes = [-1, 1, -1, 2, 1]
        interceptions = [-1, -1, 2, -1, -1]
        stats = compute_event_stats(passes, interceptions)

        assert stats.team1_passes == 2
        assert stats.team2_passes == 1
        assert stats.team1_interceptions == 0
        assert stats.team2_interceptions == 1
        assert stats.total_passes == 3
        assert stats.total_interceptions == 1

    def test_possession_trend_length(self):
        possession = [1] * 50 + [2] * 50
        assignments = [{1: 1}] * 50 + [{2: 2}] * 50
        t1, t2 = compute_possession_trend(possession, assignments, window_frames=10)
        assert len(t1) == 100
        assert len(t2) == 100

    def test_possession_trend_dominance(self):
        # 100 frames all Team 1 → trend should be ~100% for T1
        possession = [1] * 100
        assignments = [{1: 1}] * 100
        t1, t2 = compute_possession_trend(possession, assignments, window_frames=10)
        assert t1[-1] > 90.0
        assert t2[-1] < 10.0


# ===========================================================================
# Player comparison tests
# ===========================================================================

class TestPlayerComparison:
    def _make_stats(self):
        from src.analytics.statistics import PlayerMotionStats
        return {
            7:  PlayerMotionStats(7,  team_id=1, total_distance_m=312.0, top_speed_kmh=28.1, avg_speed_kmh=12.3, possession_frames=100),
            12: PlayerMotionStats(12, team_id=2, total_distance_m=298.0, top_speed_kmh=31.5, avg_speed_kmh=11.8, possession_frames=50),
            5:  PlayerMotionStats(5,  team_id=1, total_distance_m=180.0, top_speed_kmh=24.0, avg_speed_kmh=9.5,  possession_frames=20),
        }

    def test_comparison_table_sorted_by_distance(self):
        stats = self._make_stats()
        df = build_player_comparison_table(stats)
        assert df.iloc[0]["player_id"] == 7   # highest distance first

    def test_comparison_table_all_players_included(self):
        stats = self._make_stats()
        df = build_player_comparison_table(stats)
        assert len(df) == 3

    def test_top_performers_by_speed(self):
        stats = self._make_stats()
        top = get_top_performers(stats, metric="top_speed_kmh", n=1)
        assert top[0][0] == 12  # player 12 has highest top speed

    def test_top_performers_by_team(self):
        stats = self._make_stats()
        top = get_top_performers(stats, metric="total_distance_m", n=2, team_id=1)
        player_ids = [pid for pid, _ in top]
        assert 12 not in player_ids  # player 12 is Team 2

    def test_invalid_metric_raises(self):
        stats = self._make_stats()
        with pytest.raises(ValueError):
            get_top_performers(stats, metric="goals_scored")

    def test_team_summary(self):
        stats = self._make_stats()
        summary = summarise_team_performance(stats, team_id=1)
        assert summary["player_count"] == 2
        assert abs(summary["total_distance_m"] - 492.0) < 0.1

    def test_empty_team_summary(self):
        stats = self._make_stats()
        summary = summarise_team_performance(stats, team_id=99)
        assert summary == {}


# ===========================================================================
# Config tests
# ===========================================================================

class TestAppConfig:
    def test_defaults_are_sane(self):
        cfg = AppConfig()
        assert cfg.fps == 24
        assert 0 < cfg.detection_confidence <= 1.0
        assert cfg.min_possession_frames > 0
        assert cfg.tactical_court_width > 0
        assert cfg.tactical_court_height > 0

    def test_custom_config(self):
        cfg = AppConfig(fps=30, detection_confidence=0.7)
        assert cfg.fps == 30
        assert cfg.detection_confidence == 0.7

    def test_pixel_meter_correction_named(self):
        cfg = AppConfig()
        # The correction factor must be positive and ≤ 1.0
        assert 0 < cfg.pixel_meter_correction <= 1.0


# ===========================================================================
# BallPossessionDetector tests (no model required)
# ===========================================================================

class TestBallPossessionDetector:
    def _make_player_tracks(self, player_id: int, n_frames: int):
        """Fake player tracks with a large bbox."""
        return [{player_id: {"bbox": [100, 100, 200, 300]}} for _ in range(n_frames)]

    def _make_ball_tracks(self, at_player: bool, n_frames: int):
        """Fake ball tracks positioned inside or far from player bbox."""
        if at_player:
            # Ball inside player bbox [100,100,200,300] → containment = 1.0
            bbox = [140, 140, 160, 160]
        else:
            # Ball far away
            bbox = [500, 500, 510, 510]
        return [{1: {"bbox": bbox}} for _ in range(n_frames)]

    def test_no_possession_when_ball_far(self):
        detector = BallPossessionDetector(
            possession_threshold_px=5,   # very tight threshold
            min_possession_frames=1,
        )
        player_tracks = self._make_player_tracks(7, 5)
        ball_tracks = self._make_ball_tracks(at_player=False, n_frames=5)
        result = detector.detect_possession(player_tracks, ball_tracks)
        assert all(p == NO_POSSESSION for p in result)

    def test_possession_detected_when_ball_inside(self):
        detector = BallPossessionDetector(
            containment_threshold=0.8,
            min_possession_frames=3,
        )
        player_tracks = self._make_player_tracks(7, 10)
        ball_tracks = self._make_ball_tracks(at_player=True, n_frames=10)
        result = detector.detect_possession(player_tracks, ball_tracks)
        # After min_possession_frames, player 7 should have possession
        assert any(p == 7 for p in result)
