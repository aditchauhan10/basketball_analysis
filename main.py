"""
Basketball Analysis System — Entry Point

Orchestrates the full video analysis pipeline:

  1. Read video frames from disk
  2. Run player and ball tracking (YOLO + ByteTrack)
  3. Detect court keypoints and assign players to teams
  4. Detect ball possession with temporal smoothing
  5. Classify passes and interceptions
  6. Project player positions onto a tactical (bird's-eye) canvas
  7. Compute per-player distance and speed
  8. Compute match-level statistics (possession %, leaderboards, trends)
  9. Annotate frames with the full stats HUD
  10. Save the annotated output video
  11. Generate player position heatmaps
  12. Export an HTML match summary report

Usage
-----
    python main.py path/to/video.avi [options]

For full option list:
    python main.py --help

Examples
--------
    # Basic run (uses cached stubs if available)
    python main.py data/input/game_clip.avi

    # Override team jersey descriptions
    python main.py data/input/game_clip.avi \\
        --team1 "red jersey" --team2 "white jersey"

    # Force re-run (ignore cached stubs) with verbose logging
    python main.py data/input/game_clip.avi --no-stubs --verbose

    # Custom output path and skip report generation
    python main.py data/input/game_clip.avi \\
        --output data/output/annotated.avi --no-report
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

# ---------------------------------------------------------------------------
# Add project root to sys.path so `src` and `configs` are importable when
# this script is run directly (python main.py) rather than as a module.
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs import AppConfig, set_config
from src.utils import setup_logging, get_logger
from src.utils.video_io import read_video, save_video
from src.tracking import PlayerTracker, BallTracker
from src.detection import CourtKeypointDetector, TeamClassifier
from src.analytics import BallPossessionDetector, EventDetector, build_match_statistics
from src.processing import TacticalViewTransformer, MotionAnalyzer
from src.visualization import (
    PlayerDrawer,
    BallDrawer,
    CourtDrawer,
    StatsOverlayDrawer,
    TacticalDrawer,
    HeatmapGenerator,
)
from src.reports import ReportGenerator

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments with sensible defaults drawn from AppConfig.
    """
    cfg = AppConfig()  # defaults only — for help text

    parser = argparse.ArgumentParser(
        description=(
            "Basketball Analysis System\n"
            "Analyses basketball game footage to extract player tracking, "
            "ball possession, pass/interception events, speed, and distance metrics."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    parser.add_argument(
        "input_video",
        type=str,
        help="Path to the input basketball game video file.",
    )

    # Output
    parser.add_argument(
        "--output",
        type=str,
        default=cfg.output_video_path,
        help=f"Path for the annotated output video (default: {cfg.output_video_path})",
    )

    # Stub / cache control
    parser.add_argument(
        "--stubs",
        type=str,
        default=cfg.stubs_path,
        help=f"Directory for cached inference results (default: {cfg.stubs_path})",
    )
    parser.add_argument(
        "--no-stubs",
        action="store_true",
        default=False,
        help="Ignore existing stub caches and re-run all inference steps.",
    )

    # Team classification
    parser.add_argument(
        "--team1",
        type=str,
        default=cfg.team1_description,
        help=f'CLIP description of Team 1 jersey (default: "{cfg.team1_description}")',
    )
    parser.add_argument(
        "--team2",
        type=str,
        default=cfg.team2_description,
        help=f'CLIP description of Team 2 jersey (default: "{cfg.team2_description}")',
    )

    # Video / model parameters
    parser.add_argument(
        "--fps",
        type=int,
        default=cfg.fps,
        help=f"Output video frames-per-second (default: {cfg.fps})",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=cfg.detection_confidence,
        help=f"YOLO detection confidence threshold (default: {cfg.detection_confidence})",
    )

    # Report / heatmap
    parser.add_argument(
        "--no-report",
        action="store_true",
        default=False,
        help="Skip HTML match report generation.",
    )
    parser.add_argument(
        "--no-heatmaps",
        action="store_true",
        default=False,
        help="Skip player heatmap generation.",
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=cfg.reports_dir,
        help=f"Directory for reports and heatmaps (default: {cfg.reports_dir})",
    )

    # Logging
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging output.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Pipeline stages (each returns its output for the next stage)
# ---------------------------------------------------------------------------

def run_tracking(
    video_frames: list,
    cfg: AppConfig,
    use_stubs: bool,
) -> tuple:
    """
    Stage 1 — Object Tracking.

    Runs YOLO player detection + ByteTrack and ball detection on all frames.

    Returns
    -------
    tuple
        (player_tracks, ball_tracks)
    """
    logger.info("=== Stage 1: Object Tracking ===")

    player_tracker = PlayerTracker(
        cfg.player_detector_path,
        batch_size=cfg.batch_size,
        confidence=cfg.detection_confidence,
    )
    ball_tracker = BallTracker(
        cfg.ball_detector_path,
        batch_size=cfg.batch_size,
        confidence=cfg.detection_confidence,
    )

    player_tracks = player_tracker.get_tracks(
        video_frames,
        use_cache=use_stubs,
        cache_path=os.path.join(cfg.stubs_path, "player_tracks.pkl"),
    )
    ball_tracks = ball_tracker.get_tracks(
        video_frames,
        use_cache=use_stubs,
        cache_path=os.path.join(cfg.stubs_path, "ball_tracks.pkl"),
    )

    # Post-process ball trajectory
    ball_tracks = ball_tracker.filter_erratic_detections(ball_tracks)
    ball_tracks = ball_tracker.interpolate_positions(ball_tracks)

    logger.info(
        "Tracking complete — %d player tracks, %d ball frames",
        sum(len(f) for f in player_tracks), len(ball_tracks),
    )
    return player_tracks, ball_tracks


def run_detection(
    video_frames: list,
    player_tracks: list,
    cfg: AppConfig,
    use_stubs: bool,
) -> tuple:
    """
    Stage 2 — Court Keypoint Detection & Team Classification.

    Returns
    -------
    tuple
        (court_keypoints, team_assignments)
    """
    logger.info("=== Stage 2: Court Keypoints & Team Classification ===")

    keypoint_detector = CourtKeypointDetector(
        cfg.court_keypoint_detector_path,
        batch_size=cfg.batch_size,
        confidence=cfg.detection_confidence,
    )
    court_keypoints = keypoint_detector.get_court_keypoints(
        video_frames,
        use_cache=use_stubs,
        cache_path=os.path.join(cfg.stubs_path, "court_keypoints.pkl"),
    )

    team_classifier = TeamClassifier(
        team1_description=cfg.team1_description,
        team2_description=cfg.team2_description,
    )
    team_assignments = team_classifier.classify_players_across_frames(
        video_frames,
        player_tracks,
        use_cache=use_stubs,
        cache_path=os.path.join(cfg.stubs_path, "team_assignments.pkl"),
    )

    return court_keypoints, team_assignments


def run_analytics(
    player_tracks: list,
    ball_tracks: list,
    team_assignments: list,
    court_keypoints: list,
    cfg: AppConfig,
) -> tuple:
    """
    Stage 3 — Analytics: Possession, Events, Tactical View, Motion.

    Returns
    -------
    tuple
        (possession, passes, interceptions,
         tactical_positions, player_distances, player_speeds, match_stats)
    """
    logger.info("=== Stage 3: Analytics ===")

    # Ball possession
    possession_detector = BallPossessionDetector(
        possession_threshold_px=cfg.possession_threshold_px,
        min_possession_frames=cfg.min_possession_frames,
        containment_threshold=cfg.containment_threshold,
    )
    possession = possession_detector.detect_possession(player_tracks, ball_tracks)

    # Pass and interception events
    event_detector = EventDetector()
    passes = event_detector.detect_passes(possession, team_assignments)
    interceptions = event_detector.detect_interceptions(possession, team_assignments)

    # Tactical view transformation
    tactical_transformer = TacticalViewTransformer(
        court_image_path=cfg.court_image_path,
        canvas_width=cfg.tactical_court_width,
        canvas_height=cfg.tactical_court_height,
        court_width_m=cfg.court_width_meters,
        court_height_m=cfg.court_height_meters,
        error_tolerance=cfg.keypoint_error_tolerance,
    )
    validated_keypoints = tactical_transformer.validate_keypoints(court_keypoints)
    tactical_positions = tactical_transformer.transform_players(
        validated_keypoints, player_tracks
    )

    # Motion analysis
    motion_analyzer = MotionAnalyzer(
        canvas_width_px=cfg.tactical_court_width,
        canvas_height_px=cfg.tactical_court_height,
        court_width_m=cfg.court_width_meters,
        court_height_m=cfg.court_height_meters,
        fps=cfg.fps,
        window_frames=cfg.speed_window_frames,
        stride=cfg.speed_stride,
        pixel_meter_correction=cfg.pixel_meter_correction,
    )
    player_distances = motion_analyzer.calculate_distance(tactical_positions)
    player_speeds = motion_analyzer.calculate_speed(player_distances)

    # Aggregate match statistics
    match_stats = build_match_statistics(
        possession=possession,
        team_assignments=team_assignments,
        passes=passes,
        interceptions=interceptions,
        player_distances=player_distances,
        player_speeds=player_speeds,
        fps=cfg.fps,
    )

    return (
        possession,
        passes,
        interceptions,
        tactical_positions,
        validated_keypoints,
        tactical_transformer,
        player_distances,
        player_speeds,
        match_stats,
    )


def run_visualization(
    video_frames: list,
    player_tracks: list,
    ball_tracks: list,
    court_keypoints: list,
    team_assignments: list,
    possession: list,
    passes: list,
    interceptions: list,
    tactical_positions: list,
    tactical_transformer,
    player_distances: list,
    player_speeds: list,
    cfg: AppConfig,
) -> list:
    """
    Stage 4 — Annotation: Draw all overlays on video frames.

    Returns
    -------
    List[np.ndarray]
        Fully annotated output frames.
    """
    logger.info("=== Stage 4: Visualization ===")

    player_drawer = PlayerDrawer(
        team1_colour=cfg.team1_color,
        team2_colour=cfg.team2_color,
    )
    ball_drawer = BallDrawer()
    court_drawer = CourtDrawer()
    stats_drawer = StatsOverlayDrawer(
        team1_colour=cfg.team1_color,
        team2_colour=cfg.team2_color,
    )
    tactical_drawer = TacticalDrawer(
        court_image_path=cfg.court_image_path,
        canvas_width=cfg.tactical_court_width,
        canvas_height=cfg.tactical_court_height,
        tactical_keypoints=tactical_transformer.key_points,
        team1_colour=cfg.team1_color,
        team2_colour=cfg.team2_color,
    )

    output_frames = player_drawer.draw(
        video_frames, player_tracks, team_assignments, possession
    )
    output_frames = ball_drawer.draw(output_frames, ball_tracks)
    output_frames = court_drawer.draw(output_frames, court_keypoints)
    output_frames = stats_drawer.draw(
        output_frames,
        player_tracks,
        team_assignments,
        possession,
        passes,
        interceptions,
        player_distances,
        player_speeds,
    )
    output_frames = tactical_drawer.draw(
        output_frames, tactical_positions, team_assignments, possession
    )

    return output_frames


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Entry point — parse arguments, configure, and run the full pipeline.
    """
    args = parse_args()

    # Logging setup
    setup_logging(
        verbose=args.verbose,
        log_file=os.path.join("logs", "analysis.log"),
    )
    logger.info("Basketball Analysis System starting…")

    # Build config from CLI args
    cfg = AppConfig(
        output_video_path=args.output,
        stubs_path=args.stubs,
        fps=args.fps,
        detection_confidence=args.conf,
        team1_description=args.team1,
        team2_description=args.team2,
        generate_report=not args.no_report,
        generate_heatmaps=not args.no_heatmaps,
        reports_dir=args.reports_dir,
        verbose=args.verbose,
    )
    set_config(cfg)

    use_stubs = not args.no_stubs
    os.makedirs(cfg.stubs_path, exist_ok=True)

    start_time = time.perf_counter()

    # ------------------------------------------------------------------
    # Validate input
    # ------------------------------------------------------------------
    if not os.path.exists(args.input_video):
        logger.error("Input video not found: %s", args.input_video)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 0: Load video
    # ------------------------------------------------------------------
    logger.info("=== Stage 0: Reading Video ===")
    try:
        video_frames = read_video(args.input_video)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Failed to read video: %s", exc)
        sys.exit(1)

    if not video_frames:
        logger.error("Video contains no frames: %s", args.input_video)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 1: Tracking
    # ------------------------------------------------------------------
    try:
        player_tracks, ball_tracks = run_tracking(video_frames, cfg, use_stubs)
    except FileNotFoundError as exc:
        logger.error("Model file missing: %s", exc)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 2: Detection
    # ------------------------------------------------------------------
    try:
        court_keypoints, team_assignments = run_detection(
            video_frames, player_tracks, cfg, use_stubs
        )
    except FileNotFoundError as exc:
        logger.error("Model file missing: %s", exc)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 3: Analytics
    # ------------------------------------------------------------------
    (
        possession,
        passes,
        interceptions,
        tactical_positions,
        validated_keypoints,
        tactical_transformer,
        player_distances,
        player_speeds,
        match_stats,
    ) = run_analytics(
        player_tracks, ball_tracks, team_assignments, court_keypoints, cfg
    )

    # ------------------------------------------------------------------
    # Stage 4: Visualization
    # ------------------------------------------------------------------
    output_frames = run_visualization(
        video_frames,
        player_tracks,
        ball_tracks,
        validated_keypoints,
        team_assignments,
        possession,
        passes,
        interceptions,
        tactical_positions,
        tactical_transformer,
        player_distances,
        player_speeds,
        cfg,
    )

    # ------------------------------------------------------------------
    # Stage 5: Save video
    # ------------------------------------------------------------------
    logger.info("=== Stage 5: Saving Output Video ===")
    try:
        save_video(output_frames, cfg.output_video_path, fps=cfg.fps)
    except (ValueError, RuntimeError) as exc:
        logger.error("Failed to save video: %s", exc)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 6: Reports and Heatmaps
    # ------------------------------------------------------------------
    if cfg.generate_heatmaps:
        logger.info("=== Stage 6a: Generating Heatmaps ===")
        heatmap_gen = HeatmapGenerator(
            canvas_width=cfg.tactical_court_width,
            canvas_height=cfg.tactical_court_height,
            court_image_path=cfg.court_image_path,
            output_dir=os.path.join(cfg.reports_dir, "heatmaps"),
        )
        heatmap_gen.generate_all_heatmaps(tactical_positions, team_assignments)

    if cfg.generate_report:
        logger.info("=== Stage 6b: Generating HTML Report ===")
        report_gen = ReportGenerator(output_dir=cfg.reports_dir)
        report_path = report_gen.generate(match_stats)
        logger.info("Report ready: %s", report_path)

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - start_time
    logger.info(
        "\n"
        "╔══════════════════════════════════════════════╗\n"
        "║     Basketball Analysis Complete 🏀           ║\n"
        "╠══════════════════════════════════════════════╣\n"
        "║  Output video : %-28s ║\n"
        "║  Duration     : %-8.1f s                   ║\n"
        "║  Team 1 poss  : %-5.1f%%                      ║\n"
        "║  Team 2 poss  : %-5.1f%%                      ║\n"
        "║  Total passes : %-3d                          ║\n"
        "║  Interceptions: %-3d                          ║\n"
        "║  Runtime      : %-6.1f s                    ║\n"
        "╚══════════════════════════════════════════════╝",
        cfg.output_video_path,
        match_stats.duration_seconds,
        match_stats.possession.team1_pct,
        match_stats.possession.team2_pct,
        match_stats.events.total_passes,
        match_stats.events.total_interceptions,
        elapsed,
    )


if __name__ == "__main__":
    main()