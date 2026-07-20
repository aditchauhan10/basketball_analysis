"""Public API for the detection package."""
from .court_keypoint_detector import CourtKeypointDetector
from .team_classifier import TeamClassifier

__all__ = ["CourtKeypointDetector", "TeamClassifier"]
