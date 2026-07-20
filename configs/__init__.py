"""
Configuration package for the Basketball Analysis System.

Exports the central AppConfig dataclass and convenience accessor.
"""
from .settings import AppConfig, get_config

__all__ = ["AppConfig", "get_config"]