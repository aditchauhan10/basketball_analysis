"""
Structured logging for the Basketball Analysis System.

All modules obtain their logger via ``get_logger(__name__)`` so that the
root logger's level can be controlled from a single place (main.py).

Features
--------
- Console output with colour-coded levels (INFO=cyan, WARNING=yellow,
  ERROR=red) when the ``rich`` package is available; falls back to plain
  ``logging.StreamHandler`` otherwise.
- Optional file sink at ``logs/analysis.log`` (auto-created).
- One-line setup: ``setup_logging(verbose=True)`` in main.py.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional


# ---------------------------------------------------------------------------
# Rich integration (optional but pretty)
# ---------------------------------------------------------------------------
try:
    from rich.logging import RichHandler
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def setup_logging(verbose: bool = False, log_file: Optional[str] = None) -> None:
    """
    Configure the root logger for the application.

    Parameters
    ----------
    verbose : bool
        If True, set level to DEBUG; otherwise INFO.
    log_file : str or None
        Optional path to a log file.  The directory is created automatically.
    """
    level = logging.DEBUG if verbose else logging.INFO

    handlers: list[logging.Handler] = []

    # Console handler
    if _RICH_AVAILABLE:
        console_handler = RichHandler(
            level=level,
            rich_tracebacks=True,
            show_path=False,
            markup=True,
        )
    else:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        fmt = logging.Formatter(
            "[%(levelname)s] %(name)s — %(message)s"
        )
        console_handler.setFormatter(fmt)

    handlers.append(console_handler)

    # Optional file handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_fmt)
        handlers.append(file_handler)

    logging.basicConfig(level=level, handlers=handlers, force=True)


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger.

    Usage
    -----
    from src.utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Processing frame %d", frame_num)
    """
    return logging.getLogger(name)
