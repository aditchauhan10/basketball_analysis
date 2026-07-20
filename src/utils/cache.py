"""
Inference-result caching (stub) utilities.

Expensive operations — YOLO inference, court-keypoint detection, team
assignment — are cached to disk as pickle files.  On subsequent runs the
pipeline skips those steps and loads from cache instead, dramatically
reducing iteration time during development.

Security Note
-------------
Python's ``pickle`` module can execute arbitrary code when deserialising.
Only load stub files that you produced yourself from a trusted source.
"""

from __future__ import annotations

import os
import pickle
from typing import Any, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


def save_cache(path: str, data: Any) -> None:
    """
    Serialise *data* to *path* using pickle.

    The parent directory is created automatically if it does not exist.

    Parameters
    ----------
    path : str
        Destination file path (typically ending in ``.pkl``).
    data : Any
        Python object to serialise.

    Raises
    ------
    OSError
        If the file cannot be written (permissions, disk full, etc.).
    """
    if path is None:
        return

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "wb") as fh:
        pickle.dump(data, fh)

    logger.debug("Cache saved: %s", path)


def load_cache(enabled: bool, path: Optional[str]) -> Optional[Any]:
    """
    Attempt to load a cached result from *path*.

    Parameters
    ----------
    enabled : bool
        When False the cache is always bypassed (forces re-computation).
    path : str or None
        Path to the ``.pkl`` file.  Returns None if path is None.

    Returns
    -------
    Any or None
        Deserialised object if the cache exists and is enabled; None otherwise.

    Notes
    -----
    Returns None (rather than raising) when the file is missing so callers
    can treat "no cache" and "cache miss" identically.
    """
    if not enabled or path is None:
        return None

    if not os.path.exists(path):
        logger.debug("Cache miss: %s", path)
        return None

    logger.info("Loading from cache: %s", path)
    with open(path, "rb") as fh:
        return pickle.load(fh)
