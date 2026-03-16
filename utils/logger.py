"""
utils/logger.py

Provides a factory function for creating structured, timestamped loggers
that write to both the console and a per-session log file under logs/.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime

# ── Constants ──────────────────────────────────────────────────────────────────
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s] — %(message)s"
DATE_FORMAT = "%H:%M:%S"

# Session log file — one file per process launch
_SESSION_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
_SESSION_LOG_FILE = LOG_DIR / f"session_{_SESSION_TIMESTAMP}.log"


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create and return a configured Logger instance.

    The logger writes structured, timestamped records to both stdout and a
    per-session file located at ``logs/session_<timestamp>.log``.

    Args:
        name: The logger name, typically the module name (e.g. ``"camera"``).
        level: The minimum log level as a string (``"DEBUG"``, ``"INFO"``, etc.).

    Returns:
        A fully configured :class:`logging.Logger`.
    """
    # Ensure the logs directory exists
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(_SESSION_LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Prevent propagation to the root logger
    logger.propagate = False

    return logger
