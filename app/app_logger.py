"""
MotionWatch AI - Application Logger
===================================
Provides rotating file logging for camera, disk, and CSV errors
without cluttering stdout or crashing the UI.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.config import APP_LOG_FILE_PATH


def get_app_logger(log_path: Path = APP_LOG_FILE_PATH) -> logging.Logger:
    """Return a configured rotating file logger for MotionWatch AI."""
    logger = logging.getLogger("motionwatch")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    handler = RotatingFileHandler(
        log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger
