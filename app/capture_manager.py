"""
MotionWatch AI - Capture Manager
================================
Saves motion-triggered and manual snapshots with unique timestamped filenames
while enforcing a configurable cooldown interval and optional storage limit checks.
"""

from datetime import datetime
from pathlib import Path
from typing import List, Optional
import time
import cv2
import numpy as np

from app.app_logger import get_app_logger
from app.config import (
    AUTO_CAPTURE_DEFAULT,
    CAPTURE_IMAGE_EXTENSION,
    CAPTURES_DIR,
    DEFAULT_CAPTURE_INTERVAL,
    DEFAULT_MAX_STORED_IMAGES,
)

logger = get_app_logger()


class CaptureManager:
    """Manages saving video frames to disk with cooldown protection."""

    def __init__(
        self,
        captures_dir: Path = CAPTURES_DIR,
        cooldown_seconds: float = DEFAULT_CAPTURE_INTERVAL,
        auto_capture_enabled: bool = AUTO_CAPTURE_DEFAULT,
        max_stored_images: int = DEFAULT_MAX_STORED_IMAGES,
    ) -> None:
        self.captures_dir = Path(captures_dir)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.auto_capture_enabled = bool(auto_capture_enabled)
        self.max_stored_images = max(1, int(max_stored_images))
        self._last_capture_time: float = 0.0
        self._save_counter: int = 0

    def set_cooldown(self, seconds: float) -> None:
        """Update the minimum wait time (in seconds) between auto-captures."""
        self.cooldown_seconds = max(0.0, float(seconds))

    def set_auto_capture(self, enabled: bool) -> None:
        """Enable or disable automatic image capture on motion."""
        self.auto_capture_enabled = bool(enabled)

    def set_max_stored_images(self, limit: int) -> None:
        """Update the configured storage limit for captured images."""
        self.max_stored_images = max(1, int(limit))

    def get_stored_images(self) -> List[Path]:
        """Return captured image paths sorted oldest-first."""
        if not self.captures_dir.exists():
            return []
        files = [
            p for p in self.captures_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        files.sort(key=lambda p: p.stat().st_mtime)
        return files

    def get_stored_image_count(self) -> int:
        """Return the number of image files currently in captures_dir."""
        return len(self.get_stored_images())

    def is_storage_limit_reached(self) -> bool:
        """Return True if stored images meet or exceed max_stored_images."""
        return self.get_stored_image_count() >= self.max_stored_images

    def cleanup_oldest_images(self, keep_count: Optional[int] = None) -> int:
        """
        Delete oldest captured images only when explicitly requested by the user.
        Returns the number of files deleted.
        """
        target_keep = self.max_stored_images if keep_count is None else max(0, int(keep_count))
        images = self.get_stored_images()
        if len(images) <= target_keep:
            return 0

        to_delete = images[: len(images) - target_keep]
        deleted = 0
        for path in to_delete:
            try:
                path.unlink()
                deleted += 1
            except OSError as exc:
                logger.warning("Failed to delete old capture %s: %s", path, exc)
        return deleted

    def can_auto_capture(self, now: Optional[float] = None) -> bool:
        """Return True if auto-capture is enabled and cooldown has elapsed."""
        if not self.auto_capture_enabled:
            return False
        current_time = time.monotonic() if now is None else now
        return (current_time - self._last_capture_time) >= self.cooldown_seconds

    def capture_if_ready(
        self, frame: np.ndarray, now: Optional[float] = None
    ) -> Optional[Path]:
        """
        Save frame automatically if auto-capture is enabled and cooldown passed.
        Returns the saved file Path, or None if skipped.
        """
        current_time = time.monotonic() if now is None else now
        if not self.can_auto_capture(now=current_time):
            return None

        saved_path = self._save_frame(frame, prefix="motion")
        self._last_capture_time = current_time
        return saved_path

    def capture_manual(self, frame: np.ndarray) -> Path:
        """Save a frame immediately when triggered manually by the user."""
        return self._save_frame(frame, prefix="manual")

    def _save_frame(self, frame: np.ndarray, prefix: str = "motion") -> Path:
        """Write a frame to disk with a unique timestamped filename."""
        if frame is None or frame.size == 0:
            raise IOError("Cannot save an empty frame.")

        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._save_counter = (self._save_counter + 1) % 10000
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{prefix}_{timestamp}_{self._save_counter:04d}{CAPTURE_IMAGE_EXTENSION}"
        filepath = self.captures_dir / filename

        try:
            success = cv2.imwrite(str(filepath), frame)
        except Exception as exc:
            logger.error("cv2.imwrite failed for %s: %s", filepath, exc)
            raise IOError(f"Failed to write captured image to {filepath}") from exc

        if not success:
            logger.error("cv2.imwrite returned False for %s", filepath)
            raise IOError(f"Failed to write captured image to {filepath}")

        return filepath
