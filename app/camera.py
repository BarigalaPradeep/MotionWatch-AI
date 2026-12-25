"""
MotionWatch AI - Camera Manager
===============================
Handles opening, reading from, reconnecting, and safely releasing the webcam.
Supports camera index selection, transient drop tolerance, and clean error handling.
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from app.app_logger import get_app_logger
from app.config import CAMERA_MAX_READ_FAILURES, DEFAULT_CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH

logger = get_app_logger()


class CameraError(Exception):
    """Raised when the webcam cannot be opened or disconnects unexpectedly."""


class CameraManager:
    """Manages webcam lifecycle and frame acquisition."""

    def __init__(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
        max_consecutive_failures: int = CAMERA_MAX_READ_FAILURES,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self._cap: Optional[cv2.VideoCapture] = None
        self._consecutive_failures: int = 0

    @property
    def is_running(self) -> bool:
        """Return True if the camera is currently opened."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def consecutive_failures(self) -> int:
        """Number of consecutive failed frame reads."""
        return self._consecutive_failures

    def start(self, camera_index: Optional[int] = None) -> None:
        """Open the webcam at the specified index and configure resolution."""
        if camera_index is not None:
            if not isinstance(camera_index, int) or camera_index < 0:
                raise CameraError(f"Invalid camera index: {camera_index}. Must be >= 0.")
            self.camera_index = camera_index
        elif not isinstance(self.camera_index, int) or self.camera_index < 0:
            raise CameraError(f"Invalid camera index: {self.camera_index}. Must be >= 0.")

        # Release any existing handle before opening a new one
        self.stop()

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            msg = (
                f"Unable to connect to camera index {self.camera_index}. "
                "Check that your webcam is connected, permitted, and not used by another app."
            )
            logger.error(msg)
            raise CameraError(msg)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap
        self._consecutive_failures = 0
        logger.info("Camera started at index %s (%sx%s)", self.camera_index, self.width, self.height)

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single BGR frame from the webcam, tracking consecutive failures."""
        if not self.is_running or self._cap is None:
            return False, None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            self._consecutive_failures += 1
            return False, None

        self._consecutive_failures = 0
        return True, frame

    def is_connection_lost(self) -> bool:
        """Return True when consecutive read failures exceed the tolerance threshold."""
        return self._consecutive_failures >= self.max_consecutive_failures

    def reconnect(self) -> bool:
        """Attempt to recover a dropped camera connection."""
        logger.warning("Attempting camera reconnect on index %s...", self.camera_index)
        try:
            self.start(self.camera_index)
            return True
        except CameraError:
            return False

    def stop(self) -> None:
        """Release webcam hardware resources safely."""
        if self._cap is not None:
            try:
                self._cap.release()
                logger.info("Camera stopped (index %s)", self.camera_index)
            finally:
                self._cap = None
                self._consecutive_failures = 0

    def __enter__(self) -> "CameraManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
