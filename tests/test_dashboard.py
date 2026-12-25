"""
Automated unit tests for MotionWatchDashboard (headless-safe).
Physical webcam hardware tests are performed manually.
"""

from pathlib import Path
import tempfile
import tkinter as tk
import unittest

import numpy as np

from app.camera import CameraManager
from app.capture_manager import CaptureManager
from app.config import (
    DEFAULT_CAPTURE_INTERVAL,
    DEFAULT_MIN_AREA,
    DEFAULT_THRESHOLD,
)
from app.dashboard import MotionWatchDashboard
from app.event_logger import EventLogger
from app.motion_detector import MotionDetector


class FakeCamera(CameraManager):
    """Lightweight camera stub for testing dashboard logic without hardware."""

    def __init__(self) -> None:
        super().__init__(camera_index=0)
        self._running = False
        self.stopped_called = False

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, camera_index=None) -> None:
        if camera_index is not None:
            self.camera_index = camera_index
        self._running = True

    def read_frame(self):
        if not self._running:
            return False, None
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[40:120, 60:150] = (0, 255, 0)
        return True, frame

    def stop(self) -> None:
        self._running = False
        self.stopped_called = True


class TestMotionWatchDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_root = tk.Tk()
        cls.shared_root.withdraw()

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            cls.shared_root.destroy()
        except tk.TclError:
            pass

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        base = Path(self.temp_dir.name)

        self.window = tk.Toplevel(self.shared_root)
        self.window.withdraw()

        self.camera = FakeCamera()
        self.detector = MotionDetector()
        self.capture_manager = CaptureManager(captures_dir=base / "captures")
        self.event_logger = EventLogger(log_file=base / "logs" / "events.csv")

        self.dashboard = MotionWatchDashboard(
            self.window,
            camera=self.camera,
            detector=self.detector,
            capture_manager=self.capture_manager,
            event_logger=self.event_logger,
        )

    def tearDown(self) -> None:
        try:
            self.dashboard.on_close()
        except tk.TclError:
            pass
        self.temp_dir.cleanup()

    def test_navigation_pages_exist(self) -> None:
        for key in ("overview", "live", "history", "gallery", "settings"):
            self.dashboard.show_page(key)
            self.assertEqual(self.dashboard._current_page, key)

    def test_settings_update_and_reset(self) -> None:
        self.dashboard.threshold_var.set(45)
        self.dashboard.min_area_var.set(2500)
        self.dashboard.cooldown_var.set(10.0)
        self.dashboard._on_settings_changed()

        self.assertEqual(self.detector.threshold_value, 45)
        self.assertEqual(self.detector.min_area, 2500)
        self.assertEqual(self.capture_manager.cooldown_seconds, 10.0)

        self.dashboard.reset_settings_to_default()
        self.assertEqual(self.detector.threshold_value, DEFAULT_THRESHOLD)
        self.assertEqual(self.detector.min_area, DEFAULT_MIN_AREA)
        self.assertEqual(self.capture_manager.cooldown_seconds, DEFAULT_CAPTURE_INTERVAL)

    def test_auto_capture_toggle(self) -> None:
        self.dashboard.auto_capture_var.set(False)
        self.dashboard._on_auto_capture_toggled()
        self.assertFalse(self.capture_manager.auto_capture_enabled)

        self.dashboard.auto_capture_var.set(True)
        self.dashboard._on_auto_capture_toggled()
        self.assertTrue(self.capture_manager.auto_capture_enabled)

    def test_manual_capture_and_history_filter(self) -> None:
        self.camera.start()
        self.dashboard._current_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.dashboard.manual_capture()

        self.assertEqual(self.event_logger.get_total_events(), 1)
        self.assertEqual(self.dashboard.stat_total_events_var.get(), "1")

        matches = self.dashboard.filter_events(search_text="manual")
        self.assertEqual(len(matches), 1)

        no_matches = self.dashboard.filter_events(search_text="nonexistent")
        self.assertEqual(len(no_matches), 0)

    def test_camera_start_stop_and_release_on_exit(self) -> None:
        self.dashboard.start_camera()
        self.assertTrue(self.camera.is_running)
        self.dashboard.stop_camera()
        self.assertFalse(self.camera.is_running)
        self.assertTrue(self.camera.stopped_called)


if __name__ == "__main__":
    unittest.main()
