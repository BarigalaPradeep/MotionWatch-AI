"""
End-to-end integration tests connecting MotionDetector, CaptureManager,
and EventLogger across simulated multi-frame motion sequences.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from app.capture_manager import CaptureManager
from app.event_logger import EventLogger
from app.motion_detector import MotionDetector


class TestMotionWatchIntegration(unittest.TestCase):
    def test_full_pipeline_detect_capture_and_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            detector = MotionDetector(threshold_value=25, min_area=500)
            capture_mgr = CaptureManager(
                captures_dir=base / "captures", cooldown_seconds=5.0
            )
            event_logger = EventLogger(log_file=base / "logs" / "events.csv")

            bg = np.zeros((240, 320, 3), dtype=np.uint8)
            moved = bg.copy()
            moved[50:130, 80:180] = (0, 255, 0)

            # Frame 1: initialize background (no motion)
            res1 = detector.detect(bg)
            self.assertFalse(res1.motion_detected)

            # Frame 2 at t=10s: motion detected -> captured & logged
            res2 = detector.detect(moved)
            self.assertTrue(res2.motion_detected)
            p1 = capture_mgr.capture_if_ready(res2.annotated_frame, now=10.0)
            self.assertIsNotNone(p1)
            event_logger.log_event(p1)

            # Frame 3 at t=12s: motion continues -> skipped by 5s cooldown
            res3 = detector.detect(bg)
            self.assertTrue(res3.motion_detected)
            self.assertIsNone(capture_mgr.capture_if_ready(res3.annotated_frame, now=12.0))

            # Frame 4 at t=16s: motion again -> captured & logged as event #2
            res4 = detector.detect(moved)
            self.assertTrue(res4.motion_detected)
            p2 = capture_mgr.capture_if_ready(res4.annotated_frame, now=16.0)
            self.assertIsNotNone(p2)
            event_logger.log_event(p2)

            self.assertEqual(event_logger.get_total_events(), 2)
            self.assertEqual(capture_mgr.get_stored_image_count(), 2)


if __name__ == "__main__":
    unittest.main()
