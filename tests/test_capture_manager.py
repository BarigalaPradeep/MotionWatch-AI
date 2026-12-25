"""
Automated unit tests for CaptureManager.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from app.capture_manager import CaptureManager


class TestCaptureManager(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cap_dir = Path(self.temp_dir.name) / "captures"
        self.cm = CaptureManager(captures_dir=self.cap_dir, cooldown_seconds=5.0)
        self.frame = np.zeros((120, 160, 3), dtype=np.uint8)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_auto_capture_respects_cooldown_and_toggle(self) -> None:
        p1 = self.cm.capture_if_ready(self.frame, now=10.0)
        self.assertIsNotNone(p1)
        self.assertTrue(p1.exists())

        # Within 5s cooldown -> skipped
        self.assertIsNone(self.cm.capture_if_ready(self.frame, now=12.5))

        # Disable auto capture -> skipped even after cooldown
        self.cm.set_auto_capture(False)
        self.assertIsNone(self.cm.capture_if_ready(self.frame, now=20.0))

        # Manual capture still works independently
        pm = self.cm.capture_manual(self.frame)
        self.assertTrue(pm.exists())
        self.assertNotEqual(p1, pm)

    def test_empty_frame_raises_io_error(self) -> None:
        with self.assertRaises(IOError):
            self.cm.capture_manual(np.array([], dtype=np.uint8))

    def test_storage_limit_and_explicit_cleanup(self) -> None:
        self.cm.set_max_stored_images(2)
        for _ in range(4):
            self.cm.capture_manual(self.frame)

        self.assertEqual(self.cm.get_stored_image_count(), 4)
        self.assertTrue(self.cm.is_storage_limit_reached())

        deleted = self.cm.cleanup_oldest_images(keep_count=2)
        self.assertEqual(deleted, 2)
        self.assertEqual(self.cm.get_stored_image_count(), 2)


if __name__ == "__main__":
    unittest.main()
