"""
Automated unit tests for MotionDetector under various conditions
using synthetic NumPy frames.
"""

import unittest
import numpy as np

from app.motion_detector import MotionDetector


class TestMotionDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = MotionDetector(threshold_value=25, min_area=500)
        self.base = np.zeros((240, 320, 3), dtype=np.uint8)

    def test_static_background_no_motion(self) -> None:
        r1 = self.detector.detect(self.base)
        r2 = self.detector.detect(self.base.copy())
        self.assertFalse(r1.motion_detected)
        self.assertFalse(r2.motion_detected)
        self.assertEqual(r2.boxes, [])

    def test_single_and_multiple_moving_objects(self) -> None:
        self.detector.detect(self.base)
        moved = self.base.copy()
        moved[20:80, 20:80] = (0, 255, 0)
        moved[140:200, 200:280] = (255, 255, 255)

        res = self.detector.detect(moved, return_mask=True)
        self.assertTrue(res.motion_detected)
        self.assertEqual(len(res.boxes), 2)
        self.assertIsNotNone(res.motion_mask)

    def test_small_noise_filtered_by_min_area(self) -> None:
        self.detector.detect(self.base)
        tiny = self.base.copy()
        tiny[10:15, 10:15] = 255  # 25 px^2 < min_area 500
        res = self.detector.detect(tiny)
        self.assertFalse(res.motion_detected)

    def test_global_lighting_flash_rejected(self) -> None:
        self.detector.detect(self.base)
        flash = np.full((240, 320, 3), 220, dtype=np.uint8)  # 100% frame changed
        res = self.detector.detect(flash)
        self.assertFalse(res.motion_detected)

    def test_consecutive_frame_confirmation_blocks_single_flicker(self) -> None:
        det = MotionDetector(threshold_value=25, min_area=500, confirmation_frames=2)
        det.detect(self.base)

        moved = self.base.copy()
        moved[40:120, 60:150] = 255
        r1 = det.detect(moved)  # 1st frame with motion
        self.assertFalse(r1.motion_detected)

        moved2 = self.base.copy()
        moved2[45:125, 70:160] = 255
        r2 = det.detect(moved2)  # 2nd consecutive frame with motion
        self.assertTrue(r2.motion_detected)

    def test_roi_filtering(self) -> None:
        det = MotionDetector(threshold_value=25, min_area=500, roi=(150, 0, 170, 240))
        det.detect(self.base)

        outside_roi = self.base.copy()
        outside_roi[40:120, 10:80] = 255
        self.assertFalse(det.detect(outside_roi).motion_detected)

        inside_roi = self.base.copy()
        inside_roi[40:120, 180:260] = 255
        self.assertTrue(det.detect(inside_roi).motion_detected)


if __name__ == "__main__":
    unittest.main()
