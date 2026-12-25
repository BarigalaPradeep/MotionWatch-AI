"""
Automated unit tests for CameraManager (using mocked cv2.VideoCapture).
"""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from app.camera import CameraError, CameraManager


class TestCameraManager(unittest.TestCase):
    def test_invalid_negative_index_raises_camera_error(self) -> None:
        cam = CameraManager(camera_index=-1)
        with self.assertRaises(CameraError):
            cam.start()

    @patch("app.camera.cv2.VideoCapture")
    def test_start_stop_and_read_frame(self, mock_vc_cls) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap.read.return_value = (True, fake_frame)
        mock_vc_cls.return_value = mock_cap

        cam = CameraManager(camera_index=0)
        cam.start()
        self.assertTrue(cam.is_running)

        ok, frame = cam.read_frame()
        self.assertTrue(ok)
        self.assertIsNotNone(frame)
        self.assertEqual(cam.consecutive_failures, 0)

        cam.stop()
        mock_cap.release.assert_called_once()
        self.assertFalse(cam.is_running)

    @patch("app.camera.cv2.VideoCapture")
    def test_permission_denied_or_busy_camera_raises_error(self, mock_vc_cls) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_vc_cls.return_value = mock_cap

        cam = CameraManager(camera_index=0)
        with self.assertRaises(CameraError):
            cam.start()
        mock_cap.release.assert_called_once()

    @patch("app.camera.cv2.VideoCapture")
    def test_disconnect_tolerance_and_recovery(self, mock_vc_cls) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (False, None)
        mock_vc_cls.return_value = mock_cap

        cam = CameraManager(camera_index=0, max_consecutive_failures=3)
        cam.start()

        for _ in range(2):
            ok, _ = cam.read_frame()
            self.assertFalse(ok)
            self.assertFalse(cam.is_connection_lost())

        ok, _ = cam.read_frame()
        self.assertFalse(ok)
        self.assertTrue(cam.is_connection_lost())
        self.assertTrue(cam.reconnect())

    @patch("app.camera.cv2.VideoCapture")
    def test_repeated_start_stop_and_context_manager(self, mock_vc_cls) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_vc_cls.return_value = mock_cap

        with CameraManager(camera_index=0) as cam:
            self.assertTrue(cam.is_running)
            cam.start(camera_index=1)
            self.assertEqual(cam.camera_index, 1)

        self.assertFalse(cam.is_running)


if __name__ == "__main__":
    unittest.main()
