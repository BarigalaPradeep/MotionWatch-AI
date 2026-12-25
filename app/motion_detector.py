"""
MotionWatch AI - Motion Detector
================================
Implements classical OpenCV motion detection using grayscale conversion,
Gaussian blur, frame differencing, binary thresholding, dilation, and contours.
Includes optional consecutive-frame confirmation, global lighting flash filtering,
and Region-of-Interest (ROI) filtering.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import numpy as np

from app.config import (
    BLUR_KERNEL_SIZE,
    DEFAULT_CONFIRMATION_FRAMES,
    DEFAULT_MIN_AREA,
    DEFAULT_THRESHOLD,
    DILATION_ITERATIONS,
    MAX_MOTION_AREA_RATIO,
)

BoundingBox = Tuple[int, int, int, int]
ROIBox = Tuple[int, int, int, int]


@dataclass
class MotionResult:
    """Structured output returned for each processed video frame."""

    annotated_frame: np.ndarray
    motion_detected: bool
    boxes: List[BoundingBox] = field(default_factory=list)
    status_text: str = "No Motion"
    motion_mask: Optional[np.ndarray] = None


class MotionDetector:
    """Detects moving regions between consecutive video frames."""

    def __init__(
        self,
        threshold_value: int = DEFAULT_THRESHOLD,
        min_area: int = DEFAULT_MIN_AREA,
        blur_kernel: Tuple[int, int] = BLUR_KERNEL_SIZE,
        dilation_iterations: int = DILATION_ITERATIONS,
        confirmation_frames: int = DEFAULT_CONFIRMATION_FRAMES,
        max_motion_ratio: float = MAX_MOTION_AREA_RATIO,
        roi: Optional[ROIBox] = None,
    ) -> None:
        self.threshold_value = max(1, int(threshold_value))
        self.min_area = max(1, int(min_area))
        self.blur_kernel = blur_kernel
        self.dilation_iterations = max(0, int(dilation_iterations))
        self.confirmation_frames = max(1, int(confirmation_frames))
        self.max_motion_ratio = float(max_motion_ratio)
        self.roi = roi

        self._prev_gray: Optional[np.ndarray] = None
        self._consecutive_motion_count: int = 0

    def reset(self) -> None:
        """Clear the stored reference frame and confirmation counter."""
        self._prev_gray = None
        self._consecutive_motion_count = 0

    def update_settings(
        self,
        threshold_value: Optional[int] = None,
        min_area: Optional[int] = None,
        confirmation_frames: Optional[int] = None,
        roi: Optional[ROIBox] = None,
        clear_roi: bool = False,
    ) -> None:
        """Update detection parameters safely at runtime."""
        if threshold_value is not None:
            self.threshold_value = max(1, int(threshold_value))
        if min_area is not None:
            self.min_area = max(1, int(min_area))
        if confirmation_frames is not None:
            self.confirmation_frames = max(1, int(confirmation_frames))
        if clear_roi:
            self.roi = None
        elif roi is not None:
            self.roi = roi

    def detect(self, frame: np.ndarray, return_mask: bool = False) -> MotionResult:
        """
        Process a BGR frame, detect movement against the previous frame,
        draw green bounding boxes, and return a MotionResult.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, self.blur_kernel, 0)

        annotated = frame.copy()
        frame_h, frame_w = gray.shape

        # Draw ROI guide if configured
        roi_bounds = self._clamp_roi(frame_w, frame_h)
        if roi_bounds is not None:
            rx, ry, rw, rh = roi_bounds
            cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), (255, 165, 0), 1)

        # First frame has no previous frame to compare against
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._consecutive_motion_count = 0
            self._draw_status(annotated, motion_detected=False)
            empty_mask = np.zeros((frame_h, frame_w, 3), dtype=np.uint8) if return_mask else None
            return MotionResult(
                annotated_frame=annotated,
                motion_detected=False,
                boxes=[],
                status_text="No Motion",
                motion_mask=empty_mask,
            )

        frame_delta = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray

        _, thresh = cv2.threshold(
            frame_delta, self.threshold_value, 255, cv2.THRESH_BINARY
        )
        dilated = cv2.dilate(thresh, None, iterations=self.dilation_iterations)

        # Restrict mask to ROI if configured
        search_mask = dilated
        if roi_bounds is not None:
            rx, ry, rw, rh = roi_bounds
            roi_mask = np.zeros_like(dilated)
            roi_mask[ry : ry + rh, rx : rx + rw] = dilated[ry : ry + rh, rx : rx + rw]
            search_mask = roi_mask

        # Reject sudden whole-frame lighting flashes (e.g., room lights switched on/off)
        changed_ratio = float(np.count_nonzero(search_mask)) / float(frame_h * frame_w)
        raw_boxes: List[BoundingBox] = []

        if changed_ratio <= self.max_motion_ratio:
            contours, _ = cv2.findContours(
                search_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                if cv2.contourArea(contour) < self.min_area:
                    continue
                raw_boxes.append(cv2.boundingRect(contour))

        if raw_boxes:
            self._consecutive_motion_count += 1
        else:
            self._consecutive_motion_count = 0

        motion_detected = self._consecutive_motion_count >= self.confirmation_frames
        boxes = raw_boxes if motion_detected else []

        for (x, y, w, h) in boxes:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

        status_text = "Motion Detected" if motion_detected else "No Motion"
        self._draw_status(annotated, motion_detected=motion_detected)

        mask_bgr = cv2.cvtColor(search_mask, cv2.COLOR_GRAY2BGR) if return_mask else None
        return MotionResult(
            annotated_frame=annotated,
            motion_detected=motion_detected,
            boxes=boxes,
            status_text=status_text,
            motion_mask=mask_bgr,
        )

    def _clamp_roi(self, frame_w: int, frame_h: int) -> Optional[ROIBox]:
        if self.roi is None:
            return None
        rx, ry, rw, rh = self.roi
        x1 = max(0, min(int(rx), frame_w - 1))
        y1 = max(0, min(int(ry), frame_h - 1))
        x2 = max(x1 + 1, min(int(rx + rw), frame_w))
        y2 = max(y1 + 1, min(int(ry + rh), frame_h))
        return (x1, y1, x2 - x1, y2 - y1)

    @staticmethod
    def _draw_status(frame: np.ndarray, motion_detected: bool) -> None:
        """Overlay detection status text onto the top-left of the frame."""
        text = "Motion Detected" if motion_detected else "No Motion"
        color = (0, 0, 255) if motion_detected else (0, 255, 0)
        cv2.putText(
            frame,
            f"Status: {text}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
