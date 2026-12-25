"""
Phase 2 - Concept 9: Basic Real-Time Motion Detection
-----------------------------------------------------
Combines the complete OpenCV motion detection pipeline into a reusable
function and displays 'Motion Detected' or 'No Motion' in real time.
"""

import cv2


def detect_motion(prev_gray, frame, threshold_value=25, min_area=1000):
    """
    Compare current frame against prev_gray.
    Returns: (annotated_frame, current_gray, motion_detected, boxes)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if prev_gray is None:
        return frame.copy(), gray, False, []

    frame_delta = cv2.absdiff(prev_gray, gray)
    _, thresh = cv2.threshold(frame_delta, threshold_value, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    annotated = frame.copy()
    boxes = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        boxes.append((x, y, w, h))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

    motion_detected = len(boxes) > 0
    status_text = "Motion Detected" if motion_detected else "No Motion"
    status_color = (0, 0, 255) if motion_detected else (0, 255, 0)

    cv2.putText(
        annotated,
        f"Status: {status_text}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2,
    )

    return annotated, gray, motion_detected, boxes


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    prev_gray = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, prev_gray, _, _ = detect_motion(prev_gray, frame)
            cv2.imshow("09 - MotionWatch AI (Basic)", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
