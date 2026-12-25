"""
Phase 2 - Concept 6: Binary Thresholding & Dilation
---------------------------------------------------
Converts the grayscale difference image into a pure black-and-white
binary mask (0 or 255), then dilates white regions to fill small gaps.
"""

import cv2


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    prev_gray = None
    threshold_value = 25  # Sensitivity: lower = more sensitive

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)

            if prev_gray is None:
                prev_gray = gray
                continue

            frame_delta = cv2.absdiff(prev_gray, gray)
            prev_gray = gray

            # Pixels > threshold_value become 255 (white), others become 0 (black)
            _, thresh = cv2.threshold(frame_delta, threshold_value, 255, cv2.THRESH_BINARY)

            # Expand white regions slightly to connect broken parts of a moving object
            dilated = cv2.dilate(thresh, None, iterations=2)

            cv2.imshow("06 - Threshold (Raw Binary)", thresh)
            cv2.imshow("06 - Dilated Mask (Filled)", dilated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
