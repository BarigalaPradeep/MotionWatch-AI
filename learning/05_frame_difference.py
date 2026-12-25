"""
Phase 2 - Concept 5: Frame Differencing
---------------------------------------
Computes the absolute pixel-by-pixel difference between two consecutive
blurred grayscale frames. Static background becomes black (0); movement
appears bright.
"""

import cv2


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

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)

            if prev_gray is None:
                prev_gray = gray
                continue

            frame_delta = cv2.absdiff(prev_gray, gray)
            prev_gray = gray  # Update reference frame for next iteration

            cv2.imshow("05 - Live Video", frame)
            cv2.imshow("05 - Frame Difference (absdiff)", frame_delta)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
