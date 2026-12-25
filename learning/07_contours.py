"""
Phase 2 - Concept 7: Contour Detection
--------------------------------------
Finds the outer boundary curves (contours) of white blobs in the binary
motion mask and filters out tiny contours below a minimum area.
"""

import cv2


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    prev_gray = None
    min_area = 1000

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

            _, thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)
            dilated = cv2.dilate(thresh, None, iterations=2)

            contours, _ = cv2.findContours(
                dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            significant = [c for c in contours if cv2.contourArea(c) >= min_area]
            cv2.drawContours(frame, significant, -1, (255, 255, 0), 2)

            cv2.putText(
                frame,
                f"Contours detected: {len(significant)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )

            cv2.imshow("07 - Contours", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
