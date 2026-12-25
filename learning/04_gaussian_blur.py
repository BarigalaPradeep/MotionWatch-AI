"""
Phase 2 - Concept 4: Gaussian Blur and Noise Reduction
------------------------------------------------------
Applies Gaussian blur to a grayscale frame to smooth out tiny
camera sensor noise and lighting flicker before motion comparison.
"""

import cv2


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    kernel_size = (21, 21)  # Must be positive odd integers

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, kernel_size, 0)

            cv2.imshow("04 - Grayscale (With Sensor Noise)", gray)
            cv2.imshow("04 - Gaussian Blurred (Smoothed)", blurred)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
