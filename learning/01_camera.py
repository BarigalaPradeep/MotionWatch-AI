"""
Phase 2 - Concept 1: Webcam Integration and Live Video Streaming
----------------------------------------------------------------
Opens the default laptop webcam (index 0), reads frames in a loop,
and displays a live video window. Press 'q' to quit safely.
"""

import cv2


def main():
    camera_index = 0
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"Error: Could not open webcam at index {camera_index}.")
        return

    print("Webcam opened successfully. Press 'q' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to grab frame from webcam.")
                break

            cv2.putText(
                frame,
                "Press 'q' to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow("01 - Live Webcam Feed", frame)

            # Wait 1 ms for a key press; exit if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and windows closed.")


if __name__ == "__main__":
    main()
