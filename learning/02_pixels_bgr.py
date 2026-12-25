"""
Phase 2 - Concept 2: Understanding Images, Pixels, and BGR Channels
-------------------------------------------------------------------
Shows how OpenCV represents an image as a 3D NumPy array:
(height, width, 3) with Blue, Green, Red channels (0-255 uint8).
"""

import cv2


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    printed_info = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            height, width, channels = frame.shape
            center_y, center_x = height // 2, width // 2
            blue, green, red = frame[center_y, center_x]

            if not printed_info:
                print(f"Frame shape: {frame.shape} (height={height}, width={width}, channels={channels})")
                print(f"Pixel data type: {frame.dtype}")
                print(f"Center pixel ({center_x}, {center_y}) BGR = ({blue}, {green}, {red})")
                printed_info = True

            # Draw a small crosshair at the center pixel
            display = frame.copy()
            cv2.circle(display, (center_x, center_y), 6, (0, 255, 255), 2)
            cv2.putText(
                display,
                f"Center BGR: ({blue}, {green}, {red})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

            # Split into individual Blue, Green, Red single-channel images
            b_channel, g_channel, r_channel = cv2.split(frame)

            cv2.imshow("02 - Original (BGR)", display)
            cv2.imshow("02 - Blue Channel", b_channel)
            cv2.imshow("02 - Green Channel", g_channel)
            cv2.imshow("02 - Red Channel", r_channel)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
