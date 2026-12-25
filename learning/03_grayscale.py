"""
Phase 2 - Concept 3: Grayscale Image Conversion
-----------------------------------------------
Converts a 3-channel BGR color frame into a 1-channel Grayscale frame.
Reduces data size by 3x and simplifies brightness comparison.
"""

import cv2


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    printed_shapes = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if not printed_shapes:
                print(f"Original BGR shape: {frame.shape} | Memory: {frame.nbytes} bytes")
                print(f"Grayscale shape:    {gray.shape}    | Memory: {gray.nbytes} bytes")
                printed_shapes = True

            cv2.imshow("03 - Original BGR", frame)
            cv2.imshow("03 - Grayscale", gray)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
