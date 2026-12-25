# MotionWatch AI — Career, Interview & Presentation Kit

---

## 1. Resume Project Description

**MotionWatch AI — Real-Time Computer Vision Motion Detection System** *(Python, OpenCV, NumPy, Pillow, Tkinter)*
- Engineered a modular desktop motion-detection application using OpenCV (`cv2.absdiff`, Gaussian blur, binary thresholding, dilation, and contour filtering) with configurable Region of Interest (ROI), consecutive-frame confirmation, and global lighting-flash rejection.
- Architected a non-blocking **worker-thread + bounded queue (`maxsize=1`)** pipeline integrated with Tkinter's `after()` event loop to stream live video, FPS, and uptime metrics without freezing UI controls.
- Implemented cooldown-protected snapshot capture (`CaptureManager`) and persistent CSV event logging (`EventLogger`) with malformed-row recovery, search/date filtering, and CSV report export.
- Built a **23-test automated suite** (`unittest` & `pytest`) using mocked cameras, synthetic NumPy frames, and temporary directories, achieving 100% pass rate.

---

## 2. LinkedIn Project Announcement

> 🚀 Excited to share **MotionWatch AI**, my first real-world Computer Vision desktop application built from scratch using **Python 3.11, OpenCV, NumPy, Pillow, and Tkinter**!
>
> Instead of jumping straight to heavy deep-learning models, I built a strong foundation in classical Computer Vision:
> ✅ Live webcam streaming & resource-safe hardware management
> ✅ Grayscale conversion, Gaussian blur, frame differencing, thresholding, dilation & contour detection
> ✅ Anti-flicker consecutive-frame confirmation, global lighting-flash rejection & configurable ROI
> ✅ Non-blocking worker-thread + bounded queue architecture for a responsive dark-themed Tkinter dashboard
> ✅ Automated snapshot capture with 5s cooldown, CSV event logging, and 23 automated unit/integration tests
>
> This is Step 1 on my roadmap toward **ParcelVision AI** — an intelligent warehouse automation system. Feedback and suggestions are always welcome!
>
> #Python #ComputerVision #OpenCV #SoftwareEngineering #Tkinter #MotionDetection

---

## 3. Top 10 Interview Questions & Answers

1. **Why did you convert frames to grayscale before detecting motion?**
   * Color (BGR) has 3 channels, whereas motion detection only needs brightness/intensity changes. Grayscale reduces memory and pixel comparisons by **3×** and simplifies thresholding.
2. **Why do you apply Gaussian Blur before frame differencing?**
   * Webcam sensors produce tiny high-frequency pixel noise even when nothing moves. Gaussian blur smooths adjacent pixels so sensor noise does not trigger false contours.
3. **How does `cv2.absdiff` work, and why not just subtract `prev - curr`?**
   * Image pixels are `uint8` (`0–255`). Normal subtraction wraps negative values (e.g., `10 - 20 = 246`), creating fake bright spots. `cv2.absdiff` computes `|prev - curr|` safely.
4. **Why use `cv2.dilate` after binary thresholding?**
   * Moving objects often break into small disconnected white fragments after thresholding. Dilation expands white pixels to merge nearby fragments into one solid contour.
5. **How do you prevent false alarms from light switches or camera flicker?**
   * Two mechanisms in `MotionDetector`: (a) **Consecutive-frame confirmation** requires motion across `N` consecutive frames, ignoring 1-frame flicker; (b) **Global lighting flash rejection** ignores frames where `>85%` of pixels change simultaneously.
6. **Why did you add a capture cooldown in `CaptureManager`?**
   * At 30 FPS, 5 seconds of movement would save 150 redundant images. Using `time.monotonic()` for a 5-second cooldown prevents disk flooding while allowing `capture_manual()` to work anytime.
7. **Why use `time.monotonic()` instead of `time.time()` for cooldowns?**
   * `time.time()` can jump backward/forward if the OS clock syncs or daylight saving changes; `time.monotonic()` always moves forward steadily.
8. **Why use a background worker thread with a bounded `queue.Queue(maxsize=1)` in Tkinter?**
   * `cap.read()` and `cv2.imwrite()` are blocking I/O operations that can freeze Tkinter's main event loop. The worker thread handles I/O and CV, while `maxsize=1` drops stale frames so video latency never builds up. All UI updates remain on the main thread via `after()`.
9. **How do you prevent webcam resource leaks?**
   * `CameraManager` implements `stop()` in `finally` blocks, supports Python context managers (`__enter__`/`__exit__`), and `dashboard.on_close()` cancels `after()` timers, joins the worker thread, and releases `VideoCapture` on window close.
10. **How is MotionWatch AI designed to scale into ParcelVision AI (YOLO + FastAPI)?**
    * `MotionDetector.detect(frame)` returns a clean `MotionResult` dataclass (`annotated_frame`, `motion_detected`, `boxes`, `status_text`). Replacing classical frame differencing with a YOLO/ByteTrack detector keeps `CameraManager`, `CaptureManager`, `EventLogger`, and the UI intact.

---

## 4. 5-Minute Live Presentation & Demo Script

1. **Introduction (30s):** Introduce *MotionWatch AI* as a real-time desktop motion-monitoring system built with Python 3.11 and OpenCV, and explain how it forms the foundation for *ParcelVision AI*.
2. **Architecture Walkthrough (60s):** Show the modular `app/` structure (`CameraManager → MotionDetector → CaptureManager → EventLogger → Dashboard`) and explain the bounded worker-thread queue.
3. **Live Demo (2m):**
   * Run `python main.py` and show the **Overview** stat cards.
   * Switch to **Live Monitoring**, start the camera, and wave a hand to show green bounding boxes, live FPS, uptime, and **Motion Mask** toggle.
   * Show **Settings** (adjust sensitivity/ROI/confirmation frames live).
   * Show **Motion History** (search, date filter, double-click image preview, CSV export) and **Captured Images** gallery.
4. **Testing & Engineering Quality (60s):** Run `python -m pytest tests/ -v` (23 passing tests), show `.gitignore` protecting private captures/logs, and share the Phase 6 roadmap.
