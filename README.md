# MotionWatch AI — Real-Time Motion Detection System

**MotionWatch AI** is a modular, real-time Computer Vision desktop application built with **Python 3.11, OpenCV, NumPy, Pillow, and Tkinter**. Designed as the foundational project toward **ParcelVision AI** (an intelligent warehouse automation platform), it detects moving objects via webcam, draws green bounding boxes around active regions, captures timestamped snapshots with cooldown protection, and logs every event to CSV.

---

## Key Features

- **Webcam Management (`app/camera.py`)**: Start/stop controls, camera index selection (`0–3`), transient drop tolerance, automatic reconnect recovery, and guaranteed hardware release on exit.
- **Classical CV Motion Pipeline (`app/motion_detector.py`)**: Grayscale conversion, Gaussian blur, frame differencing (`cv2.absdiff`), binary thresholding, dilation, contour area filtering, consecutive-frame confirmation (anti-flicker), global lighting flash rejection, and optional Region of Interest (ROI).
- **Smart Image Capture (`app/capture_manager.py`)**: Automatic motion-triggered snapshots with configurable cooldown (default `5s`), independent manual capture, unique timestamped filenames, and user-approved storage cleanup.
- **Persistent CSV History (`app/event_logger.py`)**: Automatic `logs/motion_events.csv` creation, sequential IDs across restarts, malformed-row tolerance, search/date filtering, and one-click CSV export.
- **Industrial Dark Dashboard (`app/dashboard.py`)**: Responsive 5-page Tkinter UI (*Overview, Live Monitoring, Motion History, Captured Images, Settings*) powered by a non-blocking worker thread and bounded queue (`maxsize=1`), displaying live FPS and session uptime.

---

## System Architecture

```mermaid
flowchart LR
    Cam["CameraManager (Webcam)"] -->|"BGR Frame"| Worker["Background Worker Thread"]
    Worker -->|"detect(frame)"| Det["MotionDetector (OpenCV)"]
    Det -->|"MotionResult + Mask"| Q["Bounded Queue (maxsize=1)"]
    Det -->|"Motion Detected"| Cap["CaptureManager (Cooldown)"]
    Cap -->|"Saved .jpg Path"| Log["EventLogger (CSV)"]
    Q -->|"after() 30ms Poll"| UI["Tkinter Main UI Thread"]
```

## Computer Vision Pipeline

```mermaid
flowchart TD
    A["BGR Video Frame"] --> B["Grayscale Conversion"]
    B --> C["Gaussian Blur (21x21)"]
    C --> D["Frame Differencing (absdiff)"]
    D --> E["Binary Thresholding"]
    E --> F["Dilation (Fill Gaps)"]
    F --> G["Contour Detection & Area Filter"]
    G --> H["Consecutive-Frame Confirmation & ROI"]
    H --> I["Green Bounding Boxes + Status"]
```

---

## Project Structure

```text
MotionWatch-AI/
├── app/
│   ├── __init__.py
│   ├── app_logger.py
│   ├── camera.py
│   ├── capture_manager.py
│   ├── config.py
│   ├── dashboard.py
│   ├── event_logger.py
│   └── motion_detector.py
├── docs/
│   └── PROJECT_PRESENTATION.md
├── learning/
│   ├── 01_camera.py
│   ├── 02_pixels_bgr.py
│   ├── 03_grayscale.py
│   ├── 04_gaussian_blur.py
│   ├── 05_frame_difference.py
│   ├── 06_thresholding.py
│   ├── 07_contours.py
│   ├── 08_bounding_boxes.py
│   └── 09_motion_detection.py
├── captures/
├── logs/
├── tests/
│   ├── test_camera.py
│   ├── test_capture_manager.py
│   ├── test_dashboard.py
│   ├── test_event_logger.py
│   ├── test_integration.py
│   └── test_motion_detector.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

---

## Installation & Execution (Windows PowerShell)

```powershell
# 1. Navigate to project root
cd MotionWatch-AI

# 2. Create and activate Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the desktop dashboard
python main.py
```

### Running Automated Tests

```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -v
python -m pytest tests/ -v
```

---

## Application Screenshots

To add screenshots of your local webcam session to GitHub:
1. Run `python main.py` and capture screenshots of **Overview**, **Live Monitoring**, **Motion History**, and **Settings**.
2. Save them in `docs/screenshots/` (e.g., `overview.png`, `live_monitoring.png`).
3. Reference them in Markdown as `![Live Monitoring](docs/screenshots/live_monitoring.png)`.

---

## Future Roadmap (ParcelVision AI)

MotionWatch AI is architected for seamless extension into:
- **YOLO** object detection & **ByteTrack** multi-object tracking
- Virtual line crossing & automatic parcel counting
- Shipping label detection, **OCR**, & barcode scanning
- **FastAPI** backend, **PostgreSQL** database, & **React** multi-camera dashboard
