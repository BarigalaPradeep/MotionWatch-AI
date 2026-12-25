"""
MotionWatch AI - Central Configuration
======================================
Stores all configurable settings and relative project paths in one place
so no machine-specific paths or magic numbers are hardcoded across modules.
"""

from pathlib import Path

# Project root directory (MotionWatch-AI/)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Storage directories
CAPTURES_DIR: Path = BASE_DIR / "captures"
LOGS_DIR: Path = BASE_DIR / "logs"

# Application metadata
APP_NAME: str = "MotionWatch AI"
APP_SUBTITLE: str = "Real-Time Motion Detection System"
LOG_FILENAME: str = "motion_events.csv"
LOG_FILE_PATH: Path = LOGS_DIR / LOG_FILENAME
APP_LOG_FILE_PATH: Path = LOGS_DIR / "app.log"

# Camera settings
DEFAULT_CAMERA_INDEX: int = 0
AVAILABLE_CAMERA_INDICES: tuple[int, ...] = (0, 1, 2, 3)
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
CAMERA_MAX_READ_FAILURES: int = 5

# Motion detection settings
DEFAULT_THRESHOLD: int = 25          # Lower = more sensitive to small brightness changes
MIN_THRESHOLD: int = 5
MAX_THRESHOLD: int = 100

DEFAULT_MIN_AREA: int = 1000         # Minimum contour area (in pixels^2) to count as motion
MIN_AREA_LIMIT: int = 100
MAX_AREA_LIMIT: int = 20000

DEFAULT_CONFIRMATION_FRAMES: int = 1 # Consecutive frames with motion required (1-5)
MAX_CONFIRMATION_FRAMES: int = 5
MAX_MOTION_AREA_RATIO: float = 0.85  # Ignore whole-frame lighting flashes (>85% changed)

BLUR_KERNEL_SIZE: tuple[int, int] = (21, 21)
DILATION_ITERATIONS: int = 2

# Capture & storage settings
AUTO_CAPTURE_DEFAULT: bool = True
DEFAULT_CAPTURE_INTERVAL: float = 5.0  # Cooldown in seconds between auto-captures
MIN_CAPTURE_INTERVAL: float = 1.0
MAX_CAPTURE_INTERVAL: float = 60.0
CAPTURE_IMAGE_EXTENSION: str = ".jpg"
DEFAULT_MAX_STORED_IMAGES: int = 500

# Dashboard UI settings
UI_REFRESH_MS: int = 30
MAX_RECENT_EVENTS: int = 50
