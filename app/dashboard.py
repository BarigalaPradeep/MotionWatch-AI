"""
MotionWatch AI - Desktop Dashboard
==================================
Professional dark-themed Tkinter monitoring dashboard integrating
CameraManager, MotionDetector, CaptureManager, and EventLogger.
Uses a bounded worker-thread queue so camera I/O and OpenCV processing
never freeze the Tkinter main event loop.
"""

from datetime import datetime
from pathlib import Path
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from app.app_logger import get_app_logger
from app.camera import CameraError, CameraManager
from app.capture_manager import CaptureManager
from app.config import (
    APP_NAME,
    APP_SUBTITLE,
    AUTO_CAPTURE_DEFAULT,
    AVAILABLE_CAMERA_INDICES,
    CAPTURES_DIR,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CAPTURE_INTERVAL,
    DEFAULT_CONFIRMATION_FRAMES,
    DEFAULT_MAX_STORED_IMAGES,
    DEFAULT_MIN_AREA,
    DEFAULT_THRESHOLD,
    MAX_AREA_LIMIT,
    MAX_CAPTURE_INTERVAL,
    MAX_CONFIRMATION_FRAMES,
    MAX_THRESHOLD,
    MIN_AREA_LIMIT,
    MIN_CAPTURE_INTERVAL,
    MIN_THRESHOLD,
    UI_REFRESH_MS,
)
from app.event_logger import EventLogger, MotionEvent
from app.motion_detector import MotionDetector

logger = get_app_logger()

COLORS: Dict[str, str] = {
    "bg_root": "#0B1120",
    "bg_sidebar": "#0F172A",
    "bg_header": "#111827",
    "bg_card": "#1E293B",
    "bg_card_alt": "#162032",
    "bg_input": "#0F172A",
    "border": "#334155",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "accent_blue": "#3B82F6",
    "accent_blue_hover": "#2563EB",
    "status_green": "#22C55E",
    "status_red": "#EF4444",
    "status_amber": "#F59E0B",
}


class MotionWatchDashboard:
    """Main Tkinter desktop application for MotionWatch AI."""

    def __init__(
        self,
        root: tk.Tk,
        camera: Optional[CameraManager] = None,
        detector: Optional[MotionDetector] = None,
        capture_manager: Optional[CaptureManager] = None,
        event_logger: Optional[EventLogger] = None,
    ) -> None:
        self.root = root
        self.root.title(f"{APP_NAME} — {APP_SUBTITLE}")
        self.root.geometry("1280x780")
        self.root.minsize(1060, 680)
        self.root.configure(bg=COLORS["bg_root"])

        self.camera = camera or CameraManager()
        self.detector = detector or MotionDetector()
        self.capture_manager = capture_manager or CaptureManager()
        self.event_logger = event_logger or EventLogger()

        # Worker-thread synchronization (bounded queue prevents stale frame buildup)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._io_lock = threading.Lock()
        self._session_start_time: Optional[float] = None
        self._show_mask: bool = False

        # UI state
        self._frame_after_id: Optional[str] = None
        self._clock_after_id: Optional[str] = None
        self._current_frame: Optional[np.ndarray] = None
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._mask_photo: Optional[ImageTk.PhotoImage] = None
        self._overview_photo: Optional[ImageTk.PhotoImage] = None
        self._gallery_photos: List[ImageTk.PhotoImage] = []
        self._current_page: str = "overview"

        # Tkinter variables
        self.camera_index_var = tk.IntVar(value=DEFAULT_CAMERA_INDEX)
        self.auto_capture_var = tk.BooleanVar(value=AUTO_CAPTURE_DEFAULT)
        self.show_mask_var = tk.BooleanVar(value=False)

        self.threshold_var = tk.IntVar(value=DEFAULT_THRESHOLD)
        self.min_area_var = tk.IntVar(value=DEFAULT_MIN_AREA)
        self.cooldown_var = tk.DoubleVar(value=DEFAULT_CAPTURE_INTERVAL)
        self.confirm_frames_var = tk.IntVar(value=DEFAULT_CONFIRMATION_FRAMES)
        self.roi_enabled_var = tk.BooleanVar(value=False)
        self.roi_x_var = tk.IntVar(value=80)
        self.roi_y_var = tk.IntVar(value=60)
        self.roi_w_var = tk.IntVar(value=480)
        self.roi_h_var = tk.IntVar(value=360)
        self.max_storage_var = tk.IntVar(value=DEFAULT_MAX_STORED_IMAGES)

        self.search_var = tk.StringVar()
        self.date_filter_var = tk.StringVar(value="All Dates")

        self.header_cam_status_var = tk.StringVar(value="Camera: Disconnected")
        self.header_app_status_var = tk.StringVar(value="Status: Ready")
        self.header_clock_var = tk.StringVar(value="")

        self.stat_total_events_var = tk.StringVar(value="0")
        self.stat_today_events_var = tk.StringVar(value="0")
        self.stat_motion_var = tk.StringVar(value="Idle")
        self.stat_camera_var = tk.StringVar(value="Stopped")

        self.live_motion_var = tk.StringVar(value="No Motion")
        self.live_metrics_var = tk.StringVar(value="FPS: 0.0  |  Uptime: 00:00:00")
        self.live_timestamp_var = tk.StringVar(value="--:--:--")
        self.storage_status_var = tk.StringVar(value="")

        self.nav_buttons: Dict[str, tk.Button] = {}
        self.pages: Dict[str, tk.Frame] = {}

        self._configure_styles()
        self._build_layout()
        self._refresh_statistics()
        self._refresh_history_table()
        self._refresh_gallery()
        self._start_clock()
        self.show_page("overview")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------
    # Styling & Layout
    # ------------------------------------------------------------------
    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(
            "Dark.Treeview",
            background=COLORS["bg_card"],
            foreground=COLORS["text_primary"],
            fieldbackground=COLORS["bg_card"],
            bordercolor=COLORS["border"],
            rowheight=28,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=COLORS["bg_header"],
            foreground=COLORS["text_secondary"],
            bordercolor=COLORS["border"],
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "Dark.Treeview",
            background=[("selected", COLORS["accent_blue"])],
            foreground=[("selected", COLORS["text_primary"])],
        )
        style.configure(
            "Dark.TCombobox",
            fieldbackground=COLORS["bg_input"],
            background=COLORS["bg_card"],
            foreground=COLORS["text_primary"],
            arrowcolor=COLORS["text_primary"],
        )

    def _build_layout(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

        self._build_header()
        self._build_sidebar()

        self.content_container = tk.Frame(self.root, bg=COLORS["bg_root"])
        self.content_container.grid(row=1, column=1, sticky="nsew", padx=16, pady=16)
        self.content_container.grid_rowconfigure(0, weight=1)
        self.content_container.grid_columnconfigure(0, weight=1)

        self._build_overview_page()
        self._build_live_page()
        self._build_history_page()
        self._build_gallery_page()
        self._build_settings_page()

    def _build_header(self) -> None:
        header = tk.Frame(
            self.root,
            bg=COLORS["bg_header"],
            height=64,
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_propagate(False)
        header.grid_columnconfigure(1, weight=1)

        brand_frame = tk.Frame(header, bg=COLORS["bg_header"])
        brand_frame.grid(row=0, column=0, sticky="w", padx=16, pady=10)

        logo_badge = tk.Canvas(
            brand_frame, width=36, height=36, bg=COLORS["accent_blue"], highlightthickness=0
        )
        logo_badge.pack(side="left", padx=(0, 12))
        logo_badge.create_oval(7, 7, 29, 29, outline="#FFFFFF", width=2)
        logo_badge.create_oval(14, 14, 22, 22, fill=COLORS["status_green"], outline="")

        title_stack = tk.Frame(brand_frame, bg=COLORS["bg_header"])
        title_stack.pack(side="left")
        tk.Label(
            title_stack,
            text=APP_NAME,
            bg=COLORS["bg_header"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_stack,
            text=APP_SUBTITLE,
            bg=COLORS["bg_header"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        status_frame = tk.Frame(header, bg=COLORS["bg_header"])
        status_frame.grid(row=0, column=1, sticky="e", padx=16)

        self.header_cam_label = tk.Label(
            status_frame,
            textvariable=self.header_cam_status_var,
            bg=COLORS["bg_card"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self.header_cam_label.pack(side="left", padx=6)

        self.header_app_label = tk.Label(
            status_frame,
            textvariable=self.header_app_status_var,
            bg=COLORS["bg_card"],
            fg=COLORS["accent_blue"],
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        )
        self.header_app_label.pack(side="left", padx=6)

        tk.Label(
            status_frame,
            textvariable=self.header_clock_var,
            bg=COLORS["bg_header"],
            fg=COLORS["text_secondary"],
            font=("Consolas", 10),
            padx=8,
        ).pack(side="left", padx=(6, 0))

    def _build_sidebar(self) -> None:
        sidebar = tk.Frame(
            self.root,
            bg=COLORS["bg_sidebar"],
            width=210,
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        sidebar.grid(row=1, column=0, sticky="ns")
        sidebar.grid_propagate(False)

        tk.Label(
            sidebar,
            text="NAVIGATION",
            bg=COLORS["bg_sidebar"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=18, pady=(18, 8))

        nav_items = [
            ("overview", "Overview"),
            ("live", "Live Monitoring"),
            ("history", "Motion History"),
            ("gallery", "Captured Images"),
            ("settings", "Settings"),
        ]
        for key, label in nav_items:
            btn = tk.Button(
                sidebar,
                text=f"  {label}",
                anchor="w",
                bg=COLORS["bg_sidebar"],
                fg=COLORS["text_secondary"],
                activebackground=COLORS["bg_card"],
                activeforeground=COLORS["text_primary"],
                relief="flat",
                bd=0,
                font=("Segoe UI", 10, "bold"),
                padx=14,
                pady=10,
                cursor="hand2",
                command=lambda k=key: self.show_page(k),
            )
            btn.pack(fill="x", padx=10, pady=3)
            self.nav_buttons[key] = btn

        tk.Label(
            sidebar,
            text="MotionWatch AI v1.1\nOpenCV + Tkinter",
            bg=COLORS["bg_sidebar"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 8),
            justify="left",
        ).pack(side="bottom", anchor="w", padx=16, pady=14)

    def show_page(self, page_key: str) -> None:
        """Switch the active dashboard page and update sidebar highlighting."""
        self._current_page = page_key
        for key, frame in self.pages.items():
            if key == page_key:
                frame.tkraise()
        for key, btn in self.nav_buttons.items():
            if key == page_key:
                btn.configure(bg=COLORS["accent_blue"], fg=COLORS["text_primary"])
            else:
                btn.configure(bg=COLORS["bg_sidebar"], fg=COLORS["text_secondary"])

        if page_key == "history":
            self._refresh_history_table()
        elif page_key == "gallery":
            self._refresh_gallery()
        elif page_key == "overview":
            self._refresh_statistics()

    # ------------------------------------------------------------------
    # Page 1: Overview
    # ------------------------------------------------------------------
    def _build_overview_page(self) -> None:
        page = tk.Frame(self.content_container, bg=COLORS["bg_root"])
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_rowconfigure(2, weight=1)
        page.grid_columnconfigure(0, weight=1)
        self.pages["overview"] = page

        tk.Label(
            page,
            text="System Overview",
            bg=COLORS["bg_root"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 16, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 12))

        cards_row = tk.Frame(page, bg=COLORS["bg_root"])
        cards_row.grid(row=1, column=0, sticky="ew", pady=(0, 16))
        for col in range(4):
            cards_row.grid_columnconfigure(col, weight=1)

        self._create_stat_card(cards_row, 0, "Total Captured Events", self.stat_total_events_var, COLORS["accent_blue"])
        self._create_stat_card(cards_row, 1, "Today's Events", self.stat_today_events_var, COLORS["accent_blue"])
        self.card_motion_label = self._create_stat_card(
            cards_row, 2, "Motion Status", self.stat_motion_var, COLORS["text_secondary"]
        )
        self.card_camera_label = self._create_stat_card(
            cards_row, 3, "Camera Status", self.stat_camera_var, COLORS["text_secondary"]
        )

        lower = tk.Frame(page, bg=COLORS["bg_root"])
        lower.grid(row=2, column=0, sticky="nsew")
        lower.grid_rowconfigure(0, weight=1)
        lower.grid_columnconfigure(0, weight=3)
        lower.grid_columnconfigure(1, weight=2)

        preview_card = self._create_card(lower, "Live Feed Snapshot")
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        preview_card.grid_rowconfigure(1, weight=1)
        preview_card.grid_columnconfigure(0, weight=1)

        self.overview_preview_label = tk.Label(
            preview_card,
            text="Camera stopped.\nGo to Live Monitoring or click Start Camera.",
            bg=COLORS["bg_input"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 11),
        )
        self.overview_preview_label.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))

        right_card = self._create_card(lower, "Quick Actions & Recent Events")
        right_card.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        right_card.grid_rowconfigure(2, weight=1)
        right_card.grid_columnconfigure(0, weight=1)

        btn_bar = tk.Frame(right_card, bg=COLORS["bg_card"])
        btn_bar.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 10))
        self._make_button(btn_bar, "Start Camera", self.start_camera, COLORS["status_green"]).pack(
            side="left", padx=(0, 6)
        )
        self._make_button(btn_bar, "Live View", lambda: self.show_page("live"), COLORS["accent_blue"]).pack(
            side="left", padx=6
        )
        self._make_button(btn_bar, "Captures Folder", self.open_captures_folder, COLORS["bg_card_alt"]).pack(
            side="left", padx=6
        )

        self.overview_recent_list = tk.Listbox(
            right_card,
            bg=COLORS["bg_input"],
            fg=COLORS["text_primary"],
            selectbackground=COLORS["accent_blue"],
            relief="flat",
            font=("Consolas", 9),
        )
        self.overview_recent_list.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 12))

    def _create_card(self, parent: tk.Widget, title: str) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        tk.Label(
            card,
            text=title,
            bg=COLORS["bg_card"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 11, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=12, pady=10)
        return card

    def _create_stat_card(
        self, parent: tk.Widget, col: int, title: str, var: tk.StringVar, value_color: str
    ) -> tk.Label:
        card = tk.Frame(
            parent,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=14,
            pady=12,
        )
        padx = (0, 8) if col == 0 else ((8, 0) if col == 3 else (8, 8))
        card.grid(row=0, column=col, sticky="ew", padx=padx)

        tk.Label(
            card,
            text=title,
            bg=COLORS["bg_card"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")

        val_lbl = tk.Label(
            card,
            textvariable=var,
            bg=COLORS["bg_card"],
            fg=value_color,
            font=("Segoe UI", 18, "bold"),
        )
        val_lbl.pack(anchor="w", pady=(6, 0))
        return val_lbl

    # ------------------------------------------------------------------
    # Page 2: Live Monitoring
    # ------------------------------------------------------------------
    def _build_live_page(self) -> None:
        page = tk.Frame(self.content_container, bg=COLORS["bg_root"])
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_rowconfigure(1, weight=1)
        page.grid_columnconfigure(0, weight=1)
        self.pages["live"] = page

        ctrl_card = tk.Frame(
            page,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        ctrl_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))

        tk.Label(
            ctrl_card,
            text="Camera Index:",
            bg=COLORS["bg_card"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 6))

        cam_combo = ttk.Combobox(
            ctrl_card,
            textvariable=self.camera_index_var,
            values=list(AVAILABLE_CAMERA_INDICES),
            width=4,
            state="readonly",
            style="Dark.TCombobox",
        )
        cam_combo.pack(side="left", padx=(0, 12))

        self.start_btn = self._make_button(ctrl_card, "Start Camera", self.start_camera, COLORS["status_green"])
        self.start_btn.pack(side="left", padx=4)

        self.stop_btn = self._make_button(ctrl_card, "Stop Camera", self.stop_camera, COLORS["status_red"])
        self.stop_btn.configure(state="disabled")
        self.stop_btn.pack(side="left", padx=4)

        self.manual_btn = self._make_button(ctrl_card, "Manual Capture", self.manual_capture, COLORS["accent_blue"])
        self.manual_btn.pack(side="left", padx=(12, 6))

        tk.Checkbutton(
            ctrl_card,
            text="Auto Capture",
            variable=self.auto_capture_var,
            command=self._on_auto_capture_toggled,
            bg=COLORS["bg_card"],
            fg=COLORS["text_primary"],
            selectcolor=COLORS["bg_input"],
            activebackground=COLORS["bg_card"],
            activeforeground=COLORS["text_primary"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=8)

        tk.Checkbutton(
            ctrl_card,
            text="Motion Mask",
            variable=self.show_mask_var,
            command=self._on_show_mask_toggled,
            bg=COLORS["bg_card"],
            fg=COLORS["text_primary"],
            selectcolor=COLORS["bg_input"],
            activebackground=COLORS["bg_card"],
            activeforeground=COLORS["text_primary"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=8)

        video_area = tk.Frame(page, bg=COLORS["bg_root"])
        video_area.grid(row=1, column=0, sticky="nsew")
        video_area.grid_rowconfigure(0, weight=1)
        video_area.grid_columnconfigure(0, weight=3)
        video_area.grid_columnconfigure(1, weight=1)

        preview_box = tk.Frame(
            video_area,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        preview_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        preview_box.grid_rowconfigure(0, weight=1)
        preview_box.grid_columnconfigure(0, weight=1)

        self.live_preview_label = tk.Label(
            preview_box,
            text="Camera is offline. Click 'Start Camera' to begin monitoring.",
            bg=COLORS["bg_input"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 12),
        )
        self.live_preview_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        live_footer = tk.Frame(preview_box, bg=COLORS["bg_card"], padx=10, pady=6)
        live_footer.grid(row=1, column=0, sticky="ew")

        self.live_motion_label = tk.Label(
            live_footer,
            textvariable=self.live_motion_var,
            bg=COLORS["bg_card"],
            fg=COLORS["status_green"],
            font=("Segoe UI", 10, "bold"),
        )
        self.live_motion_label.pack(side="left")

        tk.Label(
            live_footer,
            textvariable=self.live_metrics_var,
            bg=COLORS["bg_card"],
            fg=COLORS["text_secondary"],
            font=("Consolas", 9),
        ).pack(side="left", padx=(18, 0))

        tk.Label(
            live_footer,
            textvariable=self.live_timestamp_var,
            bg=COLORS["bg_card"],
            fg=COLORS["text_secondary"],
            font=("Consolas", 10),
        ).pack(side="right")

        mask_box = tk.Frame(
            video_area,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        mask_box.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        mask_box.grid_rowconfigure(1, weight=1)
        mask_box.grid_columnconfigure(0, weight=1)

        tk.Label(
            mask_box,
            text="Motion Mask Preview",
            bg=COLORS["bg_card"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 10, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=10, pady=8)

        self.mask_preview_label = tk.Label(
            mask_box,
            text="Enable 'Motion Mask'\nto inspect binary\nthreshold output.",
            bg=COLORS["bg_input"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9),
        )
        self.mask_preview_label.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

    # ------------------------------------------------------------------
    # Page 3: Motion History
    # ------------------------------------------------------------------
    def _build_history_page(self) -> None:
        page = tk.Frame(self.content_container, bg=COLORS["bg_root"])
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_rowconfigure(2, weight=1)
        page.grid_columnconfigure(0, weight=1)
        self.pages["history"] = page

        tk.Label(
            page,
            text="Motion Event History",
            bg=COLORS["bg_root"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 16, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        toolbar = tk.Frame(
            page,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        toolbar.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        tk.Label(
            toolbar, text="Search:", bg=COLORS["bg_card"], fg=COLORS["text_secondary"], font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=(0, 6))

        search_entry = tk.Entry(
            toolbar,
            textvariable=self.search_var,
            bg=COLORS["bg_input"],
            fg=COLORS["text_primary"],
            insertbackground=COLORS["text_primary"],
            relief="flat",
            width=22,
        )
        search_entry.pack(side="left", padx=(0, 10), ipady=4)
        search_entry.bind("<KeyRelease>", lambda _e: self._refresh_history_table())

        tk.Label(
            toolbar, text="Date:", bg=COLORS["bg_card"], fg=COLORS["text_secondary"], font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=(0, 6))

        self.date_combo = ttk.Combobox(
            toolbar,
            textvariable=self.date_filter_var,
            values=["All Dates"],
            width=12,
            state="readonly",
            style="Dark.TCombobox",
        )
        self.date_combo.pack(side="left", padx=(0, 10))
        self.date_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_history_table())

        self._make_button(toolbar, "Refresh", self._refresh_history_table, COLORS["bg_card_alt"]).pack(
            side="left", padx=4
        )
        self._make_button(toolbar, "View Image", self._view_selected_event_image, COLORS["accent_blue"]).pack(
            side="left", padx=4
        )
        self._make_button(toolbar, "Export CSV", self.export_csv_report, COLORS["status_green"]).pack(
            side="right", padx=4
        )
        self._make_button(toolbar, "Open Captures Folder", self.open_captures_folder, COLORS["bg_card_alt"]).pack(
            side="right", padx=4
        )

        table_frame = tk.Frame(
            page,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        table_frame.grid(row=2, column=0, sticky="nsew")
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)

        columns = ("event_id", "date", "time", "filename")
        self.history_tree = ttk.Treeview(
            table_frame, columns=columns, show="headings", style="Dark.Treeview"
        )
        self.history_tree.heading("event_id", text="Event ID")
        self.history_tree.heading("date", text="Date")
        self.history_tree.heading("time", text="Time")
        self.history_tree.heading("filename", text="Captured Image Filename")

        self.history_tree.column("event_id", width=90, anchor="center")
        self.history_tree.column("date", width=130, anchor="center")
        self.history_tree.column("time", width=120, anchor="center")
        self.history_tree.column("filename", width=460, anchor="w")

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=scrollbar.set)

        self.history_tree.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(0, 8), pady=8)
        self.history_tree.bind("<Double-1>", lambda _e: self._view_selected_event_image())

        self._history_path_map: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Page 4: Captured Images Gallery
    # ------------------------------------------------------------------
    def _build_gallery_page(self) -> None:
        page = tk.Frame(self.content_container, bg=COLORS["bg_root"])
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_rowconfigure(1, weight=1)
        page.grid_columnconfigure(0, weight=1)
        self.pages["gallery"] = page

        top = tk.Frame(page, bg=COLORS["bg_root"])
        top.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        tk.Label(
            top,
            text="Captured Images Gallery",
            bg=COLORS["bg_root"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")

        tk.Label(
            top,
            textvariable=self.storage_status_var,
            bg=COLORS["bg_root"],
            fg=COLORS["text_secondary"],
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(16, 0))

        self._make_button(top, "Refresh Gallery", self._refresh_gallery, COLORS["accent_blue"]).pack(side="right")
        self._make_button(top, "Open Folder", self.open_captures_folder, COLORS["bg_card"]).pack(
            side="right", padx=8
        )
        self._make_button(top, "Clean Oldest", self._prompt_cleanup_oldest, COLORS["status_amber"]).pack(
            side="right", padx=4
        )

        wrapper = tk.Frame(
            page,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        wrapper.grid(row=1, column=0, sticky="nsew")
        wrapper.grid_rowconfigure(0, weight=1)
        wrapper.grid_columnconfigure(0, weight=1)

        self.gallery_canvas = tk.Canvas(wrapper, bg=COLORS["bg_card"], highlightthickness=0)
        gallery_scroll = ttk.Scrollbar(wrapper, orient="vertical", command=self.gallery_canvas.yview)
        self.gallery_inner = tk.Frame(self.gallery_canvas, bg=COLORS["bg_card"])

        self.gallery_inner.bind(
            "<Configure>",
            lambda _e: self.gallery_canvas.configure(scrollregion=self.gallery_canvas.bbox("all")),
        )
        self.gallery_canvas.create_window((0, 0), window=self.gallery_inner, anchor="nw")
        self.gallery_canvas.configure(yscrollcommand=gallery_scroll.set)

        self.gallery_canvas.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        gallery_scroll.grid(row=0, column=1, sticky="ns", pady=8)

    # ------------------------------------------------------------------
    # Page 5: Detection & Storage Settings
    # ------------------------------------------------------------------
    def _build_settings_page(self) -> None:
        page = tk.Frame(self.content_container, bg=COLORS["bg_root"])
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_columnconfigure(0, weight=1)
        self.pages["settings"] = page

        tk.Label(
            page,
            text="Detection & Capture Settings",
            bg=COLORS["bg_root"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 16, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 12))

        card = tk.Frame(
            page,
            bg=COLORS["bg_card"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=20,
            pady=16,
        )
        card.grid(row=1, column=0, sticky="ew")
        card.grid_columnconfigure(1, weight=1)

        self._add_slider_row(
            card, 0, "Motion Sensitivity Threshold (Lower = More Sensitive):",
            self.threshold_var, MIN_THRESHOLD, MAX_THRESHOLD, 1, self._on_settings_changed,
        )
        self._add_slider_row(
            card, 1, "Minimum Contour Area (pixels²):",
            self.min_area_var, MIN_AREA_LIMIT, MAX_AREA_LIMIT, 100, self._on_settings_changed,
        )
        self._add_slider_row(
            card, 2, "Capture Cooldown Interval (seconds):",
            self.cooldown_var, MIN_CAPTURE_INTERVAL, MAX_CAPTURE_INTERVAL, 1, self._on_settings_changed,
        )
        self._add_slider_row(
            card, 3, "Consecutive-Frame Confirmation (1 = Instant, 2+ = Anti-Flicker):",
            self.confirm_frames_var, 1, MAX_CONFIRMATION_FRAMES, 1, self._on_settings_changed,
        )

        # ROI controls
        roi_frame = tk.Frame(card, bg=COLORS["bg_card"])
        roi_frame.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(12, 6))
        tk.Checkbutton(
            roi_frame,
            text="Enable Region of Interest (ROI)",
            variable=self.roi_enabled_var,
            command=self._on_settings_changed,
            bg=COLORS["bg_card"],
            fg=COLORS["text_primary"],
            selectcolor=COLORS["bg_input"],
            activebackground=COLORS["bg_card"],
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left", padx=(0, 14))

        for lbl_txt, var in [("X:", self.roi_x_var), ("Y:", self.roi_y_var), ("W:", self.roi_w_var), ("H:", self.roi_h_var)]:
            tk.Label(roi_frame, text=lbl_txt, bg=COLORS["bg_card"], fg=COLORS["text_secondary"]).pack(side="left", padx=(4, 2))
            tk.Entry(
                roi_frame, textvariable=var, width=5, bg=COLORS["bg_input"], fg=COLORS["text_primary"], relief="flat"
            ).pack(side="left", padx=(0, 8))

        self._make_button(roi_frame, "Apply ROI", self._on_settings_changed, COLORS["accent_blue"]).pack(side="left", padx=6)

        # Storage limit control
        storage_frame = tk.Frame(card, bg=COLORS["bg_card"])
        storage_frame.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(10, 6))
        tk.Label(
            storage_frame,
            text="Max Stored Images Limit:",
            bg=COLORS["bg_card"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left", padx=(0, 10))
        tk.Entry(
            storage_frame,
            textvariable=self.max_storage_var,
            width=7,
            bg=COLORS["bg_input"],
            fg=COLORS["text_primary"],
            relief="flat",
        ).pack(side="left", padx=(0, 10))
        self._make_button(storage_frame, "Apply Limit", self._on_settings_changed, COLORS["bg_card_alt"]).pack(side="left")

        self._make_button(card, "Reset to Default", self.reset_settings_to_default, COLORS["status_amber"]).grid(
            row=6, column=0, sticky="w", pady=(16, 0)
        )

    def _add_slider_row(
        self,
        parent: tk.Widget,
        row: int,
        label: str,
        variable: tk.Variable,
        from_: float,
        to: float,
        resolution: float,
        command,
    ) -> None:
        tk.Label(
            parent,
            text=label,
            bg=COLORS["bg_card"],
            fg=COLORS["text_primary"],
            font=("Segoe UI", 10, "bold"),
        ).grid(row=row, column=0, sticky="w", pady=8, padx=(0, 16))

        scale = tk.Scale(
            parent,
            variable=variable,
            from_=from_,
            to=to,
            resolution=resolution,
            orient="horizontal",
            bg=COLORS["bg_card"],
            fg=COLORS["text_primary"],
            troughcolor=COLORS["bg_input"],
            highlightthickness=0,
            activebackground=COLORS["accent_blue"],
            command=lambda _v: command(),
        )
        scale.grid(row=row, column=1, sticky="ew", pady=8)

    # ------------------------------------------------------------------
    # Camera & Bounded Worker-Thread Loop
    # ------------------------------------------------------------------
    def start_camera(self) -> None:
        """Start the webcam and spawn the background capture/detection worker."""
        if self.camera.is_running:
            return

        selected_index = int(self.camera_index_var.get())
        try:
            self.camera.start(camera_index=selected_index)
        except CameraError as exc:
            self.header_cam_status_var.set("Camera: Error")
            self.header_cam_label.configure(fg=COLORS["status_red"])
            self.stat_camera_var.set("Error")
            self.card_camera_label.configure(fg=COLORS["status_red"])
            self.header_app_status_var.set("Status: Camera Error")
            messagebox.showerror("Camera Connection Error", str(exc))
            return

        self.detector.reset()
        self._stop_event.clear()
        self._clear_queue()
        self._session_start_time = time.monotonic()

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.header_cam_status_var.set(f"Camera: Connected ({selected_index})")
        self.header_cam_label.configure(fg=COLORS["status_green"])
        self.stat_camera_var.set(f"Active ({selected_index})")
        self.card_camera_label.configure(fg=COLORS["status_green"])
        self.header_app_status_var.set("Status: Monitoring")

        self._worker_thread = threading.Thread(
            target=self._camera_worker, name="MotionWatchWorker", daemon=True
        )
        self._worker_thread.start()
        self._schedule_queue_poll()

    def stop_camera(self) -> None:
        """Stop the worker thread, release the webcam, and reset UI indicators."""
        self._stop_event.set()
        if self._frame_after_id is not None:
            self.root.after_cancel(self._frame_after_id)
            self._frame_after_id = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        self._worker_thread = None

        self.camera.stop()
        self.detector.reset()
        self._current_frame = None
        self._session_start_time = None
        self._clear_queue()

        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.header_cam_status_var.set("Camera: Disconnected")
        self.header_cam_label.configure(fg=COLORS["text_secondary"])
        self.stat_camera_var.set("Stopped")
        self.card_camera_label.configure(fg=COLORS["text_secondary"])
        self.stat_motion_var.set("Idle")
        self.card_motion_label.configure(fg=COLORS["text_secondary"])
        self.header_app_status_var.set("Status: Ready")
        self.live_metrics_var.set("FPS: 0.0  |  Uptime: 00:00:00")

        self.live_preview_label.configure(
            image="", text="Camera is offline. Click 'Start Camera' to begin monitoring."
        )
        self.overview_preview_label.configure(
            image="", text="Camera stopped.\nGo to Live Monitoring or click Start Camera."
        )

    def _clear_queue(self) -> None:
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def _push_latest_packet(self, packet: Dict[str, Any]) -> None:
        """Push packet into bounded queue, dropping any stale unconsumed packet."""
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait(packet)
        except queue.Full:
            pass

    def _camera_worker(self) -> None:
        """Background thread: reads frames, runs OpenCV detection, and saves captures."""
        fps_frames = 0
        fps_start = time.monotonic()
        current_fps = 0.0
        reconnect_attempted = False

        while not self._stop_event.is_set():
            ok, frame = self.camera.read_frame()
            if not ok or frame is None:
                if self.camera.is_connection_lost():
                    if not reconnect_attempted and self.camera.reconnect():
                        reconnect_attempted = True
                        continue
                    self._push_latest_packet({"type": "disconnect"})
                    break
                time.sleep(0.01)
                continue

            reconnect_attempted = False
            want_mask = self._show_mask
            result = self.detector.detect(frame, return_mask=want_mask)

            event_logged = False
            if result.motion_detected:
                with self._io_lock:
                    try:
                        saved_path = self.capture_manager.capture_if_ready(result.annotated_frame)
                        if saved_path is not None:
                            self.event_logger.log_event(saved_path)
                            event_logged = True
                    except IOError as exc:
                        logger.error("Auto-capture failed: %s", exc)

            fps_frames += 1
            elapsed = time.monotonic() - fps_start
            if elapsed >= 1.0:
                current_fps = fps_frames / elapsed
                fps_frames = 0
                fps_start = time.monotonic()

            self._push_latest_packet(
                {
                    "type": "frame",
                    "raw_frame": frame,
                    "annotated": result.annotated_frame,
                    "mask": result.motion_mask,
                    "motion_detected": result.motion_detected,
                    "status_text": result.status_text,
                    "fps": current_fps,
                    "event_logged": event_logged,
                }
            )
            time.sleep(0.002)

    def _schedule_queue_poll(self) -> None:
        if not self._stop_event.is_set():
            self._frame_after_id = self.root.after(UI_REFRESH_MS, self._poll_worker_queue)

    def _poll_worker_queue(self) -> None:
        """Main UI thread: consumes latest processed frame and updates Tkinter widgets."""
        if self._stop_event.is_set():
            return

        try:
            packet = self._frame_queue.get_nowait()
        except queue.Empty:
            self._schedule_queue_poll()
            return

        if packet.get("type") == "disconnect":
            self.stop_camera()
            self.header_app_status_var.set("Status: Signal Lost")
            messagebox.showwarning(
                "Camera Disconnected",
                "Lost connection to the webcam. Please verify the camera and restart.",
            )
            return

        self._current_frame = packet["raw_frame"]
        motion_detected = packet["motion_detected"]
        status_text = packet["status_text"]
        fps = packet["fps"]

        uptime_sec = int(time.monotonic() - (self._session_start_time or time.monotonic()))
        hrs, rem = divmod(uptime_sec, 3600)
        mins, secs = divmod(rem, 60)
        self.live_metrics_var.set(f"FPS: {fps:.1f}  |  Uptime: {hrs:02d}:{mins:02d}:{secs:02d}")
        self.live_timestamp_var.set(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self.live_motion_var.set(status_text)
        self.stat_motion_var.set(status_text)

        if motion_detected:
            self.live_motion_label.configure(fg=COLORS["status_red"])
            self.card_motion_label.configure(fg=COLORS["status_red"])
            self.header_app_status_var.set("Status: Motion Detected")
        else:
            self.live_motion_label.configure(fg=COLORS["status_green"])
            self.card_motion_label.configure(fg=COLORS["status_green"])
            self.header_app_status_var.set("Status: Monitoring")

        if packet.get("event_logged"):
            self._refresh_statistics()
            if self._current_page == "history":
                self._refresh_history_table()

        if self._current_page == "live":
            self._render_frame_on_label(packet["annotated"], self.live_preview_label, "_preview_photo")
            if self.show_mask_var.get() and packet["mask"] is not None:
                self._render_frame_on_label(packet["mask"], self.mask_preview_label, "_mask_photo")
            else:
                self.mask_preview_label.configure(
                    image="", text="Enable 'Motion Mask'\nto inspect binary\nthreshold output."
                )
        elif self._current_page == "overview":
            self._render_frame_on_label(packet["annotated"], self.overview_preview_label, "_overview_photo")

        self._schedule_queue_poll()

    def _render_frame_on_label(self, bgr_frame: np.ndarray, label: tk.Label, attr_name: str) -> None:
        """Convert BGR frame to PhotoImage while preserving aspect ratio."""
        target_w = max(label.winfo_width() - 8, 320)
        target_h = max(label.winfo_height() - 8, 240)

        h, w = bgr_frame.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(image=pil_img)
        setattr(self, attr_name, photo)
        label.configure(image=photo, text="")

    # ------------------------------------------------------------------
    # Capture, History, Gallery & Settings Actions
    # ------------------------------------------------------------------
    def manual_capture(self) -> None:
        """Capture and log a snapshot immediately, independent of auto-capture."""
        if not self.camera.is_running or self._current_frame is None:
            messagebox.showinfo("Manual Capture", "Start the camera before taking a manual capture.")
            return

        try:
            with self._io_lock:
                saved_path = self.capture_manager.capture_manual(self._current_frame)
                self.event_logger.log_event(saved_path)
            self._refresh_statistics()
            if self._current_page == "history":
                self._refresh_history_table()
            self.header_app_status_var.set("Status: Snapshot Saved")
        except IOError as exc:
            logger.error("Manual capture failed: %s", exc)
            messagebox.showerror("Capture Failed", str(exc))

    def _on_auto_capture_toggled(self) -> None:
        self.capture_manager.set_auto_capture(self.auto_capture_var.get())

    def _on_show_mask_toggled(self) -> None:
        self._show_mask = bool(self.show_mask_var.get())

    def _on_settings_changed(self) -> None:
        try:
            confirm = int(self.confirm_frames_var.get())
        except (ValueError, tk.TclError):
            confirm = DEFAULT_CONFIRMATION_FRAMES

        roi: Optional[Tuple[int, int, int, int]] = None
        if self.roi_enabled_var.get():
            try:
                roi = (
                    int(self.roi_x_var.get()),
                    int(self.roi_y_var.get()),
                    max(20, int(self.roi_w_var.get())),
                    max(20, int(self.roi_h_var.get())),
                )
            except (ValueError, tk.TclError):
                roi = None

        self.detector.update_settings(
            threshold_value=int(self.threshold_var.get()),
            min_area=int(self.min_area_var.get()),
            confirmation_frames=confirm,
            roi=roi,
            clear_roi=not self.roi_enabled_var.get(),
        )
        self.capture_manager.set_cooldown(float(self.cooldown_var.get()))

        try:
            self.capture_manager.set_max_stored_images(int(self.max_storage_var.get()))
        except (ValueError, tk.TclError):
            pass

    def reset_settings_to_default(self) -> None:
        self.threshold_var.set(DEFAULT_THRESHOLD)
        self.min_area_var.set(DEFAULT_MIN_AREA)
        self.cooldown_var.set(DEFAULT_CAPTURE_INTERVAL)
        self.confirm_frames_var.set(DEFAULT_CONFIRMATION_FRAMES)
        self.roi_enabled_var.set(False)
        self.max_storage_var.set(DEFAULT_MAX_STORED_IMAGES)
        self._on_settings_changed()

    def _refresh_statistics(self) -> None:
        events = self.event_logger.get_events()
        today = datetime.now().strftime("%Y-%m-%d")
        today_count = sum(1 for ev in events if ev.date == today)

        self.stat_total_events_var.set(str(len(events)))
        self.stat_today_events_var.set(str(today_count))

        stored = self.capture_manager.get_stored_image_count()
        limit = self.capture_manager.max_stored_images
        warn = " (Limit Reached!)" if stored >= limit else ""
        self.storage_status_var.set(f"Stored: {stored} / {limit} images{warn}")

        self.overview_recent_list.delete(0, tk.END)
        for ev in reversed(events[-8:]):
            name = Path(ev.image_path).name
            self.overview_recent_list.insert(tk.END, f"#{ev.event_id} | {ev.date} {ev.time} | {name}")

    def filter_events(self, search_text: str = "", date_filter: str = "All Dates") -> List[MotionEvent]:
        """Filter logged events by search text and optional date."""
        events = self.event_logger.get_events(newest_first=True)
        query = search_text.strip().lower()
        filtered: List[MotionEvent] = []
        for ev in events:
            if date_filter and date_filter != "All Dates" and ev.date != date_filter:
                continue
            if query:
                haystack = f"{ev.event_id} {ev.date} {ev.time} {Path(ev.image_path).name}".lower()
                if query not in haystack:
                    continue
            filtered.append(ev)
        return filtered

    def _refresh_history_table(self) -> None:
        all_events = self.event_logger.get_events()
        dates = sorted({ev.date for ev in all_events}, reverse=True)
        self.date_combo.configure(values=["All Dates"] + dates)
        if self.date_filter_var.get() not in ["All Dates"] + dates:
            self.date_filter_var.set("All Dates")

        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        self._history_path_map.clear()

        filtered = self.filter_events(self.search_var.get(), self.date_filter_var.get())
        for ev in filtered:
            iid = str(ev.event_id)
            self._history_path_map[iid] = ev.image_path
            self.history_tree.insert(
                "",
                "end",
                iid=iid,
                values=(ev.event_id, ev.date, ev.time, Path(ev.image_path).name),
            )

    def _view_selected_event_image(self) -> None:
        selected = self.history_tree.selection()
        if not selected:
            messagebox.showinfo("View Image", "Select an event row first.")
            return
        img_path = Path(self._history_path_map.get(selected[0], ""))
        self._open_image_modal(img_path)

    def _open_image_modal(self, img_path: Path) -> None:
        if not img_path.exists():
            messagebox.showwarning("Image Not Found", f"File does not exist:\n{img_path}")
            return

        modal = tk.Toplevel(self.root)
        modal.title(f"Preview — {img_path.name}")
        modal.configure(bg=COLORS["bg_root"])
        modal.geometry("760x580")

        pil_img = Image.open(img_path)
        pil_img.thumbnail((720, 500), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_img)

        lbl = tk.Label(modal, image=photo, bg=COLORS["bg_root"])
        lbl.image = photo
        lbl.pack(expand=True, padx=16, pady=12)

        tk.Label(
            modal,
            text=str(img_path),
            bg=COLORS["bg_root"],
            fg=COLORS["text_secondary"],
            font=("Consolas", 9),
        ).pack(pady=(0, 12))

    def _refresh_gallery(self) -> None:
        for widget in self.gallery_inner.winfo_children():
            widget.destroy()
        self._gallery_photos.clear()
        self._refresh_statistics()

        events = self.event_logger.get_events(newest_first=True)
        existing = [(ev, Path(ev.image_path)) for ev in events if Path(ev.image_path).exists()]

        if not existing:
            tk.Label(
                self.gallery_inner,
                text="No captured images found yet.\nStart the camera or take a Manual Capture to see snapshots here.",
                bg=COLORS["bg_card"],
                fg=COLORS["text_secondary"],
                font=("Segoe UI", 11),
                pady=60,
                padx=40,
            ).pack(expand=True)
            return

        cols = 4
        for idx, (ev, path) in enumerate(existing[:40]):
            r, c = divmod(idx, cols)
            card = tk.Frame(
                self.gallery_inner,
                bg=COLORS["bg_card_alt"],
                highlightbackground=COLORS["border"],
                highlightthickness=1,
                padx=8,
                pady=8,
            )
            card.grid(row=r, column=c, padx=8, pady=8, sticky="n")

            try:
                img = Image.open(path)
                img.draft("RGB", (200, 150))
                img.thumbnail((200, 150), Image.Resampling.BILINEAR)
                photo = ImageTk.PhotoImage(img)
                self._gallery_photos.append(photo)
                thumb = tk.Label(card, image=photo, bg=COLORS["bg_input"], cursor="hand2")
                thumb.pack()
                thumb.bind("<Button-1>", lambda _e, p=path: self._open_image_modal(p))
            except Exception as exc:
                logger.warning("Gallery thumbnail error for %s: %s", path, exc)
                tk.Label(card, text="Preview Error", bg=COLORS["bg_input"], fg=COLORS["status_red"]).pack()

            tk.Label(
                card,
                text=f"#{ev.event_id}  {ev.date} {ev.time}",
                bg=COLORS["bg_card_alt"],
                fg=COLORS["text_primary"],
                font=("Segoe UI", 8, "bold"),
            ).pack(pady=(6, 0))

    def _prompt_cleanup_oldest(self) -> None:
        count = self.capture_manager.get_stored_image_count()
        limit = self.capture_manager.max_stored_images
        if count <= limit:
            messagebox.showinfo(
                "Storage Clean",
                f"Stored images ({count}) are within your limit ({limit}). Nothing to clean.",
            )
            return

        to_remove = count - limit
        if messagebox.askyesno(
            "Confirm Cleanup",
            f"Delete the {to_remove} oldest captured image(s) to stay within the {limit}-image limit?",
        ):
            deleted = self.capture_manager.cleanup_oldest_images(keep_count=limit)
            self._refresh_gallery()
            messagebox.showinfo("Cleanup Complete", f"Deleted {deleted} oldest image(s).")

    def export_csv_report(self) -> None:
        dest = filedialog.asksaveasfilename(
            title="Export Motion History CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="motionwatch_report.csv",
        )
        if not dest:
            return
        try:
            self.event_logger.export_csv(Path(dest))
            messagebox.showinfo("Export Complete", f"Motion history exported to:\n{dest}")
        except (IOError, OSError) as exc:
            logger.error("CSV export error: %s", exc)
            messagebox.showerror("Export Error", str(exc))

    def open_captures_folder(self) -> None:
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(CAPTURES_DIR))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(CAPTURES_DIR)])
            else:
                subprocess.Popen(["xdg-open", str(CAPTURES_DIR)])
        except Exception as exc:
            messagebox.showerror("Folder Error", f"Could not open captures folder:\n{exc}")

    # ------------------------------------------------------------------
    # Helpers & Shutdown
    # ------------------------------------------------------------------
    def _make_button(self, parent: tk.Widget, text: str, command, bg_color: str) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg_color,
            fg=COLORS["text_primary"],
            activebackground=COLORS["accent_blue_hover"],
            activeforeground=COLORS["text_primary"],
            relief="flat",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        )

    def _start_clock(self) -> None:
        self.header_clock_var.set(datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))
        self._clock_after_id = self.root.after(1000, self._start_clock)

    def on_close(self) -> None:
        """Safely stop worker thread, release camera, and cancel callbacks."""
        if self._clock_after_id is not None:
            self.root.after_cancel(self._clock_after_id)
            self._clock_after_id = None
        self.stop_camera()
        self.root.destroy()
