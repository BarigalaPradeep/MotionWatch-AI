"""
MotionWatch AI - Event Logger
=============================
Maintains a persistent CSV log of captured motion events
(event_id, date, time, image_path) and supports reading and exporting history.
Handles malformed or corrupted CSV rows gracefully without destroying valid data.
"""

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import shutil
from typing import List, Optional

from app.app_logger import get_app_logger
from app.config import LOG_FILE_PATH

logger = get_app_logger()
CSV_HEADERS = ["event_id", "date", "time", "image_path"]


@dataclass
class MotionEvent:
    """Represents a single logged motion capture event."""

    event_id: int
    date: str
    time: str
    image_path: str


class EventLogger:
    """Reads, writes, and exports motion detection events in CSV format."""

    def __init__(self, log_file: Path = LOG_FILE_PATH) -> None:
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_log_file()
        self._next_event_id = self._compute_next_event_id()

    def _ensure_log_file(self) -> None:
        """Create the CSV file with headers if it does not exist or is empty."""
        if not self.log_file.exists() or self.log_file.stat().st_size == 0:
            with self.log_file.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_HEADERS)

    def _compute_next_event_id(self) -> int:
        """Determine the next sequential event ID from existing CSV rows."""
        events = self.get_events()
        if not events:
            return 1
        return max(event.event_id for event in events) + 1

    def log_event(
        self, image_path: Path, timestamp: Optional[datetime] = None
    ) -> MotionEvent:
        """Append a new motion event to the CSV file and return it."""
        self._ensure_log_file()
        now = datetime.now() if timestamp is None else timestamp

        event = MotionEvent(
            event_id=self._next_event_id,
            date=now.strftime("%Y-%m-%d"),
            time=now.strftime("%H:%M:%S"),
            image_path=str(image_path),
        )

        with self.log_file.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [event.event_id, event.date, event.time, event.image_path]
            )

        self._next_event_id += 1
        return event

    def get_events(
        self, limit: Optional[int] = None, newest_first: bool = False
    ) -> List[MotionEvent]:
        """Load logged motion events from CSV, skipping malformed rows safely."""
        if not self.log_file.exists():
            return []

        events: List[MotionEvent] = []
        try:
            with self.log_file.open("r", newline="", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        event_id = int(row["event_id"])
                        date_val = str(row["date"]).strip()
                        time_val = str(row["time"]).strip()
                        img_val = str(row["image_path"]).strip()
                        if not date_val or not time_val or not img_val:
                            continue
                        events.append(
                            MotionEvent(
                                event_id=event_id,
                                date=date_val,
                                time=time_val,
                                image_path=img_val,
                            )
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
        except (csv.Error, OSError) as exc:
            logger.warning("Error reading CSV log %s: %s", self.log_file, exc)
            return events

        if newest_first:
            events.reverse()
        if limit is not None:
            return events[:limit]
        return events

    def get_total_events(self) -> int:
        """Return total number of valid logged motion events."""
        return len(self.get_events())

    def export_csv(self, destination_path: Path) -> Path:
        """Copy the current CSV event log to a user-selected export path."""
        self._ensure_log_file()
        dest = Path(destination_path)
        if dest.suffix.lower() != ".csv":
            dest = dest.with_suffix(".csv")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.log_file, dest)
        return dest
