"""
Automated unit tests for EventLogger.
"""

from pathlib import Path
import tempfile
import unittest

from app.event_logger import EventLogger


class TestEventLogger(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.temp_dir.name)
        self.log_path = self.base / "logs" / "motion_events.csv"
        self.logger = EventLogger(log_file=self.log_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_sequential_ids_and_persistence(self) -> None:
        ev1 = self.logger.log_event(self.base / "img1.jpg")
        ev2 = self.logger.log_event(self.base / "img2.jpg")
        self.assertEqual((ev1.event_id, ev2.event_id), (1, 2))

        reloaded = EventLogger(log_file=self.log_path)
        ev3 = reloaded.log_event(self.base / "img3.jpg")
        self.assertEqual(ev3.event_id, 3)
        self.assertEqual(reloaded.get_total_events(), 3)

    def test_corrupted_rows_are_skipped_without_destroying_valid_data(self) -> None:
        self.logger.log_event(self.base / "valid1.jpg")
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write("bad_id,2026-12-25,12:00:00,bad.jpg\n")
            f.write("incomplete,row\n")

        reloaded = EventLogger(log_file=self.log_path)
        events = reloaded.get_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, 1)

    def test_export_csv_appends_extension_and_copies_data(self) -> None:
        self.logger.log_event(self.base / "img1.jpg")
        exported = self.logger.export_csv(self.base / "exports" / "report")
        self.assertEqual(exported.suffix, ".csv")
        self.assertTrue(exported.exists())


if __name__ == "__main__":
    unittest.main()
