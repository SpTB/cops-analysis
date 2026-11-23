"""Shared open-ended date bounds, with no raw-data or MATLAB dependency."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import sessionio


class DateRangeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.add("lychee", "2026.07.17")
        self.add("lychee", "2026.07.29")

    def add(self, animal, date, task="experimental", filename="ly_10.00.mat"):
        path = self.root/animal/date/task
        path.mkdir(parents=True, exist_ok=True)
        (path/filename).touch()

    def test_none_empty_whitespace_are_open(self):
        for end in (None, "", "   "):
            self.assertEqual(sessionio.resolve_date_range(self.root, "lychee", "2026.07.17", end),
                             ("2026.07.17", "2026.07.29"))

    def test_new_dates_are_seen_on_rerun(self):
        before = sessionio.resolve_date_range(self.root, "lychee", "2026.07.17")
        self.add("lychee", "2026.08.05")
        after = sessionio.resolve_date_range(self.root, "lychee", "2026.07.17")
        self.assertEqual(before[1], "2026.07.29")
        self.assertEqual(after[1], "2026.08.05")

    def test_explicit_single_day_needs_no_discovery(self):
        self.assertEqual(sessionio.resolve_date_range(self.root/"nonexistent", "lychee", "2026.07.17", "2026.07.17"),
                         ("2026.07.17", "2026.07.17"))

    def test_both_animals_and_tasks_can_have_different_latest_dates(self):
        self.add("kaki", "2026.08.05")
        self.add("lychee", "2026.09.30", "rewSwitches")
        self.assertEqual(sessionio.resolve_date_range(self.root, "both", "2026.07.17")[1], "2026.08.05")
        self.assertEqual(sessionio.resolve_date_range(self.root, "lychee", "2026.07.17", source_folder=("experimental", "rewSwitches"))[1], "2026.09.30")
        self.assertEqual(sessionio.resolve_date_range(self.root, "lychee", "2026.07.17", source_folder="rewSwitches")[1], "2026.09.30")

    def test_empty_dates_and_non_raw_mat_files_are_ignored(self):
        (self.root/"lychee/2026.08.06/experimental").mkdir(parents=True)
        for filename in ("dailyLog.mat", "EyeCal.mat", "ly_modelling_processed.mat", "hmm_predictions.mat"):
            self.add("lychee", "2026.08.07", filename=filename)
        self.assertEqual(sessionio.resolve_date_range(self.root, "lychee", "2026.07.17")[1], "2026.07.29")

    def test_reversed_or_unavailable_range_is_not_silently_a_single_day(self):
        with self.assertRaises(ValueError):
            sessionio.resolve_date_range(self.root, "lychee", "2026.08.01", "2026.07.17")
        with self.assertRaises(FileNotFoundError):
            sessionio.resolve_date_range(self.root, "lychee", "2026.08.01", None)

    def test_empty_lower_bound_uses_earliest_available(self):
        self.assertEqual(sessionio.resolve_date_range(self.root, "lychee", None, None), ("2026.07.17", "2026.07.29"))


if __name__ == "__main__":
    unittest.main()
