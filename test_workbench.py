import csv
import tempfile
import unittest
from pathlib import Path

from active import STRATEGIES, compare
from label import session


class WorkbenchTests(unittest.TestCase):
    def test_comparison_is_repeatable_under_equal_budgets(self):
        curves, labels = compare(42, 14)
        self.assertEqual((curves, labels), compare(42, 14))
        for strategy in STRATEGIES:
            ids = [item["record_id"] for item in labels if item["strategy"] == strategy]
            self.assertEqual(len(ids), 14)
            self.assertEqual(len(set(ids)), 14)
            self.assertEqual(curves[strategy][-1]["labels"], 14)

    def test_keyboard_session_exports_human_and_seed_provenance(self):
        entries = iter(["invalid", "2", "s", "q"])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "labels.csv"
            session(42, 8, target, read=lambda _: next(entries), emit=lambda _: None)
            with target.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([item["source"] for item in rows], ["synthetic seed"] * 3 + ["human"])
            self.assertEqual(rows[-1]["label"], "billing")
