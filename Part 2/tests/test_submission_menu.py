"""Checks of the one-day menu and the source of the published statistics."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from emergency_response import cli_menu
from experiments.allocation.menu import existing_day, saved, select
from experiments.allocation.saved_results import allocation_summary, comparison_rows, strict_differences


class SubmissionMenuTests(unittest.TestCase):
    def test_select_recovers_from_invalid_input(self):
        """Show an error for an unknown choice, then accept the next valid answer."""
        with patch("builtins.input", side_effect=["wrong", "2"]), redirect_stdout(StringIO()) as output:
            value = select("Choose a test option", {"1": "A", "2": "B"})
        self.assertEqual(value, "2")
        self.assertIn("one of the listed choices", output.getvalue())

    def test_browse_batch_by_seed_and_scenario_number(self):
        """Choose a demand dataset and seed, then select a day without listing every scenario."""
        with TemporaryDirectory() as work:
            root = Path(work)
            seed = root / "AllocationGeneralization/load-1.00/seed-3433"
            for index in range(1, 21):
                scenario = seed / f"Scenario{index}"
                scenario.mkdir(parents=True)
                for name in ("incidents.csv", "shifts.csv"):
                    (scenario / name).touch()
            with (patch.object(cli_menu, "PART2_GENERATED", root),
                  patch("builtins.input", side_effect=["1", "3433", "1", "16"]),
                  redirect_stdout(StringIO()) as output):
                self.assertEqual(existing_day(), seed / "Scenario16")
            self.assertNotIn("Scenario20", output.getvalue())

    def test_report_values_and_relative_differences(self):
        """Check saved CSV rows against all four absolute comparison rows in the submitted report."""
        _, rows = allocation_summary("generalization")
        report = [row for row in rows if row["cohort"] == "generalization" and float(row["workload"]) == 1]
        self.assertEqual(list(comparison_rows(report)), [
            ("Strict CSP", "1765", "5450", "20125", "387.19"),
            ("Fixed scarcity", "1813", "5485", "20214", "395.62"),
            ("Fixed spatial", "1808", "5495", "20211", "391.04"),
            ("RL", "1838", "5479", "20239", "398.70"),
        ])
        self.assertEqual(list(strict_differences(report, "learned-shared-common-12"))[0][2:],
                         ["+73", "+29", "+114", "+2.97%"])
        with patch("builtins.input", return_value="1"), redirect_stdout(StringIO()) as output:
            saved()
        self.assertIn("25,833 incidents", output.getvalue())
        self.assertIn("Absolute counts", output.getvalue())
