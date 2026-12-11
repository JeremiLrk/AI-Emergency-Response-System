"""Lightweight tests for reporting and workflow guards, with no simulator runs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.late_admission.archive import historical_report
from experiments.late_admission.catalog import PRIORITIES, SEED_FITS
from experiments.late_admission.launcher import checkout_lock
from experiments.late_admission.common import DaySpec
from experiments.late_admission.evaluation import FIXED, Policy, evaluation_report, paired_rows, raw_entry, summarize_records, variation
from experiments.late_admission.fits import fit_path


def record(responses, on_time, occupied, scheduled, *, policy="preserve"):
    samples = [{"response_seconds": value, "on_time": timely, "lateness_seconds": 5 if not timely else 0}
               for value, timely in zip(responses, on_time)]
    count, timely_count = len(responses), sum(on_time)
    return {
        "policy": policy, "model": None, "model_path": None, "generator_seed": 137, "demand_scale": 1.0,
        "evaluation_split": "validation", "performance_samples": samples, "wall_seconds": 1.0,
        "actions": None,
        "statistics": {"total_incidents": count + 1,
                       "priority_outcomes": {
                           p: dict(released=count + 1, on_time=timely_count, late=count - timely_count, unhandled=1)
                           if p == "Critical" else dict(released=0, on_time=0, late=0, unhandled=0)
                           for p in PRIORITIES},
                       "workload": dict(occupied_seconds=occupied, occupied_on_duty_seconds=occupied,
                                        overtime_seconds=0, late_incident_seconds=0, scheduled_seconds=scheduled)},
    }


class WorkflowTests(unittest.TestCase):
    def test_comparison_exports_complete_csv_set_from_records(self):
        """Build the expected comparison CSVs from recorded evaluation rows."""
        names = (*FIXED, "learned_s57")
        records = [dict(record([1], [True], 2, 4, policy=name), scenario="Scenario97", day_index=0,
                        input_signature="checked", optional_decisions=[]) for name in names]
        with TemporaryDirectory() as work:
            output = Path(work)
            evaluation_report(7, records, output)
            expected = {"experiment7_generalization", "experiment7_per_day", "experiment7_per_seed",
                        "experiment7_priority", "experiment7_workload", "experiment7_optional_decisions",
                        "experiment7_paired_differences", "experiment7_variability"}
            self.assertEqual({file.stem for file in output.glob("*.csv")}, expected)
            self.assertTrue((output / "evaluation.json").is_file())

    def test_pooled_metrics_and_utilization_use_original_denominators(self):
        """Check that pooled metrics and utilization use original denominators."""
        rows = [record([100], [False], 5, 10), record([1] * 19, [True] * 19, 9, 90)]
        summary = summarize_records(rows)
        self.assertEqual(summary["p90_response_seconds"], 1)
        self.assertAlmostEqual(summary["average_response_seconds"], 119 / 20)
        self.assertEqual(summary["on_time_average_response_seconds"], 1)
        self.assertEqual(summary["mean_lateness_seconds"], 5)
        self.assertEqual(summary["utilization_percent"], 14)
        self.assertEqual(summary["original_reward"], 19 * 12 + 2)
        self.assertEqual(summary["critical36_reward"], 19 * 36 + 2)
        self.assertIsNone(summary["action_accept"])

    def test_pairing_uses_seed_day_and_scale(self):
        """Check that pairing uses seed day and scale."""
        rows = []
        for seed, scale, times in ((42, 1, 2), (101, 1, 0), (42, 1.25, 1)):
            for policy in (*FIXED, "learned"):
                base = 1 if policy in FIXED else times
                rows.append(dict(policy=policy, generator_seed=seed, demand_scale=scale, day_index=0,
                                 scenario="Scenario1", evaluation_split="validation", critical_on_time=base,
                                 original_reward=base, critical36_reward=base, handled=base,
                                 on_time=base, late=0, unhandled=2-base, overtime_responder_hours=0))
        pairs = paired_rows(rows)
        self.assertEqual(len(pairs), 3 * len(FIXED))
        outcomes = [r for r in variation(pairs) if r["reference"] == "preserve" and r["generator_seed"] is None
                    and r["metric"] == "critical_on_time_delta" and r["demand_scale"] == 1][0]
        self.assertEqual((outcomes["improved"], outcomes["matched"], outcomes["worsened"]), (1, 0, 1))

    def test_reproduction_path_never_uses_historical_model(self):
        """A training reproduction uses its own model path, leaving the historical model available."""
        with TemporaryDirectory() as work:
            self.assertEqual(fit_path(SEED_FITS[0], Path(work)),
                             Path(work) / "models" / SEED_FITS[0].run)
            self.assertNotEqual(fit_path(SEED_FITS[0]), fit_path(SEED_FITS[0], Path(work)))

    def test_historical_reports_include_all_completed_experiments(self):
        # The archive checks both the saved CSVs and their supporting file fingerprints.
        """Each completed experiment has a report in the historical manifest."""
        for number in range(1, 8):
            with self.subTest(number=number):
                self.assertTrue(historical_report(number).is_file())
        self.assertIsNone(historical_report(8))

    def test_checkout_lock_releases_after_failure(self):
        # A concurrent launcher cannot enter, and the next run can acquire the lock.
        """Check that checkout lock releases after failure."""
        with TemporaryDirectory() as work, patch("experiments.late_admission.launcher.OUTPUT", Path(work)):
            with checkout_lock():
                with self.assertRaises(RuntimeError), checkout_lock():
                    self.fail("A second workflow acquired the checkout lock")
            with checkout_lock():
                self.assertTrue((Path(work) / ".workflow.lock").exists())

    def test_round_zero_reuses_preserve_without_invoking_simulator(self):
        """The round-zero checkpoint can reuse the recorded preserve assessment without running the simulator."""
        spec = DaySpec(Path("Scenario1"), 137, "validation", 0, 1.0, "input-hash")
        model = dict(best_round=0, weights=[0.0] * 61, optional_work_limit=.03)
        source = {"signature": "anchor", "runtime": {"simulation_seconds": 1.0}, "wall_seconds": 2.0}
        with TemporaryDirectory() as work:
            out = Path(work) / "learned_s83"
            with (patch("experiments.late_admission.evaluation.load_checkpoint", return_value=(model, None, None)),
                  patch("experiments.late_admission.evaluation.evaluate_policy", side_effect=AssertionError("must reuse preserve"))):
                result = raw_entry(spec, None, Policy("learned_s83", Path("model.json")), out, preserve=source)
                self.assertEqual(raw_entry(spec, None, Policy("learned_s83", Path("model.json")), out,
                                           preserve=source), result)
            self.assertEqual(result["reused_from"], "anchor")
            self.assertIsNone(result["wall_seconds"])


if __name__ == "__main__":
    unittest.main()
