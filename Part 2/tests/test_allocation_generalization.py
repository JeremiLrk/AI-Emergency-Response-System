"""Frozen robustness reporting checks."""
import unittest
from experiments.allocation.generalization_reports import paired_aggregate, rates


class RobustnessReportingTests(unittest.TestCase):
    def test_rates_keep_priority_denominators(self):
        """Check that rates keep priority denominators."""
        row = dict(critical_on_time=2, critical_released=5, high_on_time=3, high_released=4,
                   medium_on_time=0, medium_released=0, low_on_time=1, low_released=4,
                   on_time=6, released=13)
        self.assertEqual(rates(row), dict(critical_rate=40., high_rate=75., medium_rate=None,
                                         low_rate=25., total_rate=600/13))

    def test_overtime_counts_lower_as_win(self):
        """In paired results, fewer overtime seconds count as a win."""
        rows = [dict(cohort="held-out", workload=1., reference="strict", overtime_seconds_base=60,
                     overtime_seconds_delta=delta) for delta in (-10, 0, 20)]
        from experiments.allocation.generalization_reports import METRICS
        for row in rows:
            row.update({f"{metric}_delta": None for metric in METRICS if metric != "overtime_seconds"})
        item, = paired_aggregate(rows, "all")
        self.assertEqual((item["wins"], item["ties"], item["losses"]), (1, 1, 1))
        self.assertEqual(item["absolute_difference"], 10)
