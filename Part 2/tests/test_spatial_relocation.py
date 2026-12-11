"""Small deterministic tests for spatial analysis and safe live observations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace as Record

import numpy as np

from emergency_response.relocation import TravelTimes
from experiments.late_admission.common import generator
from experiments.relocation.spatial.geometry import grid, grid_index, immediate_supply, partition
from experiments.relocation.spatial.heuristic_workflow import POLICIES, demand_weights, evaluation
from experiments.relocation.spatial.prediction import (
    DayCounts, capture_weights, history_model, recent_counts, score_day,
)


def incident(timestamp, location="A", priority="Critical", skills=("Rescue", "Medical emergency")):
    return Record(timestamp=timestamp, location=location, priority=priority, required_capabilities=skills)


class SpatialTests(unittest.TestCase):
    def setUp(self):
        edges = {"A": [Record(target="B", seconds=120)],
                 "B": [Record(target="C", seconds=40)], "C": []}
        self.times = TravelTimes(Record(neighbors=edges.__getitem__))
        self.nodes = [Record(id=name, x=x, y=y) for name, x, y in (("A", 0, 0), ("B", 3, 3), ("C", 9, 9))]
        self.regions = partition("toy", (0, 1), {"A": 0, "B": 0, "C": 1}, self.times)

    def test_grid_edges_empty_cells_and_staging(self):
        """Assign boundary nodes to cells consistently, allow empty cells, and stage only at road nodes."""
        region = grid(self.nodes, 3, self.times)
        self.assertEqual(region.assignment, {"A": (0, 0), "B": (1, 1), "C": (2, 2)})
        self.assertEqual(len(region.members), 9)
        self.assertEqual(sum(not nodes for nodes in region.members.values()), 6)
        self.assertEqual(region, grid(list(reversed(self.nodes)), 3, self.times))
        self.assertTrue(all(node in region.members[area] for area, node in region.staging.items()))
        self.assertEqual(grid_index(0, -3, 3, 2), 1)
        with self.assertRaises(ValueError):
            grid_index(10, 0, 9, 3)

    def test_directed_access_and_available_distinct_supply(self):
        """Measure accessibility by directed routes and count each available responder once."""
        self.assertEqual(self.times.seconds("A", "C"), 160)
        self.assertEqual(self.times.seconds("C", "A"), float("inf"))
        workers = [Record(can_dispatch=True, location="A", capabilities={"Rescue", "Medical emergency"}),
                   Record(can_dispatch=False, location="C", capabilities={"Rescue"}),
                   Record(can_dispatch=True, location="B", capabilities={"Other"})]
        supply = immediate_supply(workers, "C", self.times, 160, ("Rescue", "Medical emergency"))
        self.assertEqual((supply["responders"], supply["relevant_responders"]), (2, 1))
        self.assertTrue(supply["complete_coverage"])
        self.assertFalse(immediate_supply(workers, "C", self.times, 159, ("Rescue",))["complete_coverage"])

    def test_recent_window_priority_capability_and_unreleased_fields(self):
        """Filter recent released calls by time, priority and capability without reading future calls."""
        class Future:
            timestamp = 101

            def __getattr__(self, field):
                raise AssertionError(f"Accessed unreleased {field}")

        observed = [incident(80), incident(90, "C", "High"), incident(100), Future()]
        self.assertEqual(recent_counts(observed, 100, 20, self.regions.assignment), {0: 1, 1: 1})
        self.assertEqual(recent_counts(observed, 100, 20, self.regions.assignment, "critical"), {0: 1})
        self.assertEqual(recent_counts(observed, 100, 20, self.regions.assignment, "skill/Rescue"), {0: 1, 1: 1})
        weights = demand_weights(iter(observed), 100, self.regions, {"critical": [.5, .5], "all": [.5, .5]})
        np.testing.assert_allclose(weights, [[.75, .25], [7/12, 5/12]])

    def test_offline_future_changes_targets_without_changing_past_counts(self):
        """Changing future calls affects offline forecast targets while leaving observed demand counts unchanged."""
        labels = ("all", "critical")
        history = history_model([[incident(3500)]], self.regions, labels)
        recent = [incident(3500)]
        a, b = recent + [incident(3700)], recent + [incident(3700, "C")]
        ticks = np.array([3600])
        np.testing.assert_array_equal(DayCounts(a, self.regions, labels).between(ticks-900, ticks),
                                      DayCounts(b, self.regions, labels).between(ticks-900, ticks))
        rows = list(score_day(a, self.regions, labels, history, ticks=ticks))
        self.assertEqual(rows, list(score_day(list(reversed(a)), self.regions, labels, history, ticks=ticks)))
        self.assertNotEqual(rows, list(score_day(b, self.regions, labels, history, ticks=ticks)))
        sizes = np.array([2, 1])
        self.assertAlmostEqual(float(np.sum(capture_weights(np.array([.5, .5]), sizes) * sizes)), .6)

    def test_evaluation_validates_all_policies_on_generated_inputs(self):
        """Check that evaluation validates all policies on generated inputs."""
        with TemporaryDirectory() as root:
            training = Path(root) / "training"
            validation = Path(root) / "validation"
            generator.write_scenario(training, seed=311, demand_scale=0.1)
            released = generator.write_scenario(validation, seed=1993, split="validation", demand_scale=0.1)
            self.assertGreater(released, 0)
            for policy in POLICIES:
                with self.subTest(policy=policy):
                    # evaluation runs both the real simulator and the independent plan validator.
                    row = evaluation(validation, [training], [training], policy)
                    self.assertEqual(row["released"], released)
                    self.assertEqual(row["on_time"] + row["late"] + row["unhandled"], released)
                    self.assertAlmostEqual(row["total_occupied_seconds"],
                                           row["incident_seconds"] + row["relocation_seconds"])
                    self.assertAlmostEqual(row["utilization_percent"],
                                           100 * row["occupied_on_duty_seconds"] / row["scheduled_seconds"])
                    if policy == "strict":
                        self.assertEqual((row["moves"], row["relocation_seconds"], row["relocation_distance"]),
                                         (0, 0, 0))
                    else:
                        self.assertEqual(row["moves"], row["decisions"].get("moves", 0))
