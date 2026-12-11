"""Directed diversion and local complete-team bounds used by Experiment 9A."""

from math import inf
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from emergency_response.relocation import RelocationRecord
from emergency_response.search import Route
from experiments.late_admission.common import generator
from experiments.relocation.spatial.bottlenecks import Trace, audit, diversion_point, provider_times, road_steps
from experiments.relocation.spatial.heuristic_workflow import evaluation


class BottleneckTests(unittest.TestCase):
    def test_next_node_uses_directed_road_costs_and_exact_boundaries(self):
        """Check that next node uses directed road costs and exact boundaries."""
        edges = {"N1": [SimpleNamespace(target="N2", road_id="12", seconds=40)],
                 "N2": [SimpleNamespace(target="N3", road_id="23", seconds=50)],
                 "N3": [SimpleNamespace(target="N4", road_id="34", seconds=30)],
                 "N4": [SimpleNamespace(target="N5", road_id="45", seconds=60)]}
        move = RelocationRecord("R", 1000, Route(
            ("N1", "N2", "N3", "N4", "N5"), ("12", "23", "34", "45"), 180), 1180)
        steps = road_steps(move, SimpleNamespace(neighbors=edges.__getitem__))
        self.assertEqual(diversion_point(move, steps, 1000), ("N1", 1000))
        self.assertEqual(diversion_point(move, steps, 1040), ("N2", 1040))
        self.assertEqual(diversion_point(move, steps, 1060), ("N3", 1090))
        self.assertEqual(diversion_point(move, steps, 1090), ("N3", 1090))
        self.assertEqual(diversion_point(move, steps, 1170), ("N5", 1180))

    def test_complete_team_requires_every_skill(self):
        """Check that complete team requires every skill."""
        incident = SimpleNamespace(required_capabilities={"Medical emergency", "Rescue"})
        medical = SimpleNamespace(capabilities={"Medical emergency"}, arrival=6)
        rescue = SimpleNamespace(capabilities={"Rescue"}, arrival=10)
        both = SimpleNamespace(capabilities={"Medical emergency", "Rescue"}, arrival=12)
        fastest = provider_times(incident, (medical, rescue, both), lambda r: r.arrival)
        self.assertEqual(max(fastest.values()), 10)
        missing = provider_times(incident, (medical,), lambda r: r.arrival)
        self.assertEqual(max(missing.values()), inf)

    def test_strict_trace_reproduces_validated_generated_day(self):
        """Check that strict trace reproduces validated generated day."""
        with TemporaryDirectory() as root:
            training, validation = Path(root) / "training", Path(root) / "validation"
            generator.write_scenario(training, seed=311, demand_scale=0.1)
            generator.write_scenario(validation, seed=1993, split="validation", demand_scale=0.1)
            plain = evaluation(validation, [training], [training], "strict")
            trace = Trace()
            observed = evaluation(validation, [training], [training], "strict", simulator=trace.simulate)
            for record in (plain, observed):
                del record["wall_seconds"]
            self.assertEqual(plain, observed)
            evidence = audit(trace, "strict")
            self.assertEqual(len(evidence["incidents"]), observed["unhandled"])
            self.assertTrue(all(i["observed_decisions"] for i in evidence["incidents"]))
            self.assertGreater(len(evidence["movement"]), 0)
            self.assertEqual(evidence["opportunities"], [])
