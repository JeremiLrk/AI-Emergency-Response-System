"""Portfolio validity, learning arithmetic and real independent replays."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from emergency_response.learning.allocation.learner import AllocationQ
from emergency_response.learning.allocation.policy import Scores, action_features, scan_substitutions
from emergency_response.learning.relocation.training import ROAD_CONFIG, SOLVER
from experiments.allocation.study import forecast, load_checkpoint, run_day
from experiments.relocation.spatial.geometry import Regions
from experiments.late_admission.common import generator


def team(incident, response, *members):
    return SimpleNamespace(incident_id=incident, response_time=response, occupation_time=response+10,
                           on_time=True, members=tuple(SimpleNamespace(responder_id=m) for m in members))


class CapabilityAllocationTests(unittest.TestCase):
    def test_substitution_preserves_incidents_and_excludes_conflicts(self):
        """Check that substitution preserves incidents and excludes conflicts."""
        normal = (team("x", 5, "a"), team("y", 10, "b"))
        feasible = team("x", 65, "c")
        options = (*normal, feasible, team("x", 64, "b"), team("y", 71, "c"), team("z", 1, "c"))
        self.assertEqual(list(scan_substitutions(normal, options)), [(feasible, normal[1])])

    def test_scarcity_and_features_use_dispatchable_providers(self):
        """Check that scarcity and features use free, on-duty responders with the skill."""
        roster = [SimpleNamespace(id="a", can_dispatch=True, capabilities={"rare", "common"}),
                  SimpleNamespace(id="b", can_dispatch=True, capabilities={"common"}),
                  SimpleNamespace(id="c", can_dispatch=False, capabilities={"rare"})]
        snap = SimpleNamespace(responders=roster, incidents=())
        scores = Scores(snap, None, None, None)
        metrics = {"strict": scores.measure((team("x", 5, "a"),)),
                   "scarce": scores.measure((team("x", 10, "b"),))}
        self.assertEqual(scores.providers["rare"], 1)
        self.assertEqual(metrics["strict"][2]-metrics["scarce"][2], 1)
        vectors = action_features(snap, metrics, scores.providers)
        self.assertEqual(vectors["strict"][:4], (1., 2/3, 0., .5))
        self.assertEqual(vectors["scarce"][12], 5/60)
        model = AllocationQ(alpha=.01, gamma=.5)
        self.assertEqual(model.update(vectors["strict"], 2, {}), 2)
        self.assertEqual(model.weights[0], .02)
        self.assertAlmostEqual(model.update(vectors["scarce"], 1, {"strict": vectors["strict"]}),
                               1 + .5 * model.value(vectors["strict"]))

    def test_generated_policies_and_frozen_weights(self):
        """Run the allocation policies on generated calls and check that frozen evaluation keeps the learned weights."""
        with TemporaryDirectory() as root:
            training, validation = Path(root)/"training", Path(root)/"validation"
            generator.write_scenario(training, seed=311, demand_scale=.1)
            generator.write_scenario(validation, seed=1993, split="validation", demand_scale=.1)
            day = SimpleNamespace(path=validation, input_signature="fixture", seed=1993,
                                  index=0, split="validation")
            model = AllocationQ()
            rows = [run_day(day, (training,), policy, learner=model if policy == "learned" else None)
                    for policy in ("strict", "scarce", "spatial", "learned")]
            self.assertTrue(all(row["validated"] for row in rows))
            self.assertEqual(rows[0]["on_time"], rows[-1]["on_time"])
            self.assertEqual(model.weights, (0.,)*24)

    def test_overtime_guard_rejects_team_with_additional_overtime(self):
        """Check that overtime guard rejects team with additional overtime."""
        normal = team("x", 5, "a")
        replacement = team("x", 10, "b")
        for choice in (normal, replacement):
            choice.departure_time = 100
            choice.completion_time = 100 + choice.occupation_time
        shifts = {"a": [SimpleNamespace(start=0, end=200)],
                  "b": [SimpleNamespace(start=0, end=110)]}
        self.assertEqual(list(scan_substitutions((normal,), (normal,replacement))), [(replacement,)])
        self.assertEqual(list(scan_substitutions((normal,), (normal,replacement), overtime_roster=shifts)), [])

    def test_shared_checkpoint_and_future_exclusion(self):
        """Reload the shared-feature model and verify that unreleased incidents cannot change its inputs."""
        model = AllocationQ(shared=True)
        record = {"weights": model.weights, "feature_names": model.feature_names,
                  "feature_version": model.feature_version, "alpha": model.alpha, "gamma": model.gamma,
                  "routing": ROAD_CONFIG, "solver": SOLVER}
        self.assertEqual(load_checkpoint(record, "learned-shared").weights, model.weights)
        with self.assertRaises(ValueError):
            load_checkpoint({**record, "feature_version": "allocation-v1"}, "learned-shared")

        class Unreleased:
            timestamp = 101

            def __getattr__(self, field):
                raise AssertionError(f"Read unreleased {field}")

        region = Regions("fixture", {0: ("a",), 1: ("b",)}, {"a": 0, "b": 1}, {0: "a", 1: "b"})
        prior = {"all": [0.5, 0.5], "critical": [0.5, 0.5]}
        visible = SimpleNamespace(timestamp=100, location="a", priority="Critical", required_capabilities={"rescue"})
        view = SimpleNamespace(time=100, incidents=(SimpleNamespace(incident=visible), SimpleNamespace(incident=Unreleased())))
        self.assertEqual(forecast(region, prior, view), [.75, .25])
