"""Small equation, schema and checkpoint checks without simulation runs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from emergency_response.learning.relocation.learner import LearningDay, LinearQ, Rewards
from emergency_response.learning.relocation.policy import (
    ACTION_FEATURE_NAMES, ACTION_FEATURE_VERSION, FEATURE_NAMES, encode_features, features,
)
from emergency_response.learning.relocation.training import load_checkpoint
from emergency_response.project_paths import PART2_RESULTS
from emergency_response.relocation import STAY

ARCHIVE = PART2_RESULTS / "relocation" / "models"


class RelocationFeatureTests(unittest.TestCase):
    def test_discount_and_terminal_update(self):
        """Compare the discounted and terminal Q updates with hand-calculated targets."""
        for gamma, expected in ((1.0, .9), (.95, .88), (0., .5)):
            with self.subTest(gamma=gamma):
                vector = (1.,) + (0.,) * 9
                next_vector = (2.,) + (0.,) * 9
                learner = LinearQ(weights=(.2,) + (0.,) * 9, alpha=.1, gamma=gamma)
                self.assertAlmostEqual(learner.update(vector, .7, {"legal": next_vector}), expected)
                self.assertAlmostEqual(learner.weights[0], .2 + .1 * expected)
        learner = LinearQ(weights=(.2,) + (0.,) * 9, alpha=.1, gamma=.95)
        self.assertAlmostEqual(learner.update(vector, .7, {}), .5)

    def test_invalid_gammas(self):
        """Reject discounts outside the supported finite range from zero to one."""
        for gamma in (True, "1", -.01, 1.01, float("nan"), float("inf")):
            with self.subTest(gamma=gamma), self.assertRaises(ValueError):
                LinearQ(gamma=gamma)

    def test_feature_order_and_blocks(self):
        """Check that the 13-feature representation places stay and move values in the documented order."""
        state = (1., .5, .4, .2, .6)
        changes = (.1, .05, .5)
        self.assertEqual(ACTION_FEATURE_NAMES, (
            "stay_bias", "stay_day_progress", "stay_free_fraction", "stay_urgent_pending",
            "stay_current_critical_coverage", "move_bias", "move_day_progress", "move_free_fraction",
            "move_urgent_pending", "move_current_critical_coverage", "critical_coverage_change",
            "overall_coverage_change", "relocation_duration",
        ))
        stay = encode_features(state, False, changes, ACTION_FEATURE_VERSION)
        move = encode_features(state, True, changes, ACTION_FEATURE_VERSION)
        self.assertEqual(stay, state + (0.,) * 8)
        self.assertEqual(move, (0.,) * 5 + state + changes)
        q = LinearQ(feature_version=2, weights=(.2, 0, 0, 0, 0, .3, 0, 0, 0, 0, .5, 0, -.2), alpha=.1,
                    gamma=.95)
        self.assertAlmostEqual(q.value(stay), .2)
        self.assertAlmostEqual(q.value(move), .25)
        self.assertAlmostEqual(q.update(stay, .1, {"legal_move": move}), .1375)
        self.assertAlmostEqual(q.weights[0], .21375)
        self.assertEqual(q.weights[5], .3)

    def test_candidate_features_and_frozen_episode(self):
        """Different relocation candidates have the expected features, and a frozen episode keeps its weights."""
        a, b = ("R1", "N33"), ("R1", "N52")
        actions = {STAY: None, a: SimpleNamespace(route=SimpleNamespace(seconds=150)),
                   b: SimpleNamespace(route=SimpleNamespace(seconds=75))}
        scores = {STAY: (.5, .5), a: (.75, .5), b: (.5, .75)}
        snap = SimpleNamespace(incidents=(), time=100., responders=[SimpleNamespace(can_dispatch=True)])
        settings = SimpleNamespace(horizon=200, max_seconds=300)
        vectors = features(snap, actions, scores, settings, version=2)
        self.assertEqual(vectors[a][:10], vectors[b][:10])
        self.assertEqual(vectors[a][10:], (.25, 0., .5))
        self.assertEqual(vectors[b][10:], (0., .25, .25))
        self.assertEqual(vectors[STAY][5:], (0.,) * 8)
        learner = LinearQ(feature_version=2, weights=(0.,) * 10 + (1., 0., 0.))
        coverage = SimpleNamespace(options=lambda *args: scores, settings=settings)
        day = LearningDay(learner, coverage, Rewards(), (), training=False)
        before = learner.weights
        self.assertEqual(day.choose(snap, actions, ()), a)
        day.finish()
        self.assertEqual(learner.weights, before)
        self.assertEqual(day.updates, 0)

    def test_checkpoint_round_trip_and_legacy_default(self):
        """Preserve the versioned feature schema and load the default version for a historical checkpoint."""
        old = json.loads((ARCHIVE / "round-1.json").read_text())
        self.assertEqual(load_checkpoint(ARCHIVE / "round-1.json")[3].feature_names, FEATURE_NAMES)
        old["training"].pop("gamma")
        model = {**old, "feature_version": 2, "features": ACTION_FEATURE_NAMES, "feature_count": 13,
                 "weights": tuple(i / 10 for i in range(13)),
                 "training": {**old["training"], "gamma": .95, "feature_version": 2}}
        with TemporaryDirectory() as work:
            path = Path(work) / "model.json"
            path.write_text(json.dumps(old))
            self.assertEqual(load_checkpoint(path)[3].gamma, 1.)
            path.write_text(json.dumps(model))
            learner = load_checkpoint(path)[3]
            self.assertEqual((learner.feature_names, learner.weights, learner.gamma),
                             (ACTION_FEATURE_NAMES, model["weights"], .95))
            for bad in ({**model, "features": ACTION_FEATURE_NAMES[::-1]},
                        {**model, "weights": old["weights"]}, {**model, "feature_version": 4}):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
