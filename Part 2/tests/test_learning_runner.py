"""Verify split isolation, checkpoint selection, and saved-feature compatibility."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from emergency_response.bayesian import infer_scenario
from emergency_response.hmm import infer_traffic
from emergency_response.learning.late_admission.learner import FEATURE_NAMES, FEATURE_SCALES, FEATURE_VERSION, LinearQ, RewardTable
from emergency_response.risk_routing import build_bayesian_graph
from emergency_response.learning.late_admission.training import (Day, ROUTING, SOLVER, checkpoint_key, evaluate_days, frozen_evaluator,
                            load_checkpoint, load_splits, reward_key, totals, train, validate_plan, write_json)
from fixtures import fixture, incident


class RunnerTests(unittest.TestCase):
    def test_static_city_reuse_accounts_for_changed_inputs(self):
        """Check that static city reuse accounts for changed inputs."""
        first, _ = fixture([incident("first")])
        second = replace(first, directory=Path("Day2"), incidents=(incident("second", timestamp=10),))
        revised_roads = (replace(second.roads[0], distance=12), *second.roads[1:])
        revised = replace(second, roads=revised_roads)
        cities = {}
        with patch("emergency_response.learning.late_admission.training.load_scenario", side_effect=[first, second, revised]):
            a, b, changed = [Day.load(Path(name), cities=cities) for name in ("Day1", "Day2", "Day3")]
        self.assertIs(a.graph, b.graph)
        self.assertIs(a._router(), b._router())
        self.assertEqual([row.id for row in b.scenario.incidents], ["second"])
        self.assertIsNot(b.graph, changed.graph)
        self.assertNotEqual(b.graph.neighbors("A"), changed.graph.neighbors("A"))
        beliefs = b.traffic[("A", "B")].probabilities
        prior = a.traffic[("A", "B")].probabilities.copy()
        beliefs.update(Low=1.0, Medium=0.0, High=0.0)
        self.assertEqual(a.traffic[("A", "B")].probabilities, prior)
        self.assertIsNot(b._router(), a._router())

    def test_validation_replays_matching_actions_and_simulates_a_divergent_policy(self):
        """Check that validation replays matching actions and simulates a divergent policy."""
        days = [self.late_day("Day1")]
        learner, rewards = LinearQ(), RewardTable()
        with frozen_evaluator(days, 1, checkpoints=True) as evaluate:
            baseline = evaluate(days, learner, rewards, .03, policies=("preserve",))
            with (patch("emergency_response.learning.late_admission.training.run_day", side_effect=AssertionError("same actions")),
                  patch("emergency_response.learning.late_admission.training.validate_plan", wraps=validate_plan) as replay):
                matched = evaluate(days, learner, rewards, .03, policies=("learned",))
                replay.assert_called_once()
            self.assertEqual(matched[0]["reward"], baseline[0]["reward"])
            learner.weights = tuple(1.0 if name == "accept_one/bias" else 0.0 for name in FEATURE_NAMES)
            changed = evaluate(days, learner, rewards, .03, policies=("learned",))
        self.assertGreater(changed[0]["reward"], baseline[0]["reward"])

    def test_parallel_frozen_days_match_serial_policy_and_day_order(self):
        """Check that parallel frozen days match serial policy and day order."""
        days = [self.late_day("Day2"), self.late_day("Day1")]
        learner, rewards = LinearQ(), RewardTable()
        with frozen_evaluator(days, 2) as evaluate:
            parallel = evaluate(days, learner, rewards, .03)
        serial = evaluate_days(days, learner, rewards, .03)
        for row in parallel + serial:
            row["runtime"] = {key: value for key, value in row["runtime"].items()
                              if not key.endswith("_seconds")}
        self.assertEqual(parallel, serial)

    def test_persistent_preserve_cache_checks_configuration_and_replays_the_plan(self):
        """Check that persistent preserve cache checks configuration and replays the plan."""
        days = [self.late_day("Day1")]
        learner, rewards = LinearQ(), RewardTable()
        with TemporaryDirectory() as work:
            directory = Path(work)
            with frozen_evaluator(days, 1, checkpoints=True, validation_cache=directory) as evaluate:
                original, = evaluate(days, learner, rewards, .03, policies=("preserve",))
            with (frozen_evaluator(days, 1, checkpoints=True, validation_cache=directory) as evaluate,
                  patch("emergency_response.learning.late_admission.training.run_day", side_effect=AssertionError("identical baseline")),
                  patch("emergency_response.learning.late_admission.training.validate_plan", wraps=validate_plan) as replay):
                matched, = evaluate(days, learner, rewards, .03, policies=("preserve",))
                replay.assert_called_once()
                with self.assertRaisesRegex(AssertionError, "identical baseline"):
                    evaluate(days, learner, rewards, .01, policies=("preserve",))
            for row in (original, matched):
                row["runtime"] = {key: value for key, value in row["runtime"].items()
                                  if not key.endswith("_seconds")}
            self.assertEqual(matched, original)
            artifact, = directory.glob("*.json.gz")
            artifact.write_bytes(b"incomplete")
            with frozen_evaluator(days, 1, checkpoints=True, validation_cache=directory) as evaluate:
                recovered, = evaluate(days, learner, rewards, .03, policies=("preserve",))
            self.assertEqual(recovered["reward"], original["reward"])
            self.assertTrue(artifact.read_bytes().startswith(b"\x1f\x8b"))

    @staticmethod
    def late_day(name):
        scenario, _ = fixture([incident("late", deadline=0)])
        scenario = replace(scenario, directory=Path(name))
        graph = build_bayesian_graph(scenario, infer_scenario(scenario),
                                     blocked_threshold=ROUTING["blocked_threshold"])
        return Day(scenario, graph.freeze(), infer_traffic(scenario))

    def test_return_cannot_override_validation_critical_floor(self):
        # A high-reward checkpoint is ineligible if it loses a timely Critical.
        """A higher reward cannot select a checkpoint below the validation threshold for timely Critical calls."""
        row = {"reward": 1000, "priority": {"Critical": {"on_time": 4}}, "unhandled": 1}
        self.assertIsNone(checkpoint_key([row], 5))
        self.assertEqual(checkpoint_key([row], 4), (1000, 4, -1))
        # The separately reported best-by-reward ranking can expose the same
        # otherwise ineligible checkpoint, without changing the primary rule.
        self.assertEqual(reward_key(totals([row])), (1000, 4, -1))

    def test_manifest_rejects_a_day_in_more_than_one_split(self):
        # A repeated directory, even with a different spelling, leaks the day.
        """Check that manifest rejects a day in more than one split."""
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "Day1").mkdir()
            manifest = root / "splits.csv"
            manifest.write_text("scenario,split\nDay1,training\n./Day1,evaluation\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_splits(root)

    def test_model_round_trip_and_feature_schema_validation(self):
        # Frozen loads must reproduce the exact weights, with a matching layout
        # and scaling, before scoring any dispatch.
        """Reload saved weights in order and reject a model with incompatible features."""
        original = LinearQ(weights=tuple(i / 100 for i in range(len(FEATURE_NAMES))))
        with TemporaryDirectory() as work:
            path = Path(work) / "model.json"
            document = {"feature_version": FEATURE_VERSION, "features": FEATURE_NAMES,
                        "feature_scales": FEATURE_SCALES, "weights": original.weights,
                        "alpha": original.alpha, "routing": ROUTING, "solver": SOLVER,
                        "rewards": {"on_time": [12, 4, 2, 1], "late": [2, 1, .5, .25]}}
            write_json(path, document)
            _, restored, rewards = load_checkpoint(path)
            self.assertEqual(restored.weights, original.weights)
            self.assertEqual(rewards, RewardTable())
            wrong = json.loads(path.read_text(encoding="utf-8"))
            wrong["feature_scales"]["day_seconds"] += 1
            write_json(path, wrong)
            with self.assertRaisesRegex(ValueError, "feature layout"):
                load_checkpoint(path)

    def test_primary_fallback_and_reward_best_checkpoint_are_saved_separately(self):
        # A trained checkpoint wins on reward but loses a timely Critical.
        # The primary fallback still uses zero weights even with optional optimism.
        """Check that primary fallback and reward best checkpoint are saved separately."""
        def row(reward, critical):
            return {"reward": reward, "priority": {"Critical": {"on_time": critical}}, "unhandled": 1}

        def evaluate(_, learner, rewards, cap, *, policies):
            return [row(100, 5) if policies == ("preserve",) else row(200, 4)]

        def step(*args, learner, **kwargs):
            learner.weights = (1.0,) * len(FEATURE_NAMES)
            return row(150, 4)

        with TemporaryDirectory() as work:
            output = Path(work) / "run"
            args = SimpleNamespace(days=Path(work), output=output, rounds=1, training_days=None,
                                   seed=31, generator_seed=137, alpha=.01, optional_work=.03, rewards=None,
                                   epsilon_start=.20, epsilon_end=.05, random_ties=False, optional_initial_q=.05)
            splits = {"training": ["day"], "validation": ["validation"]}
            with (
                patch("emergency_response.learning.late_admission.training.load_splits", return_value=splits),
                patch("emergency_response.learning.late_admission.training.Day.load"),
                patch("emergency_response.learning.late_admission.training.run_day", side_effect=step),
                patch("builtins.print"),
            ):
                train(args, evaluate_validation=evaluate)
            primary, first, _ = load_checkpoint(output / "model.json")
            reward, second, _ = load_checkpoint(output / "reward_best_model.json")
            self.assertEqual(primary["best_round"], 0)
            self.assertEqual(first.weights, LinearQ().weights)
            self.assertEqual(reward["best_round"], 1)
            self.assertEqual(second.weights, (1.0,) * len(FEATURE_NAMES))
