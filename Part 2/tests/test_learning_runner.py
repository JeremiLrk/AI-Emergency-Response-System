"""Verify split isolation, checkpoint selection, and saved-feature compatibility."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from emergency_response.learning import FEATURE_NAMES, FEATURE_SCALES, FEATURE_VERSION, LinearQ, RewardTable
from train_dispatch import (ROUTING, SOLVER, checkpoint_key, load_checkpoint, load_splits, reward_key,
                            totals, train, write_json)


class RunnerTests(unittest.TestCase):
    def test_return_cannot_override_validation_critical_floor(self):
        # A high-reward checkpoint is ineligible if it loses a timely Critical.
        row = {"reward": 1000, "priority": {"Critical": {"on_time": 4}}, "unhandled": 1}
        self.assertIsNone(checkpoint_key([row], 5))
        self.assertEqual(checkpoint_key([row], 4), (1000, 4, -1))
        # The separately reported best-by-reward ranking can expose the same
        # otherwise ineligible checkpoint, without changing the primary rule.
        self.assertEqual(reward_key(totals([row])), (1000, 4, -1))

    def test_manifest_rejects_a_day_in_more_than_one_split(self):
        # A repeated directory, even with a different spelling, leaks the day.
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
                patch("train_dispatch.load_splits", return_value=splits),
                patch("train_dispatch.Day.load"),
                patch("train_dispatch.run_day", side_effect=step),
                patch("builtins.print"),
            ):
                train(args, evaluate_validation=evaluate)
            primary, first, _ = load_checkpoint(output / "model.json")
            reward, second, _ = load_checkpoint(output / "reward_best_model.json")
            self.assertEqual(primary["best_round"], 0)
            self.assertEqual(first.weights, LinearQ().weights)
            self.assertEqual(reward["best_round"], 1)
            self.assertEqual(second.weights, (1.0,) * len(FEATURE_NAMES))
