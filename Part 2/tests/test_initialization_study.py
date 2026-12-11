"""Verify the comparison harness without running a generated training workload."""

import unittest

from emergency_response.learning.late_admission.learner import FEATURE_NAMES, LinearQ
from experiments.late_admission.initialization import Probe, select_checkpoints, trace_matches


def vector(index):
    return tuple(int(i == index) for i in range(len(FEATURE_NAMES)))


class InitializationStudyTests(unittest.TestCase):
    def test_trace_reuse_requires_agreement_at_every_decision(self):
        # A forced preserve at the first event is insufficient. The later
        # optional choice under these weights would change the trajectory.
        """Check that trace reuse requires agreement at every decision."""
        options = {"preserve": vector(0), "accept_one": vector(1)}
        trace = [({"preserve": vector(0)}, "preserve"), (options, "preserve")]
        self.assertTrue(trace_matches(trace, LinearQ()))
        weights = (0, 1) + (0,) * (len(FEATURE_NAMES) - 2)
        self.assertFalse(trace_matches(trace, LinearQ(weights=weights)))

    def test_probe_counts_active_features_only_at_a_real_choice(self):
        # Forced steps do not describe the opportunity to accept late work.
        # At a genuine choice, both available Q-values contribute a sample.
        """Count active features only when the learner has distinct feasible actions to choose from."""
        learner = LinearQ()
        probe = Probe(learner)
        probe({"preserve": vector(0)}, "preserve")
        probe({"preserve": vector(FEATURE_NAMES.index("preserve/overdue_Critical")),
               "accept_one": vector(1)}, "preserve")
        report = probe.report()
        self.assertEqual(report["q"]["preserve"]["n"], 1)
        self.assertEqual(report["preserve_margin"]["accept_one"]["median"], 0)
        self.assertEqual(report["saturation"]["overdue_Critical"]["at_one"], 1)

    def test_reward_winner_can_be_saved_without_replacing_primary(self):
        # With no trained gain under the Critical floor, preserve still wins
        # primary selection. The best reward model is retained separately.
        """Check that reward winner can be saved without replacing primary."""
        def result(reward, critical, initial):
            return {"totals": {"reward": reward, "critical_on_time": critical, "unhandled": 10},
                    "model": {"best_round": 1, "initialization": initial, "learner_seed": 31}}

        preserve = result(90, 10, "zero")["totals"]
        eligible = result(90, 10, "zero")
        reward = result(100, 9, "optimistic")
        self.assertEqual(select_checkpoints([eligible, reward], preserve), (None, eligible, reward))
