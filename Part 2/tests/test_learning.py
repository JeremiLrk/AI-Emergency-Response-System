"""Verify current-time features, completion rewards and linear dispatch learning."""

from dataclasses import replace
from random import Random
import unittest

from emergency_response.learning.late_admission.learner import (CompletionRewards, DispatchFeatures, FEATURE_NAMES,
                                         LearningEpisode, LinearQ, RewardTable)
from emergency_response.learning.late_admission.allocator import LateAdmissionAllocator, simulate_late_admission
from emergency_response.models import Shift
from fixtures import fixture, incident
from test_team_execution import team_call, team_fixture
from test_team_generation import decision, responder_view


class ObservationTests(unittest.TestCase):
    def test_capacity_delay_combines_busy_time_with_public_shift_gaps(self):
        # R finishes at 30, during a gap. Its skill is next dispatchable at 40,
        # thirty seconds from this decision. An unrelated skill cannot fill it.
        """Check that capacity delay combines busy time with public shift gaps."""
        busy = replace(responder_view("R", "A", "First aid", status="treating"), available_at=30)
        helper = responder_view("other", "A", "Rescue")
        call = replace(incident(deadline=100), priority="Critical")
        snapshot = decision([call], [busy, helper], now=10, strict=False)
        encoder = DispatchFeatures((Shift("R", 0, 20), Shift("R", 40, 60), Shift("other", 0, 60)))
        vector = encoder.encode(snapshot, {"preserve": ()})["preserve"]
        row = dict(zip(FEATURE_NAMES, vector))
        self.assertAlmostEqual(row["preserve/anchor_urgent_skill_delay"], 30 / 1800)
        self.assertAlmostEqual(row["after_urgent_skill_delay"], 30 / 1800)
        self.assertEqual(row["accept/day_progress"], 0)

    def test_unreleased_incidents_do_not_change_encoded_decision_prefix(self):
        # The two scenarios diverge after time zero. Their first observation,
        # available action labels and feature values must all be identical.
        """Check that unreleased incidents do not change encoded decision prefix."""
        captured = []
        for later in (incident("later", "C", timestamp=20), incident("different", "A", timestamp=30)):
            scenario, graph = fixture([incident(deadline=2), later])
            encoder = DispatchFeatures(scenario.shifts)

            def choose(snapshot, options):
                if snapshot.time == 0:
                    self.assertEqual(tuple(view.incident.id for view in snapshot.incidents), ("I",))
                    captured.append(encoder.encode(snapshot, options))
                return "preserve"

            simulate_late_admission(scenario, graph, LateAdmissionAllocator("preserve", chooser=choose))
        self.assertEqual(captured[0], captured[1])

    def test_configurable_weights_accumulate_until_read(self):
        # Two completion events can belong to one transition. Reading the
        # buffer resets pending points and preserves the episode total.
        """Check that configurable weights accumulate until read."""
        ledger = CompletionRewards(RewardTable(on_time=(8, 4, 2, 1)))
        ledger.completed("Critical", True)
        ledger.completed("High", False)
        self.assertEqual(ledger.take(), 9 / 8)
        self.assertEqual(ledger.take(), 0)
        self.assertEqual(ledger.total, 9)


def basis(index):
    return tuple(float(i == index) for i in range(len(FEATURE_NAMES)))


class LearnerTests(unittest.TestCase):
    def test_numeric_update_masks_high_unavailable_value_and_terminates(self):
        # The unavailable coordinate is worth 100, but the available next value
        # is 4. With current Q=2 and r=3, the error is 5. Terminal has no bootstrap.
        """The Q update ignores infeasible next actions and uses zero future value at termination."""
        learner = LinearQ(alpha=.1, weights=(2, 4, 100) + (0,) * (len(FEATURE_NAMES) - 3))
        error = learner.update(basis(0), 3, {"accept_one": basis(1)})
        self.assertEqual(error, 5)
        self.assertEqual(learner.weights[:3], (2.5, 4, 100))
        self.assertEqual(learner.update(basis(0), 1, {}), -1.5)
        self.assertAlmostEqual(learner.weights[0], 2.35)

    def test_toy_delayed_reward_beats_immediate_reward(self):
        # Two known transitions give an immediate 0.2 or a later 1.0.
        # The max target should rank preservation above early acceptance.
        """Check that toy delayed reward beats immediate reward."""
        learner = LinearQ(alpha=.5)
        options = {"preserve": basis(0), "accept": basis(1)}
        for _ in range(20):
            learner.update(basis(1), .2, {})
            learner.update(basis(2), 1, {})
            learner.update(basis(0), 0, {"preserve": basis(2)})
        self.assertEqual(learner.select(options, 0, Random(0)), "preserve")

    def test_exploration_is_seeded_and_forced_choice_consumes_no_draw(self):
        # Exploration can pick only distinct available labels, and a forced
        # decision must not shift the sequence used for actual choices.
        """Check that exploration is seeded and forced choice consumes no draw."""
        learner = LinearQ()
        rng = Random(21)
        other = Random(21)
        self.assertEqual(learner.select({"preserve": basis(0)}, 1, rng), "preserve")
        options = {"preserve": basis(0), "accept_one": basis(1)}
        first = [learner.select(options, 1, rng) for _ in range(16)]
        second = [learner.select(options, 1, other) for _ in range(16)]
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(options))

    def test_random_training_ties_do_not_change_frozen_or_forced_choices(self):
        # With zero weights, exact greedy ties can explore both canonical
        # labels. The frozen API keeps preserve-first ordering.
        """Check that random training ties do not change frozen or forced choices."""
        learner = LinearQ()
        options = {"preserve": basis(0), "accept_one": basis(1)}
        rng = Random(21)
        before = rng.getstate()
        self.assertEqual(learner.select_with_reason({"preserve": basis(0)}, 1, rng, random_ties=True),
                         ("preserve", "forced"))
        self.assertEqual(rng.getstate(), before)
        self.assertEqual(learner.select(options, 0, rng), "preserve")
        self.assertEqual(rng.getstate(), before)
        tied = [learner.select_with_reason(options, 0, rng, random_ties=True) for _ in range(12)]
        self.assertEqual({reason for _, reason in tied}, {"greedy_tie"})
        self.assertEqual({action for action, _ in tied}, set(options))

    def test_multi_member_completion_after_last_decision_flushes_once(self):
        # There is one team dispatch, two member arrivals, and a treatment
        # completion after the deadline. Reward is based on coverage by the
        # deadline and is applied once at terminal, even with no later decision.
        """Check that multi member completion after last decision flushes once."""
        call = replace(team_call(deadline=7, treatment=15), priority="Critical")
        scenario, graph = team_fixture([call])
        learner = LinearQ()
        session = LearningEpisode(learner, scenario.shifts, RewardTable(), Random(1), training=True)
        allocator = LateAdmissionAllocator("preserve", chooser=session.choose)
        result = simulate_late_admission(scenario, graph, allocator, episode_observer=session)
        self.assertEqual(len(result.assignments), 2)
        self.assertEqual(session.rewards.total, 12)
        self.assertEqual(session.updates, 1)
        self.assertEqual(session.max_absolute_td, 1)
        self.assertEqual(learner.weights[0], learner.alpha)
        self.assertTrue(session.done)
        # The whole update comes from the terminal transition with no bootstrap.
        self.assertEqual(session.terminal_td, 1)
        self.assertEqual(session.max_nonterminal_td, 0)
        self.assertEqual(session.peak_td, {
            "time": 0, "action": "preserve", "q": 0, "target": 1, "reward": 1, "terminal": True,
        })

    def test_completion_reward_survives_skipped_allocator_events(self):
        # A release while the unit is busy and an unreachable pending call
        # produce no decision. The first job's completion is paid at the next
        # real decision and the second job's completion is paid at termination.
        """Check that completion reward survives skipped allocator events."""
        calls = (incident(), incident("unreachable", "C", timestamp=3),
                 incident("next", "B", timestamp=10))
        scenario, graph = fixture(calls)
        transitions = []

        class CaptureQ(LinearQ):
            def update(self, features, reward, next_options):
                transitions.append((reward, tuple(next_options)))
                return super().update(features, reward, next_options)

        session = LearningEpisode(CaptureQ(), scenario.shifts, RewardTable(), Random(1), training=True)
        allocator = LateAdmissionAllocator("preserve", chooser=session.choose)
        simulate_late_admission(scenario, graph, allocator, episode_observer=session)
        self.assertEqual(transitions, [(4 / 12, ("preserve",)), (4 / 12, ())])
        self.assertEqual(session.rewards.total, 8)

    def test_frozen_episode_leaves_weights_and_rng_untouched(self):
        # Greedy frozen execution accumulates measured outcomes but never
        # modifies the supplied model or consumes exploratory randomness.
        """Check that frozen episode leaves weights and random number generator untouched."""
        scenario, graph = fixture([incident(deadline=2)])
        learner = LinearQ()
        rng = Random(12)
        state = rng.getstate()
        initial = learner.weights
        session = LearningEpisode(learner, scenario.shifts, RewardTable(), rng)
        allocator = LateAdmissionAllocator("preserve", chooser=session.choose)
        simulate_late_admission(scenario, graph, allocator, episode_observer=session)
        self.assertEqual(session.actions, {"preserve": 2})
        self.assertEqual(session.updates, 0)
        self.assertEqual(learner.weights, initial)
        self.assertEqual(rng.getstate(), state)
