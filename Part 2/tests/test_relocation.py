"""Focused fixtures for relocation without running a generated experiment."""
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from emergency_response.learning.relocation.coverage import Coverage, fit_demand, full_skill_arrival
from emergency_response.learning.relocation.learner import LearningDay, LinearQ, Rewards
from emergency_response.learning.relocation.policy import FEATURE_NAMES, features, heuristic
from emergency_response.models import Shift
from emergency_response.outputs import make_plan, make_relocations, write_outputs
from emergency_response.plan_validation import load_plan, validate_plan
from emergency_response.relocation import RelocationSession, RelocationSettings, STAY, TravelTimes
from emergency_response.simulation import simulate_teams
from emergency_response.simulation_models import DecisionSnapshot, ResponderView
from fixtures import fixture, incident, responder


def settings(**overrides):
    """Keep these fixtures under one minute and avoid the supplied city IDs."""
    return replace(RelocationSettings(staging=("A", "B", "C"), interval=10, max_seconds=8,
                                      cooldown=15, horizon=40, protected_profiles=()), **overrides)


def first_move(snapshot, actions, ongoing):
    return next((a for a in actions if a is not STAY), STAY)


class RelocationSimulationTests(unittest.TestCase):
    def run_fixture(self, scenario, graph, rules=None, policy=first_move):
        session = RelocationSession(rules or settings(), policy)
        result = simulate_teams(scenario, graph, relocation=session)
        return result, session

    def test_move_consumes_travel_and_emergency_waits_for_arrival(self):
        # The call is released during travel. It can dispatch only at the destination on arrival.
        s, graph = fixture([incident(location="B", timestamp=2, deadline=25)])
        result, diagnostics = self.run_fixture(s, graph, settings(staging=("B",)))
        move, = result.relocations
        self.assertEqual((move.path, move.departure_time, move.arrival_time), (("A", "B"), 0, 5))
        assignment, = result.assignments
        self.assertEqual((assignment.departure_time, assignment.route.nodes), (5, ("B",)))
        self.assertEqual(result.responders[0].location, "B")
        self.assertGreater(diagnostics.rejected["same_location"], 0)

    def test_busy_off_duty_and_unreachable_are_masked(self):
        # Isolate all three failures at time zero with a public roster and a directed dead end.
        s, graph = fixture([], [responder("busy", ready=5, busy=True),
                                responder("off"), responder("free", location="C")])
        s = replace(s, shifts=(Shift("busy", 0, 30), Shift("free", 0, 30)))
        result, diagnostics = self.run_fixture(s, graph, settings(staging=("B",), horizon=1))
        self.assertFalse(result.relocations)
        for cause in ("busy", "off_duty", "unreachable"):
            self.assertEqual(diagnostics.rejected[cause], 1)

    def test_invalid_staging_or_policy_action_is_rejected(self):
        # The simulator rejects bad configuration and cannot be bypassed by its chooser.
        s, graph = fixture([])
        with self.assertRaisesRegex(ValueError, "Unknown relocation staging"):
            self.run_fixture(s, graph, settings(staging=("unknown",)))
        with self.assertRaisesRegex(ValueError, "unavailable action"):
            self.run_fixture(s, graph, policy=lambda *_: ("R", "unknown"))

    def test_gap_blocks_trip_but_contiguous_shift_allows_it(self):
        # A given five-second route spans a gap in one roster and adjacent duty in the other.
        s, graph = fixture([])
        gaps = replace(s, shifts=(Shift("R", 0, 3), Shift("R", 4, 6)))
        continuous = replace(s, shifts=(Shift("R", 0, 3), Shift("R", 3, 5)))
        rule = settings(staging=("B",), interval=10, horizon=10)
        result, info = self.run_fixture(gaps, graph, rule)
        self.assertFalse(result.relocations)
        self.assertEqual(info.rejected["shift_end"], 1)
        result, _ = self.run_fixture(continuous, graph, rule)
        self.assertEqual(result.relocations[0].arrival_time, 5)
        self.assertFalse(result.responders[0].on_duty)
        self.assertEqual(result.responders[0].location, "B")
        self.assertTrue(validate_plan(continuous, [], team_plan=True, relocation_settings=rule,
                                      relocations=make_relocations(result)).valid)

    def test_release_at_tick_dispatches_first(self):
        # The only eligible responder becomes busy before the policy is called.
        s, graph = fixture([incident(timestamp=0)])
        result, _ = self.run_fixture(s, graph, settings(staging=("B",), horizon=1))
        self.assertFalse(result.relocations)
        self.assertEqual(result.assignments[0].departure_time, 0)

    def test_pending_timely_team_vetoes_move_without_an_extra_solver_attempt(self):
        # A fixture allocator deliberately leaves work pending, including at the later pure tick.
        from emergency_response.allocation import CspTeamAllocator
        class LeaveWork(CspTeamAllocator):
            def __init__(self):
                super().__init__(deterministic_work_limit=1)
                self.calls = []
            def solve(self, snapshot, candidates, *, decision_scope):
                self.calls.append(snapshot.time)
                result = super().solve(snapshot, candidates, decision_scope=decision_scope)
                return replace(result, selected=())
        s, graph = fixture([incident(timestamp=0, deadline=16)])
        allocator = LeaveWork()
        session = RelocationSession(settings(staging=("B",), horizon=12), first_move)
        result = simulate_teams(s, graph, allocator, relocation=session)
        self.assertEqual(allocator.calls, [0])
        self.assertFalse(result.relocations)
        self.assertEqual(session.rejected["pending_emergency_tick"], 2)

    def test_cooldown_is_from_arrival_not_departure(self):
        # A return at t=10 is too early after arrival at t=5, but t=20 is allowed.
        s, graph = fixture([])
        result, info = self.run_fixture(s, graph, settings(staging=("A", "B"), horizon=24))
        self.assertEqual([m.departure_time for m in result.relocations], [0, 20])
        self.assertGreater(info.rejected["cooldown"], 0)

    def test_stay_ticks_leave_strict_dispatch_and_finish_time_unchanged(self):
        # The first deadline is already obsolete at a relocation tick while another call is pending.
        s, graph = fixture([incident(deadline=10, treatment=6),
                            incident("I2", "C", 1, 21, 0), incident("I3", "A", 12, 14, 0)])
        strict = simulate_teams(s, graph)
        result, _ = self.run_fixture(s, graph, policy=lambda *_: STAY)
        self.assertEqual((strict.time, strict.assignments, strict.incidents, strict.events),
                         (result.time, result.assignments, result.incidents, result.events))
        self.assertEqual(strict.team_report.runtime.allocation_calls, result.team_report.runtime.allocation_calls)

    def test_future_incidents_do_not_change_pre_release_choices(self):
        # The same public prefix offers the same moves and commits the same path.
        a, graph = fixture([incident("future", "B", 25, 30)])
        b = replace(a, incidents=(incident("different", "A", 25, 39),))
        ra, _ = self.run_fixture(a, graph)
        rb, _ = self.run_fixture(b, graph)
        self.assertEqual([m for m in ra.relocations if m.departure_time < 25],
                         [m for m in rb.relocations if m.departure_time < 25])

    def test_guard_preserves_joint_medical_and_rescue_coverage(self):
        # Both singles are reachable at the origin medoid; moving the only medic vetoes the trip.
        first = replace(responder("medic"), capabilities=frozenset({"Medical emergency"}))
        second = replace(responder("rescue"), capabilities=frozenset({"Rescue"}))
        s, graph = fixture([], [first, second])
        rule = settings(horizon=6, staging=("A", "B"), protected_profiles=(("Medical emergency", "Rescue"),))
        result, session = self.run_fixture(s, graph, rule)
        self.assertFalse(result.relocations)
        self.assertEqual(session.rejected["source_coverage"], 2)


class RelocationReplayTests(unittest.TestCase):
    def setUp(self):
        # Replay an incident that starts at exactly the arrival of a preceding move.
        self.s, graph = fixture([incident(location="B", timestamp=2, deadline=25)])
        self.rules = settings(staging=("B",))
        self.result = simulate_teams(self.s, graph, relocation=RelocationSession(self.rules, first_move))
        self.plan, self.moves = make_plan(self.result), make_relocations(self.result)

    def validate(self, moves=None, plan=None, scenario=None):
        return validate_plan(scenario or self.s, self.plan if plan is None else plan, team_plan=True,
                             relocation_settings=self.rules, relocations=self.moves if moves is None else moves)

    def test_mixed_plan_and_export_reconstruct_both_workloads(self):
        report = self.validate()
        self.assertTrue(report.valid)
        self.assertEqual(report.relocation_workload.relocation_seconds, 5)
        self.assertEqual(report.relocation_workload.incident_seconds, 2)
        self.assertEqual(report.relocation_workload.total_occupied_seconds, 7)
        with TemporaryDirectory() as work:
            output = Path(work)
            write_outputs(self.s, self.result, output, team_plan=True, relocation_settings=self.rules)
            self.assertEqual(load_plan(output / "plan.json"), self.plan)
            self.assertEqual(load_plan(output / "relocations.json"), self.moves)
            self.assertIn("relocation", load_plan(output / "config.json"))

    def test_fabricated_arrival_invalid_edge_and_wrong_location_fail(self):
        # Each damaged copy is validated from original roads and roster independently.
        for change in ({"arrival_time": 6}, {"path": ["A", "C", "B"]}, {"origin": "C", "path": ["C", "B"]}):
            with self.subTest(change=change):
                move = {**self.moves["moves"][0], **change}
                self.assertFalse(self.validate(moves={"version": 1, "moves": [move]}).valid)

    def test_overlap_and_off_duty_fail(self):
        self.assertFalse(self.validate(plan=[{**self.plan[0], "time": 3}]).valid)
        self.assertFalse(self.validate(scenario=replace(self.s, shifts=(Shift("R", 0, 4),))).valid)

    def test_replay_checks_trip_cooldown(self):
        # The return trip is otherwise legal, but departure at 10 is before t=20.
        rules = settings(staging=("A", "B"))
        first = self.moves["moves"][0]
        early_return = {"responder_id": "R", "origin": "B", "destination": "A",
                        "departure_time": 10, "path": ["B", "A"], "arrival_time": 13}
        report = validate_plan(self.s, [], team_plan=True, relocation_settings=rules,
                               relocations={"version": 1, "moves": [first, early_return]})
        self.assertTrue(any("cooldown" in error.message for error in report.errors))

    def test_missing_sidecar_is_invalid(self):
        self.assertFalse(validate_plan(self.s, self.plan, team_plan=True, relocation_settings=self.rules).valid)


class RelocationLearningTests(unittest.TestCase):
    def test_frequencies_and_complete_skill_coverage(self):
        # Fit only the labelled training calls and fall back for an empty clock block.
        i = incident(capability="Medical emergency;Rescue")
        demand = fit_demand([("training", [i])])
        self.assertEqual(demand.blocks[0], demand.blocks[4])
        self.assertEqual(demand.blocks[0], (("High", ("Medical emergency", "Rescue"), 1),))
        for split in ("validation", "evaluation"):
            with self.assertRaisesRegex(ValueError, "training days only"):
                fit_demand([("training", [i]), (split, [i])])
        self.assertEqual(full_skill_arrival(i.required_capabilities, {"Medical emergency": 120, "Rescue": 180}), 180)
        self.assertEqual(full_skill_arrival(i.required_capabilities, {"Medical emergency": 120}), float("inf"))

    def test_move_changes_destination_and_origin_with_time_cost(self):
        # Slow travel between centers makes immediate coverage disappear while a mover is en route.
        from emergency_response.relocation import RelocationRecord
        from emergency_response.search import Route
        i = replace(incident(capability="First aid"), priority="Critical")
        s, graph = fixture([], edges=(("A", "B", 420), ("B", "A", 420)))
        view = ResponderView("R", frozenset({"First aid"}), "available", "A", 0, None)
        snapshot = DecisionSnapshot(0, (view,), (), (), True)
        demand = fit_demand([("training", [i])])
        action = ("R", "B")
        move = RelocationRecord("R", 0, Route(("A", "B"), ("A->B",), 420), 420)
        rules = settings(max_seconds=450, horizon=500, staging=("A", "B"))
        actions = {STAY: None, action: move}
        origin = Coverage(demand, TravelTimes(graph), replace(rules, staging=("A",)), None)
        destination = Coverage(demand, TravelTimes(graph), replace(rules, staging=("B",)), None)
        self.assertEqual(origin.options(snapshot, actions, ())[action], (0, 0))
        scores = destination.options(snapshot, actions, ())
        self.assertEqual(scores[STAY], (0, 0))
        self.assertEqual(scores[action], (0.5, 0.5))
        vectors = features(snapshot, actions, scores, rules)
        self.assertEqual(vectors[action][6:9], (0.5, 0.5, 420 / 450))
        self.assertEqual(heuristic(snapshot, actions, (), destination), action)

    def test_q_values_and_update_match_hand_calculation(self):
        vector = (1.0, 0.5, *([0.0] * (len(FEATURE_NAMES) - 2)))
        q = LinearQ(weights=(0.2, 0.4, *([0.0] * (len(FEATURE_NAMES) - 2))), alpha=0.1)
        self.assertAlmostEqual(q.value(vector), 0.4)
        self.assertAlmostEqual(q.update(vector, 1, {STAY: vector}), 1)
        self.assertAlmostEqual(q.weights[0], 0.3)
        self.assertAlmostEqual(q.weights[1], 0.45)

    def test_training_reward_forced_stays_terminal_and_frozen(self):
        # The forced tick consumes no reward or RNG. Only the terminal update books the example.
        from emergency_response.relocation import RelocationRecord
        from emergency_response.search import Route
        from emergency_response.simulation_models import AssignmentRecord
        rules = settings(max_seconds=300, horizon=500)

        class TestCoverage:
            settings = rules
            def options(self, snapshot, actions, ongoing):
                return {action: (0.0, 0.0) for action in actions}
        chosen = ("R", "B")
        move = RelocationRecord("R", 0, Route(("A", "B"), ("A->B",), 180), 180)
        record = AssignmentRecord("R", "I", 0, move.route, 180, 1800)
        snapshot = DecisionSnapshot(0, (), (), (), True)
        for training in (True, False):
            with self.subTest(training=training):
                q = LinearQ()
                day = LearningDay(q, TestCoverage(), Rewards(), (), training=training, rng=Random(31))
                self.assertIsNone(day.choose(snapshot, {STAY: None, chosen: move}, ()))
                day.departed(move)
                day.completed("Critical", True, ())
                day.choose(snapshot, {STAY: None}, ())
                self.assertEqual(day.updates, 0)
                day.completed("High", True, (record,))
                day.finish()
                self.assertAlmostEqual(day.total, 15.45)
                self.assertEqual(day.updates, int(training))
                if training:
                    self.assertAlmostEqual(day.terminal_td, 1.2875)
                    self.assertAlmostEqual(q.weights[0], .003 * 1.2875)
                else:
                    self.assertEqual(q.weights, (0,) * len(FEATURE_NAMES))

    def test_epsilon_explores_only_given_options_and_frozen_ties_stay(self):
        q = LinearQ()
        vector = (0,) * len(FEATURE_NAMES)
        choices = {STAY: vector, ("R", "A"): vector}
        self.assertEqual(q.select(choices, 0, None), (STAY, "greedy"))
        rng = Random(31)
        picks = {q.select(choices, 1, rng)[0] for _ in range(20)}
        self.assertEqual(picks, set(choices))

class RelocationRunnerTests(unittest.TestCase):
    def test_tiny_round_exports_replayable_plans_and_reloads_frozen_weights(self):
        # Exercise the actual runner with two tiny input objects, not generated experimental cohorts.
        from unittest.mock import patch
        from emergency_response.learning.relocation.training import Day, Pilot, fit, load_model, write_json

        from emergency_response.bayesian import infer_scenario
        from emergency_response.risk_routing import build_bayesian_graph

        scenario, _ = fixture([incident(location="B", timestamp=2, deadline=25)])
        demand = fit_demand([("training", scenario.incidents)])
        graph = build_bayesian_graph(scenario, infer_scenario(scenario), blocked_threshold=.2).freeze()
        with TemporaryDirectory() as work:
            root = Path(work)
            train, validation = root / "train", root / "validation"

            def fixture_day(path, **_):
                return Day(replace(scenario, directory=path), graph, {})

            # Use ordinary shortest routing in this fixture, with no HMM evidence.
            with patch.object(Day, "load", side_effect=fixture_day), patch.object(Day, "_router", return_value=None):
                references, rounds, winner, metadata = fit(
                    [train], [validation], demand, settings(staging=("B",)), Rewards(), Pilot(rounds=1),
                    threshold=0.02, workers=1, output=root / "reports",
                )
            self.assertEqual({row["policy"] for row in references}, {"strict", "heuristic"})
            row, weights = rounds[0]
            self.assertEqual(row["training_round"], 1)
            self.assertIn(winner["policy"], {"strict", "heuristic", "learned"})
            model = root / "round-1.json"
            write_json(model, {**metadata, "weights": weights})
            self.assertEqual(load_model(model)[3], weights)
            self.assertTrue((root / "reports/round-1-plans/day-01/0-learned/relocations.json").is_file())
