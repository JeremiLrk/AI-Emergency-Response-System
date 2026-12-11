"""Verify the shared execution engine on whole responder teams."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from emergency_response.allocation import CspTeamAllocator
from emergency_response.models import Shift
from emergency_response.simulation import _Simulator, simulate_teams
from emergency_response.statistics import summarize
from fixtures import FakeSolver, fixture, incident, responder
from test_team_allocation import contested_decision


def specialists(*, at_scene=False):
    return (responder("aid", "C" if at_scene else "A"),
            replace(responder("rescue", "C" if at_scene else "B"),
                    capabilities=frozenset({"Rescue"})))


def team_call(id="team", **kwargs):
    return incident(id, "C", capability="First aid;Rescue", **kwargs)


def team_fixture(jobs, *, shifts=None, at_scene=False):
    scenario, graph = fixture(jobs, responders=specialists(at_scene=at_scene),
                              edges=(("A", "C", 2), ("B", "C", 7)))
    return replace(scenario, shifts=shifts), graph


class TeamExecutionTests(unittest.TestCase):
    def test_waiting_member_stays_occupied_and_both_release_at_full_completion(self):
        # The aid member arrives early, misses the chance to take a second call,
        # goes off duty while waiting, then starts the next shift at the scene.
        """Check that waiting member stays occupied and both release at full completion."""
        calls = [team_call(deadline=7, treatment=3),
                 incident("overlap", "C", timestamp=4, deadline=4),
                 incident("followup", "C", timestamp=11, deadline=12, treatment=0)]
        shifts = (Shift("aid", 0, 5), Shift("aid", 12, 20), Shift("rescue", 0, 20))
        scenario, graph = team_fixture(calls, shifts=shifts)
        engine = _Simulator(scenario, graph, CspTeamAllocator(deterministic_work_limit=1),
                            True, (), record_diagnostics=False, team_mode=True)
        views = []
        snapshot = engine._snapshot

        def capture(checks=None):
            view = snapshot(checks)
            views.append(view)
            return view

        with patch.object(engine, "_snapshot", side_effect=capture):
            result = engine.run()
        by_time = {view.time: view for view in views}
        waiting = by_time[4].responders[0]
        self.assertEqual((waiting.status, waiting.location, waiting.on_duty, waiting.available_at),
                         ("waiting", "C", True, 10))
        self.assertFalse(waiting.can_dispatch)
        self.assertEqual([(r.status, r.on_duty) for r in by_time[7].responders],
                         [("treating", False), ("treating", True)])
        self.assertEqual([(r.status, r.location, r.can_dispatch) for r in by_time[10].responders],
                         [("available", "C", False), ("available", "C", True)])
        self.assertEqual([(e.time, e.kind, e.responder_id) for e in result.events
                          if e.incident_id == "team" and e.kind in {"arrival", "treatment_start", "completion"}],
                         [(2, "arrival", "aid"), (7, "arrival", "rescue"),
                          (7, "treatment_start", None), (10, "completion", None)])
        self.assertEqual([(a.incident_id, a.departure_time, a.route.nodes) for a in result.assignments],
                         [("team", 0, ("A", "C")), ("team", 0, ("B", "C")),
                          ("followup", 12, ("C",))])
        completed = next(v for v in result.incidents if v.incident.id == "team")
        self.assertEqual((completed.arrival_time, completed.completion_time, completed.deadline_result),
                         (7, 10, "met"))

    def test_late_team_finishes_and_statistics_count_incidents_not_members(self):
        # The first member arriving on time does not make the team on time.
        # The expired team remains committed, and the next call waits for completion.
        """Check that late team finishes and statistics count incidents not members."""
        calls = [team_call(deadline=5, treatment=3),
                 incident("ontime", "C", timestamp=8, deadline=11, treatment=0),
                 incident("unhandled", "C", deadline=6, capability="Security")]
        scenario, graph = team_fixture(calls)
        result = simulate_teams(scenario, graph, strict_deadlines=False)
        by_id = {view.incident.id: view for view in result.incidents}
        self.assertEqual((by_id["team"].arrival_time, by_id["team"].completion_time,
                          by_id["team"].deadline_result), (7, 10, "missed"))
        self.assertEqual(by_id["ontime"].arrival_time, 10)
        self.assertEqual(by_id["unhandled"].status, "closed_unassigned")
        stats = summarize(result)
        self.assertEqual((stats.completed_on_time, stats.completed_late, stats.unhandled,
                          stats.responders_used, stats.average_response_seconds), (1, 1, 1, 2, 4.5))

    def test_strict_team_rejection_leaves_no_partial_dispatch(self):
        # One specialist can arrive before the deadline, but the complete
        # team cannot. Nobody may be sent on the strict plan.
        """Check that strict team rejection leaves no partial dispatch."""
        scenario, graph = team_fixture([team_call(deadline=5)])
        result = simulate_teams(scenario, graph)
        self.assertEqual(result.assignments, ())
        self.assertEqual(result.incidents[0].deadline_result, "missed")
        self.assertTrue(all(r.can_dispatch for r in result.responders))

    def test_zero_duration_teams_can_reuse_members_after_same_time_completion(self):
        # Equal departure timestamps are legal when the first zero-duration
        # team finishes before the second dispatch at that same timestamp.
        """Check that zero duration teams can reuse members after same-time completion."""
        calls = [replace(team_call("first", deadline=0, treatment=0), priority="Critical"),
                 team_call("second", deadline=0, treatment=0)]
        scenario, graph = team_fixture(calls, at_scene=True)
        result = simulate_teams(scenario, graph)
        self.assertEqual([(a.incident_id, a.responder_id, a.departure_time) for a in result.assignments],
                         [("first", "aid", 0), ("first", "rescue", 0),
                          ("second", "aid", 0), ("second", "rescue", 0)])
        timeline = [(e.incident_id, e.kind) for e in result.events
                    if e.kind in {"treatment_start", "completion", "dispatch"}]
        self.assertEqual(timeline, [
            ("first", "dispatch"), ("first", "dispatch"), ("first", "treatment_start"),
            ("first", "completion"), ("second", "dispatch"), ("second", "dispatch"),
            ("second", "treatment_start"), ("second", "completion"),
        ])
        self.assertEqual(summarize(result).completed_on_time, 2)

    def test_conflicting_same_time_batch_changes_no_state(self):
        # Both zero-duration teams would be feasible sequentially, but they
        # cannot reserve the same responders in one allocator result.
        """Check that conflicting same-time batch changes no state."""
        class ConflictingAllocator(CspTeamAllocator):
            def solve(self, snapshot, candidates, *, decision_scope=None):
                result = super().solve(snapshot, candidates, decision_scope=decision_scope)
                return replace(result, selected=candidates)

        scenario, graph = team_fixture([team_call("first", treatment=0),
                                        team_call("second", treatment=0)], at_scene=True)
        engine = _Simulator(scenario, graph, ConflictingAllocator(), True, (),
                            record_diagnostics=False, team_mode=True)
        with self.assertRaisesRegex(ValueError, "repeats"):
            engine.run()
        self.assertEqual(engine.assignments, [])
        self.assertEqual(engine.active_teams, {})
        self.assertTrue(all(v.status == "pending" for v in engine.revealed.values()))
        self.assertTrue(all(state.view.can_dispatch for state in engine.responders.values()))
        self.assertFalse(any(kind == "arrival" for _, _, kind, _ in engine.queue))

    def test_malformed_second_team_does_not_commit_a_valid_first_team(self):
        # A corrupt selection in an otherwise compatible batch must leave even
        # the valid first assignment uncommitted.
        """Check that malformed second team does not commit a valid first team."""
        class CorruptAllocator(CspTeamAllocator):
            def solve(self, snapshot, candidates, *, decision_scope=None):
                result = super().solve(snapshot, candidates, decision_scope=decision_scope)
                first, second = result.selected
                corrupt = replace(second, completion_time=second.completion_time + 1)
                return replace(result, selected=(first, corrupt))

        calls = [incident("aid", "C"), incident("rescue", "C", capability="Rescue")]
        scenario, graph = team_fixture(calls)
        engine = _Simulator(scenario, graph, CorruptAllocator(), True, (),
                            record_diagnostics=False, team_mode=True)
        with self.assertRaisesRegex(ValueError, "Ineligible team dispatch"):
            engine.run()
        self.assertEqual(engine.assignments, [])
        self.assertFalse(any(event.kind == "dispatch" for event in engine.log))

    def test_old_result_cannot_commit_during_a_new_decision_at_the_same_time(self):
        # A zero-duration completion opens a new decision at time zero. Even
        # if a callback returns an old result, the current scope rejects it.
        """Check that old result cannot commit during a new decision at the same-time."""
        class StaleAllocator(CspTeamAllocator):
            old_result = None

            def solve(self, snapshot, candidates, *, decision_scope=None):
                if self.old_result is not None:
                    return self.old_result
                self.old_result = super().solve(snapshot, candidates, decision_scope=decision_scope)
                return self.old_result

        calls = [replace(team_call("first", treatment=0), priority="Critical"),
                 team_call("second", treatment=0)]
        scenario, graph = team_fixture(calls, at_scene=True)
        engine = _Simulator(scenario, graph, StaleAllocator(), True, (),
                            record_diagnostics=False, team_mode=True)
        with self.assertRaisesRegex(ValueError, "outside the current decision scope"):
            engine.run()
        self.assertEqual([a.incident_id for a in engine.assignments], ["first", "first"])
        self.assertEqual(engine.now, 0)
        self.assertEqual(engine.revealed["first"].status, "completed")

    def test_live_prepared_batch_expires_and_cannot_be_solved_again(self):
        # Preparation is reusable inside its decision only. A captured object
        # cannot be optimized again after the engine has committed and advanced.
        """A prepared allocation from a past decision cannot be solved again after that decision closes."""
        class CapturingAllocator(CspTeamAllocator):
            def solve(self, snapshot, candidates, *, decision_scope=None):
                self.prepared = self.prepare(snapshot, candidates, decision_scope=decision_scope)
                return self.solve_prepared(self.prepared)

        allocator = CapturingAllocator()
        scenario, graph = team_fixture([team_call()])
        simulate_teams(scenario, graph, allocator)
        with self.assertRaisesRegex(ValueError, "expired"):
            allocator.solve_prepared(allocator.prepared)

    def test_deterministic_budget_is_shared_across_phases(self):
        # Once the first two proven phases spend the work allowance, the
        # response phase is reported as interrupted and the incumbent survives.
        """Every solver phase draws from the same deterministic work allowance."""
        snapshot, candidates = contested_decision()
        allocator = CspTeamAllocator(deterministic_work_limit=1)
        first = FakeSolver(allocator.cp, selected=False)
        second = FakeSolver(allocator.cp, selected=False)
        first.response_proto = SimpleNamespace(deterministic_time=0.6)
        second.response_proto = SimpleNamespace(deterministic_time=0.4)
        with patch.object(allocator, "_solve_phase", side_effect=[
                (first, allocator.cp.OPTIMAL), (second, allocator.cp.OPTIMAL)]) as solve:
            result = allocator.solve(snapshot, candidates)
        self.assertEqual([call.args[1] for call in solve.call_args_list], [1, 0.4])
        self.assertEqual([p.status for p in result.diagnostic.phases],
                         ["OPTIMAL", "OPTIMAL", "BUDGET_EXHAUSTED"])
        self.assertFalse(result.diagnostic.lexicographic_optimal)

    def test_same_config_replays_after_an_independent_day(self):
        # Repeated episodes reset positions, commitments, and decision scopes.
        # Solver wall times may differ, so compare modeled execution results.
        """The same simulator configuration reproduces its results after running a different day."""
        scenario, graph = team_fixture([team_call("one"), incident("two", "C", timestamp=3)])
        first = simulate_teams(scenario, graph)
        simulate_teams(replace(scenario, incidents=()), graph)
        self.assertEqual(first, simulate_teams(scenario, graph))
