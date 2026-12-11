"""Verify the fixed late-admission choices and their live event handling."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from emergency_response.allocation import AllocationMemo, TeamDecisionScope
from emergency_response.learning.late_admission.allocator import LateAdmissionAllocator, simulate_late_admission
from emergency_response.models import Shift
from emergency_response.outputs import make_plan
from emergency_response.plan_validation import validate_plan
from emergency_response.simulation import build_team_candidates
from emergency_response.statistics import summarize
from emergency_response.traffic_routing import TrafficRouter
from fixtures import FakeSolver, fixture, incident, network, responder
from test_team_generation import decision, responder_view


def portfolio_fixture():
    # The anchor uses A. B has a late route to the anchored call, and only A
    # can handle blocked. The two other late jobs have independent responders.
    graph, _, _ = network([("A", "D", 1, 0), ("B", "D", 5, 0),
                           ("A", "X", 5, 0), ("B", "Y", 5, 0), ("C", "Z", 5, 0)])
    calls = [replace(incident("anchor", "D", deadline=2), priority="Critical"),
             incident("blocked", "X", deadline=2), incident("late-b", "Y", deadline=2),
             incident("late-c", "Z", deadline=2)]
    snapshot = decision(calls, [responder_view(node, node, "First aid") for node in "ABC"],
                        strict=False)
    return snapshot, build_team_candidates(snapshot, graph)


class LateAdmissionTests(unittest.TestCase):
    def test_deterministic_cache_preserves_phase_evidence_and_respects_budget(self):
        """Cached solver results keep the original phase diagnostics and cannot bypass the work limit."""
        snapshot, teams = portfolio_fixture()
        memo = AllocationMemo()
        allocator = LateAdmissionAllocator("accept", optional_work_limit=.03, memo=memo)
        cold = allocator.solve(snapshot, teams)
        with patch.object(allocator, "_solve_phase", side_effect=AssertionError("identical model")):
            warm = allocator.solve(snapshot, teams)
        self.assertEqual(warm.selected, cold.selected)
        self.assertEqual(warm.portfolio_diagnostic, replace(
            cold.portfolio_diagnostic, model_build_seconds=0.0,
            phases=tuple(replace(phase, wall_seconds=0.0) for phase in cold.portfolio_diagnostic.phases)))
        self.assertEqual(*allocator.late_admission_decisions)

        updated = LateAdmissionAllocator("accept", optional_work_limit=0.0, memo=memo)
        fresh = LateAdmissionAllocator("accept", optional_work_limit=0.0)
        self.assertEqual(updated.solve(snapshot, teams).selected, fresh.solve(snapshot, teams).selected)
        self.assertEqual(updated.late_admission_decisions, fresh.late_admission_decisions)
        self.assertTrue(updated.late_admission_decisions[0].optional_budget_unavailable)

        # A later decision has the same coverage model and new response costs.
        later = replace(snapshot, time=1.0)
        later_teams = tuple(replace(
            team, departure_time=1.0, arrival_time=team.arrival_time + 1,
            response_time=team.response_time + 1, completion_time=team.completion_time + 1,
            members=tuple(replace(member, arrival_time=member.arrival_time + 1)
                          for member in team.members),
        ) for team in teams)
        control = LateAdmissionAllocator("accept", optional_work_limit=.03)
        with (patch.object(allocator, "_solve_phase", wraps=allocator._solve_phase) as reused,
              patch.object(control, "_solve_phase", wraps=control._solve_phase) as uncached):
            self.assertEqual(allocator.solve(later, later_teams).selected,
                             control.solve(later, later_teams).selected)
        self.assertGreater(reused.call_count, 0)
        self.assertLess(reused.call_count, uncached.call_count)
        self.assertEqual(allocator.late_admission_decisions[-1], control.late_admission_decisions[-1])

    def assert_replays(self, scenario, result):
        replay = validate_plan(scenario, make_plan(result), strict_deadlines=False, team_plan=True)
        self.assertEqual(replay.errors, ())
        self.assertEqual(replay.statistics, summarize(result))

    def test_policies_share_an_identical_anchor_and_atomic_batch_extension(self):
        # A late team cannot reuse the anchored responder or replace the
        # anchored incident. Both fixed policies see the same two optional jobs.
        """Check that policies share an identical anchor and atomic batch extension."""
        snapshot, teams = portfolio_fixture()
        preserve = LateAdmissionAllocator("preserve")
        accept = LateAdmissionAllocator("accept")
        portfolio = accept.build_portfolio(snapshot, reversed(teams))
        keep = preserve.solve(snapshot, iter(teams))
        take = accept.solve(snapshot, reversed(teams))
        self.assertEqual(tuple(t.incident_id for t in keep.selected), ("anchor",))
        self.assertEqual(tuple(t.incident_id for t in take.selected), ("anchor", "late-b", "late-c"))
        self.assertEqual(keep.selected, portfolio.preserve)
        self.assertEqual(take.selected, portfolio.accept)
        self.assertEqual(portfolio.residual_candidates, 2)
        self.assertEqual(preserve.late_admission_decisions[0].extra_teams, 2)
        self.assertEqual(take.diagnostic.candidate_count, 3)
        self.assertEqual(take.portfolio_diagnostic.candidate_count, 5)
        self.assertTrue(take.diagnostic.lexicographic_optimal)

    def test_prepared_and_direct_solve_apply_every_fixed_policy(self):
        # Prepared candidates must follow the same policy and expire with their scope.
        """Check that prepared and direct solve apply every fixed policy."""
        snapshot, teams = portfolio_fixture()
        for policy, expected in (("preserve", ("anchor",)), ("accept_one", ("anchor", "late-b")),
                                 ("accept", ("anchor", "late-b", "late-c"))):
            with self.subTest(policy=policy):
                allocator = LateAdmissionAllocator(policy)
                scope = TeamDecisionScope()
                prepared = allocator.prepare(snapshot, teams, decision_scope=scope)
                solved = allocator.solve_prepared(prepared)
                self.assertEqual(tuple(t.incident_id for t in solved.selected), expected)
                self.assertEqual(solved.selected, allocator.solve(snapshot, teams).selected)
                self.assertIs(solved.decision_scope, scope)
                scope.close()
                with self.assertRaisesRegex(ValueError, "expired"):
                    allocator.solve_prepared(prepared)

    def test_anchor_uses_same_deterministic_budget_as_late_extension(self):
        # Script two proven anchor phases that spend the entire decision budget.
        # The allocator retains the anchor and records an unavailable extension.
        """Check that anchor uses same deterministic budget as late extension."""
        snapshot, teams = portfolio_fixture()
        allocator = LateAdmissionAllocator("accept")
        phases = [FakeSolver(allocator.cp), FakeSolver(allocator.cp)]
        for solver, work in zip(phases, (0.6, 0.4)):
            solver.response_proto = SimpleNamespace(deterministic_time=work)
        with patch.object(allocator, "_solve_phase", side_effect=[
                (solver, allocator.cp.OPTIMAL) for solver in phases]) as solve:
            result = allocator.solve(snapshot, teams)
        self.assertEqual([call.args[1] for call in solve.call_args_list], [1.0, 0.4])
        self.assertEqual(tuple(t.incident_id for t in result.selected), ("anchor",))
        self.assertTrue(result.diagnostic.lexicographic_optimal)
        self.assertFalse(result.portfolio_diagnostic.lexicographic_optimal)
        observed, = allocator.late_admission_decisions
        self.assertEqual(observed.optional_status, "BUDGET_EXHAUSTED")
        self.assertTrue(observed.optional_budget_unavailable)
        self.assertEqual(observed.work_used, 1.0)
        self.assertEqual(observed.distinct_actions, 2)

    def test_solver_reported_overrun_is_visible_and_blocks_further_phases(self):
        # A phase can report more work than requested. Record the request and actual
        # work separately, and do not try to solve the full extension afterwards.
        """Check that solver reported overrun is visible and blocks further phases."""
        snapshot, teams = portfolio_fixture()
        allocator = LateAdmissionAllocator("accept_one")
        phases = [FakeSolver(allocator.cp), FakeSolver(allocator.cp)]
        for solver, work in zip(phases, (0.6, 0.45)):
            solver.response_proto = SimpleNamespace(deterministic_time=work)
        with patch.object(allocator, "_solve_phase", side_effect=[
                (solver, allocator.cp.OPTIMAL) for solver in phases]) as solve:
            result = allocator.solve(snapshot, teams)
        self.assertEqual(solve.call_count, 2)
        self.assertEqual(tuple(t.incident_id for t in result.selected), ("anchor", "late-b"))
        overrun = result.diagnostic.phases[-1]
        self.assertEqual(overrun.requested_work, 0.4)
        self.assertAlmostEqual(overrun.work_overrun, 0.05)
        observed, = allocator.late_admission_decisions
        self.assertEqual(observed.overrunning_phases, 1)
        self.assertTrue(observed.selected_optimal)
        self.assertFalse(result.portfolio_diagnostic.lexicographic_optimal)

    def test_accept_one_prioritizes_occupation_after_incident_priority(self):
        # All three teams are late. The lower-priority team uses fewer seconds;
        # of the two High incidents, the shorter occupation wins despite a longer wait.
        """Accept-one ranks candidate priority before comparing the responders' commitment time."""
        graph, _, _ = network([("A", "X", 1, 0), ("B", "Y", 2, 0), ("C", "Z", 0, 0)])
        calls = [
            incident("old", "X", deadline=8, treatment=0),
            incident("new", "Y", timestamp=10, deadline=11, treatment=0),
            replace(incident("lower", "Z", deadline=8, treatment=0), priority="Low"),
        ]
        snapshot = decision(calls, [responder_view(node, node, "First aid") for node in "ABC"],
                            now=10, strict=False)
        teams = build_team_candidates(snapshot, graph)
        full = LateAdmissionAllocator("accept_one")
        fast = LateAdmissionAllocator("accept_one", preview_full_portfolio=False)
        choices = full.build_portfolio(snapshot, teams)
        self.assertEqual(choices.distinct_actions, 3)
        self.assertEqual(tuple(t.incident_id for t in choices.accept_one), ("old",))
        with patch.object(fast, "_solve_phase", side_effect=AssertionError("no anchor or full preview")):
            self.assertEqual(fast.solve(snapshot, teams).selected, choices.accept_one)

    def test_fixed_preserve_can_skip_late_candidates_without_changing_execution(self):
        # Preserve leaves the expired call pending while dispatching the timely one at
        # a later event. Skipping late routes must leave assignments and events intact.
        """Check that fixed preserve can skip late candidates without changing execution."""
        scenario, graph = fixture([incident("expired", deadline=2),
                                   incident("timely", "A", timestamp=3, deadline=4)])
        full = simulate_late_admission(scenario, graph, LateAdmissionAllocator("preserve"))
        fast = simulate_late_admission(scenario, graph, LateAdmissionAllocator(
            "preserve", preview_full_portfolio=False))
        self.assertEqual((fast.assignments, fast.events), (full.assignments, full.events))
        self.assertEqual(summarize(fast), summarize(full))
        self.assert_replays(scenario, fast)

    def test_uncapped_hmm_cache_is_local_to_one_run(self):
        # The same late route is reconsidered at release and deadline. It is
        # computed once per run with the built-in router and never reused across days.
        """Check that uncapped HMM cache is local to one run."""
        scenario, graph = fixture([incident(deadline=2)])
        _, _, router = network([("A", "B", 5, 0), ("B", "A", 3, 0)])
        original = TrafficRouter.__call__
        uncapped = []

        def count_calls(planner, graph, start, goal, *, max_seconds=None):
            if max_seconds is None:
                uncapped.append((start, goal))
            return original(planner, graph, start, goal, max_seconds=max_seconds)

        with patch.object(TrafficRouter, "__call__", new=count_calls):
            for runs in (1, 2):
                allocator = LateAdmissionAllocator("preserve")
                result = simulate_late_admission(scenario, graph, allocator, route_planner=router)
                self.assertEqual(uncapped, [("A", "B")] * runs)
                self.assertEqual([d.extra_teams for d in allocator.late_admission_decisions], [1, 1])
                self.assert_replays(scenario, result)

    def test_route_preference_respects_feasible_deadline_only_in_opt_in_mode(self):
        # An exposure-saving detour takes 21 seconds. The prototype uses the
        # timely 20-second path where possible and permits the detour otherwise.
        """Check that route preference respects deadline feasibility only in opt-in mode."""
        graph, _, router = network([("A", "B", 10, .9), ("B", "D", 10, .9),
                                   ("A", "C", 10, .1), ("C", "D", 11, .1)],
                                  policy="bounded", max_extra_fraction=.05)
        for deadline, expected in ((20, (20, True)), (19, (21, False))):
            with self.subTest(deadline=deadline):
                snapshot = decision([incident(location="D", deadline=deadline)],
                                    [responder_view("R", "A", "First aid")], strict=False)
                legacy, = build_team_candidates(snapshot, graph, route_planner=router)
                guarded, = build_team_candidates(snapshot, graph, route_planner=router,
                                                 prefer_on_time_routes=True)
                self.assertEqual((legacy.arrival_time, legacy.on_time), (21, False))
                self.assertEqual((guarded.arrival_time, guarded.on_time), expected)

    def test_empty_preserve_reconsiders_the_incident_at_a_shift_start(self):
        # At time zero only the slow responder can be sent. A new shift at
        # time three makes the same incident feasible on time at its own node.
        """Check that a preserve decision that commits nobody reconsiders the incident at a shift start."""
        scenario, graph = fixture([incident(location="C", deadline=5)],
                                  [responder("slow", "A"), responder("fast", "C")],
                                  edges=(("A", "C", 9),))
        scenario = replace(scenario, shifts=(Shift("slow", 0, 15), Shift("fast", 3, 15)))
        for policy, expected in (("preserve", ("fast", 3, 3)), ("accept", ("slow", 0, 9))):
            with self.subTest(policy=policy):
                allocator = LateAdmissionAllocator(policy)
                result = simulate_late_admission(scenario, graph, allocator)
                assignment, = result.assignments
                self.assertEqual((assignment.responder_id, assignment.departure_time,
                                  assignment.arrival_time), expected)
                self.assertEqual(allocator.late_admission_decisions[0].extra_teams, 1)
                self.assert_replays(scenario, result)

    def test_same_time_completion_reopens_a_deferred_optional_dispatch(self):
        # The only responder comes on duty when a zero-duration Critical call
        # is released. Once it completes, the responder can take the earlier
        # late call at the same timestamp. Export must preserve this order.
        """Check that same-time completion reopens a deferred optional dispatch."""
        calls = [incident("a-late", "C", deadline=1, treatment=0),
                 replace(incident("z-critical", "C", timestamp=2, deadline=2, treatment=0),
                         priority="Critical")]
        scenario, graph = fixture(calls, [responder("R", "C")])
        scenario = replace(scenario, shifts=(Shift("R", 2, 4),))
        allocator = LateAdmissionAllocator("accept")
        result = simulate_late_admission(scenario, graph, allocator)
        self.assertEqual([(row["incident_id"], row["time"]) for row in make_plan(result)],
                         [("z-critical", 2), ("a-late", 2)])
        self.assertEqual([d.selected_action for d in allocator.late_admission_decisions if d.time == 2],
                         ["preserve", "accept"])
        self.assert_replays(scenario, result)

    def test_optional_multiskill_job_commits_the_whole_team(self):
        # Two responders are required. The faster member waits for the second
        # and both stay occupied through treatment, even after their shifts end.
        """Check that optional multi-skill job commits the whole team."""
        aid = responder("aid", "A")
        rescue = replace(responder("rescue", "B"), capabilities=frozenset({"Rescue"}))
        scenario, graph = fixture([incident(location="C", deadline=2, treatment=5,
                                             capability="First aid;Rescue")],
                                  [aid, rescue], edges=(("A", "C", 1), ("B", "C", 3)))
        scenario = replace(scenario, shifts=(Shift("aid", 0, 2), Shift("rescue", 0, 2)))
        result = simulate_late_admission(scenario, graph, LateAdmissionAllocator("accept"))
        self.assertEqual([(row.responder_id, row.departure_time, row.arrival_time, row.completion_time)
                          for row in result.assignments], [("aid", 0, 1, 8), ("rescue", 0, 3, 8)])
        self.assert_replays(scenario, result)

    def test_empty_preserve_closes_pending_work_when_event_queue_drains(self):
        # Rechecking at the deadline still yields an empty action. It neither
        # reschedules itself nor repeatedly calls CP-SAT at that timestamp.
        """Check that a preserve decision that commits nobody closes pending work when event queue drains."""
        scenario, graph = fixture([incident(deadline=2)])
        allocator = LateAdmissionAllocator("preserve")
        result = simulate_late_admission(scenario, graph, allocator)
        self.assertEqual(result.assignments, ())
        self.assertEqual(result.incidents[0].status, "closed_unassigned")
        self.assertEqual([entry.time for entry in allocator.late_admission_decisions], [0, 2])
        self.assert_replays(scenario, result)
