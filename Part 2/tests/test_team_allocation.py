"""Verify standalone team selection and the shared lexicographic solver."""

from dataclasses import replace
from itertools import product
from math import ceil
import random
import unittest
from unittest.mock import patch

from emergency_response.allocation import CspDispatcher, CspTeamAllocator
from emergency_response.simulation import build_team_candidates
from emergency_response.simulation_models import Candidate
from fixtures import FakeSolver, incident, network
from test_team_generation import decision, responder_view


def selection(result):
    return {team.incident_id: tuple(member.responder_id for member in team.members)
            for team in result.selected}


def score(snapshot, selected):
    priorities = {view.incident.id: view.incident.priority for view in snapshot.incidents}
    levels = ("Critical", "High", "Medium", "Low")
    coverage = tuple(sum(priorities[team.incident_id] == level for team in selected) for level in levels)
    on_time = tuple(sum(team.on_time and priorities[team.incident_id] == level for team in selected)
                    for level in levels)
    cost = sum(ceil(team.response_time * 1000) for team in selected)
    return coverage + (() if snapshot.strict_deadlines else on_time) + (-cost,)


def exact_score(snapshot, candidates):
    # Independent reference: choose no team or one team per incident, then reject
    # combinations that reuse any responder. No CP-SAT constraints are consulted.
    choices = [(None,) + tuple(team for team in candidates if team.incident_id == view.incident.id)
               for view in snapshot.incidents]
    best = score(snapshot, ())
    for combination in product(*choices):
        chosen = tuple(team for team in combination if team is not None)
        used = [member.responder_id for team in chosen for member in team.members]
        if len(used) == len(set(used)):
            best = max(best, score(snapshot, chosen))
    return best


def contested_decision(*, strict=True, deadline=30):
    critical = replace(incident("critical", "C", deadline=deadline, capability="First aid;Rescue"),
                       priority="Critical")
    high = incident("high", "H", deadline=30, capability="Security")
    responders = [responder_view("solo", "S", "First aid", "Rescue", "Security"),
                  responder_view("aid", "A", "First aid"), responder_view("rescue", "B", "Rescue")]
    graph, _, _ = network([("S", "C", 10, 0), ("A", "C", 19, 0),
                           ("B", "C", 20, 0), ("S", "H", 5, 0)])
    snapshot = decision([critical, high], responders, strict=strict)
    return snapshot, build_team_candidates(snapshot, graph)


class TeamAllocationTests(unittest.TestCase):
    def test_disjoint_options_for_the_same_incident_cannot_both_be_selected(self):
        # The responder constraints alone would allow both singleton teams.
        # One incident can contribute only one coverage unit.
        """Check that disjoint options for the same incident cannot both be selected."""
        graph, _, _ = network([("A", "D", 1, 0), ("B", "D", 2, 0)])
        snapshot = decision([incident(location="D")], [responder_view("a", "A", "First aid"),
                                                     responder_view("b", "B", "First aid")])
        result = CspTeamAllocator().solve(snapshot, build_team_candidates(snapshot, graph))
        self.assertEqual(selection(result), {"I": ("a",)})
        self.assertEqual(result.diagnostic.phases[0].objective_value, 1)

    def test_critical_team_can_use_two_responders_instead_of_two_lower_priority_calls(self):
        # Serving the Critical team consumes both responders. Two High calls
        # would give higher raw coverage but must lose the Critical phase.
        """The priority objective can dispatch a two-person Critical team ahead of two lower-priority calls."""
        graph, _, _ = network([("A", "D", 2, 0), ("B", "D", 2, 0),
                               ("A", "H1", 1, 0), ("B", "H2", 1, 0)])
        calls = [replace(incident("critical", "D", capability="First aid;Rescue"), priority="Critical"),
                 incident("high1", "H1"), incident("high2", "H2", capability="Rescue")]
        snapshot = decision(calls, [responder_view("a", "A", "First aid"),
                                    responder_view("b", "B", "Rescue")])
        result = CspTeamAllocator().solve(snapshot, build_team_candidates(snapshot, graph))
        self.assertEqual(selection(result), {"critical": ("a", "b")})
        self.assertEqual([p.objective_value for p in result.diagnostic.phases[:2]], [1, 0])

    def test_slower_critical_team_leaves_solo_responder_free_for_high_call(self):
        # Choosing both Critical options would double-count the incident and
        # would reuse the solo responder if also sent to the High call.
        """Check that slower critical team leaves solo responder free for high call."""
        snapshot, candidates = contested_decision()
        result = CspTeamAllocator().solve(snapshot, candidates)
        self.assertEqual(selection(result), {"critical": ("aid", "rescue"), "high": ("solo",)})
        self.assertEqual({phase.name: phase.objective_value for phase in result.diagnostic.phases},
                         {"coverage_Critical": 1, "coverage_High": 1, "response_milliseconds": 25000})
        self.assertTrue(result.diagnostic.lexicographic_optimal)

    def test_three_members_count_one_incident_and_one_response_including_wait(self):
        # At time 10 the call has waited eight seconds. Full coverage takes five
        # more seconds, and all three members still contribute a single cost.
        """Count a three-person team as one handled incident, and measure response through the final team arrival."""
        graph, _, _ = network([("A", "D", 1, 0), ("B", "D", 4, 0), ("C", "D", 5, 0)])
        call = incident(location="D", timestamp=2, deadline=30, treatment=100,
                        capability="First aid;Rescue;Security")
        snapshot = decision([call], [responder_view("a", "A", "First aid"),
                                     responder_view("b", "B", "Rescue"),
                                     responder_view("c", "C", "Security")], now=10)
        result = CspTeamAllocator().solve(snapshot, build_team_candidates(snapshot, graph))
        self.assertEqual(selection(result), {"I": ("a", "b", "c")})
        self.assertEqual([p.objective_value for p in result.diagnostic.phases], [1, 13000])

    def test_current_objective_can_prefer_more_responders_for_a_tiny_gain(self):
        # Preserve the baseline objective as requested. It has no responder
        # or occupation cost, so a barely faster two-person team can win.
        """Check that current objective can prefer more responders for a tiny gain."""
        graph, _, _ = network([("S", "D", 10.02, 0), ("A", "D", 9, 0), ("B", "D", 10.01, 0)])
        snapshot = decision([incident(location="D", capability="First aid;Rescue")],
                            [responder_view("solo", "S", "First aid", "Rescue"),
                             responder_view("aid", "A", "First aid"),
                             responder_view("rescue", "B", "Rescue")])
        result = CspTeamAllocator().solve(snapshot, build_team_candidates(snapshot, graph))
        self.assertEqual(selection(result), {"I": ("aid", "rescue")})

    def test_allow_late_can_trade_critical_timeliness_for_more_total_coverage(self):
        # The Critical count is tied. High coverage wins before the on-time
        # phases. Strict mode excludes the late pair and keeps Critical on time.
        """Allow-late can accept a Critical delay when the documented objective handles more incidents overall."""
        late, late_candidates = contested_decision(strict=False, deadline=15)
        strict, strict_candidates = contested_decision(deadline=15)
        allocator = CspTeamAllocator()
        late_result = allocator.solve(late, late_candidates)
        self.assertEqual(selection(late_result), {"critical": ("aid", "rescue"), "high": ("solo",)})
        self.assertFalse(late_result.selected[0].on_time)
        self.assertEqual(selection(allocator.solve(strict, strict_candidates)), {"critical": ("solo",)})

    def test_allow_late_protects_critical_timeliness_when_coverage_is_tied(self):
        # Both decisions serve both calls. The faster total would make Critical
        # late, so the on-time Critical phase selects the slower total instead.
        """Check that allow late protects critical timeliness when coverage is tied."""
        critical = replace(incident("critical", "C", deadline=5), priority="Critical")
        high = incident("high", "H", deadline=15)
        graph, _, _ = network([("A", "C", 4, 0), ("B", "C", 6, 0),
                               ("A", "H", 1, 0), ("B", "H", 10, 0)])
        snapshot = decision([critical, high], [responder_view("a", "A", "First aid"),
                                               responder_view("b", "B", "First aid")], strict=False)
        result = CspTeamAllocator().solve(snapshot, build_team_candidates(snapshot, graph))
        self.assertEqual(selection(result), {"critical": ("a",), "high": ("b",)})
        self.assertEqual([p.objective_value for p in result.diagnostic.phases], [1, 1, 1, 1, 14000])

    def test_seeded_small_batches_match_exhaustive_allocation_scores(self):
        # Check the whole lexicographic vector in both modes. Comparing scores
        # permits different selected IDs when the model has a genuine tie.
        """Check that seeded small batches match exhaustive allocation scores."""
        rng = random.Random(20261206)
        skills = ("First aid", "Rescue", "Security")
        levels = ("Critical", "High", "Medium", "Low")
        allocator = CspTeamAllocator()
        for trial in range(48):
            responders = [responder_view(str(i), f"R{i}", *rng.sample(skills, rng.randint(1, 3)))
                          for i in range(4)]
            calls = [replace(incident(str(i), f"D{i}", timestamp=rng.randint(0, 3),
                                      deadline=rng.randint(4, 14),
                                      capability=";".join(rng.sample(skills, rng.randint(1, 3)))),
                             priority=rng.choice(levels)) for i in range(3)]
            graph, _, _ = network([(f"R{r}", f"D{i}", rng.randint(0, 10), 0)
                                   for r in range(4) for i in range(3)])
            snapshot = decision(calls, responders, now=4, strict=trial % 2 == 0)
            candidates = build_team_candidates(snapshot, graph)
            result = allocator.solve(snapshot, reversed(candidates))
            with self.subTest(trial=trial):
                self.assertTrue(result.diagnostic.lexicographic_optimal)
                self.assertEqual(score(snapshot, result.selected), exact_score(snapshot, candidates))
                used = [member.responder_id for team in result.selected for member in team.members]
                self.assertEqual(len(used), len(set(used)))

    def test_singleton_teams_match_the_legacy_dispatcher_objectives(self):
        # Give both adapters the same single-responder options and compare
        # phase values, which are independent of equivalent tie choices.
        """Check that one-person teams match the legacy dispatcher objectives."""
        graph, _, _ = network([("A", "C", 1, 0), ("B", "C", 2, 0),
                               ("A", "D", 2, 0), ("B", "D", 5, 0)])
        snapshot = decision([incident("one", "C"), incident("two", "D", deadline=3)],
                            [responder_view("a", "A", "First aid"),
                             responder_view("b", "B", "First aid")], strict=False)
        teams = build_team_candidates(snapshot, graph)
        legacy_options = tuple(Candidate(t.members[0].responder_id, t.incident_id,
                                         t.members[0].route, t.arrival_time, t.completion_time, t.on_time)
                               for t in teams)
        legacy = CspDispatcher()
        legacy(replace(snapshot, candidates=legacy_options))
        result = CspTeamAllocator().solve(snapshot, teams)
        self.assertEqual([(p.name, p.objective_value) for p in legacy.diagnostics[-1].phases],
                         [(p.name, p.objective_value) for p in result.diagnostic.phases])

    def test_candidate_validation_rejects_bad_coverage_members_and_times(self):
        # Prepared choices must not carry forged skills, reused members,
        # inconsistent timestamps, an unknown responder, or a duplicate team.
        """Reject a candidate with incomplete skill coverage, invalid team members, or inconsistent travel times."""
        snapshot, candidates = contested_decision()
        team = next(t for t in candidates if len(t.members) == 2)
        first, second = team.members
        allocator = CspTeamAllocator()
        invalid = (
            (replace(team, members=(first,)), "cover"),
            (replace(team, members=(first, first)), "repeats"),
            (replace(team, members=(replace(first, skills=frozenset({"Rescue"})), second)), "skill"),
            (replace(team, members=(replace(first, responder_id="unknown"), second)), "unknown responder"),
            (replace(team, members=(replace(first, arrival_time=0), second)), "arrival time"),
            (replace(team, response_time=team.response_time + 1), "modeled times"),
            (replace(team, on_time=False), "on_time"),
            (replace(team, members=team.members + next(t.members for t in candidates
                                                      if t.incident_id == "critical" and len(t.members) == 1)),
             "inclusion-minimal"),
        )
        for candidate, error in invalid:
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    allocator.prepare(snapshot, [candidate])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            allocator.prepare(snapshot, [team, replace(team, members=tuple(reversed(team.members)))])

    def test_rejects_ineligible_future_and_late_candidates(self):
        # Reusing a preview under a stricter or different snapshot must fail
        # rather than silently offering the stale team to the optimizer.
        """Reject ineligible future and late candidates."""
        snapshot, candidates = contested_decision(strict=False, deadline=15)
        team = next(t for t in candidates if len(t.members) == 2)
        allocator = CspTeamAllocator()
        with self.assertRaisesRegex(ValueError, "Late team"):
            allocator.prepare(replace(snapshot, strict_deadlines=True), [team])
        off_duty = tuple(replace(r, on_duty=False) if r.id == "aid" else r for r in snapshot.responders)
        with self.assertRaisesRegex(ValueError, "duty"):
            allocator.prepare(replace(snapshot, responders=off_duty), [team])
        first, second = snapshot.incidents
        future = replace(first, incident=replace(first.incident, timestamp=1))
        with self.assertRaisesRegex(ValueError, "unreleased"):
            allocator.prepare(replace(snapshot, incidents=(future, second)), [team])

    def test_prepared_batch_can_be_resolved_without_validating_again(self):
        # The prepared object freezes the choices and is reusable for later
        # alternatives without invoking the candidate validator again.
        """Check that already prepared batch can be resolved without validating again."""
        snapshot, candidates = contested_decision()
        allocator = CspTeamAllocator()
        prepared = allocator.prepare(snapshot, candidates)
        with patch("emergency_response.allocation._validate_team") as validate:
            first = allocator.solve_prepared(prepared)
            second = allocator.solve_prepared(prepared)
            validate.assert_not_called()
        self.assertEqual(first.selected, second.selected)
        self.assertGreater(first.diagnostic.model_build_seconds, 0)
        self.assertGreater(first.diagnostic.solver_seconds, 0)

    def test_interrupted_phases_retain_incumbent_without_claiming_proof(self):
        # UNKNOWN cannot expose solution values. Preserve the proven earlier
        # coverage incumbent, report the interrupted phase and name skipped phases.
        """A solver phase stopped by its budget returns its best feasible batch without claiming optimality."""
        snapshot, candidates = contested_decision(strict=False)
        allocator = CspTeamAllocator()
        proven = FakeSolver(allocator.cp, selected=False)
        unknown = FakeSolver(allocator.cp, readable=False)
        with patch.object(allocator, "_solve_phase", side_effect=[
                (proven, allocator.cp.OPTIMAL), (unknown, allocator.cp.UNKNOWN)]):
            result = allocator.solve(snapshot, candidates)
        diagnostic = result.diagnostic
        self.assertEqual([(p.name, p.status) for p in diagnostic.phases],
                         [("coverage_Critical", "OPTIMAL"), ("coverage_High", "UNKNOWN")])
        self.assertEqual(diagnostic.unattempted_phases,
                         ("on_time_Critical", "on_time_High", "response_milliseconds"))
        self.assertEqual(diagnostic.fallback_reason, "previous_incumbent_retained")
        self.assertFalse(diagnostic.lexicographic_optimal)
        self.assertEqual(unknown.value_calls, 0)

    def test_feasible_incumbent_and_exhausted_budget_are_reported_separately(self):
        # FEASIBLE gives a usable yet unproven team. A zero budget offers no
        # incumbent, while an empty candidate set has no phases to optimize.
        """Check that feasible incumbent and exhausted budget are reported separately."""
        snapshot, candidates = contested_decision()
        team = next(t for t in candidates if len(t.members) == 2)
        allocator = CspTeamAllocator()
        feasible = FakeSolver(allocator.cp)
        with patch.object(allocator, "_solve_phase", return_value=(feasible, allocator.cp.FEASIBLE)):
            result = allocator.solve(snapshot, [team])
        self.assertEqual(result.selected, (team,))
        self.assertEqual(result.diagnostic.phases[0].status, "FEASIBLE")
        self.assertFalse(result.diagnostic.lexicographic_optimal)
        exhausted = CspTeamAllocator(time_limit_seconds=0).solve(snapshot, [team])
        self.assertEqual(exhausted.selected, ())
        self.assertEqual(exhausted.diagnostic.status, "BUDGET_EXHAUSTED")
        self.assertEqual(exhausted.diagnostic.fallback_reason, "no_incumbent_available")
        self.assertFalse(exhausted.diagnostic.lexicographic_optimal)
        self.assertEqual(allocator.solve(snapshot, []).diagnostic.status, "NO_CANDIDATES")
