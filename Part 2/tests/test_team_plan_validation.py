"""Reconstruct team plans from source data and verify the team export gate."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from emergency_response.models import Shift
from emergency_response.outputs import make_plan, write_outputs
from emergency_response.plan_validation import load_plan, validate_plan
from emergency_response.simulation import simulate_teams
from emergency_response.statistics import summarize
from fixtures import entry, fixture, incident, responder
from test_team_execution import specialists, team_call, team_fixture


def original_team_plan():
    return [entry("aid", "team", ["A", "C"]), entry("rescue", "team", ["B", "C"])]


class TeamReplayTests(unittest.TestCase):
    def test_reconstructs_full_skill_coverage_independently_of_simulation(self):
        # Two separate source roads give arrivals at 2 and 7. Both responders
        # remain occupied until treatment ends at 10, and the incident counts once.
        """The validator reconstructs when the full team covers every required skill using only the exported plan and scenario."""
        scenario, _ = team_fixture([team_call(deadline=7, treatment=3)])
        with (
            patch("emergency_response.simulation._Simulator._member_arrived",
                  side_effect=AssertionError("must not execute the simulator")),
            patch("emergency_response.simulation.ucs", side_effect=AssertionError("must not search")),
            patch("emergency_response.team_generation.minimal_teams",
                  side_effect=AssertionError("must not generate teams")),
        ):
            report = validate_plan(scenario, original_team_plan(), team_plan=True)
        self.assertTrue(report.valid)
        self.assertEqual([(a.travel_seconds, a.arrival_time, a.completion_time)
                          for a in report.assignments], [(2, 2, 10), (7, 7, 10)])
        team, = report.teams
        self.assertEqual((team.responder_ids, team.arrival_time, team.completion_time, team.on_time),
                         (("aid", "rescue"), 7, 10, True))
        self.assertEqual((report.statistics.handled, report.statistics.completed_on_time,
                          report.statistics.responders_used, report.statistics.average_response_seconds),
                         (1, 1, 2, 7))

    def test_tied_member_arrivals_are_grouped_before_covering_skills(self):
        # The members' input order cannot change coverage when they arrive together.
        """Check that tied member arrivals are grouped before covering skills."""
        scenario, _ = fixture([team_call(deadline=2, treatment=0)], responders=specialists(),
                              edges=(("A", "C", 2), ("B", "C", 2)))
        report = validate_plan(scenario, list(reversed(original_team_plan())), team_plan=True)
        self.assertTrue(report.valid)
        self.assertEqual((report.teams[0].arrival_time, report.teams[0].completion_time), (2, 2))

    def test_roster_checked_at_departure_and_shared_completion_controls_reuse(self):
        # Aid's first shift ends while waiting. The next assignment must wait
        # for shared completion and the next shift, and must depart from C.
        """Check that shift roster checked at departure and shared completion controls reuse."""
        shifts = (Shift("aid", 0, 3), Shift("aid", 11, 20), Shift("rescue", 0, 5))
        calls = [team_call(treatment=3), incident("next", "C", treatment=0)]
        scenario, _ = team_fixture(calls, shifts=shifts)
        early = original_team_plan() + [entry("aid", "next", ["C"], time=8)]
        errors = validate_plan(scenario, early, team_plan=True).errors
        self.assertIn("availability", {error.code for error in errors})
        self.assertIn("off_duty", {error.code for error in errors})
        plan = original_team_plan() + [entry("aid", "next", ["C"], time=11)]
        report = validate_plan(scenario, plan, team_plan=True)
        self.assertTrue(report.valid)
        self.assertEqual([team.completion_time for team in report.teams], [10, 11])

    def test_deadline_is_measured_for_full_coverage_in_both_modes(self):
        # Aid reaches before the deadline but Rescue does not. Strict replay
        # rejects the team, while allow-late replay records one late incident.
        """Check that deadline is measured for full coverage in both modes."""
        scenario, _ = team_fixture([team_call(deadline=5, treatment=3)])
        strict = validate_plan(scenario, original_team_plan(), team_plan=True)
        self.assertEqual([error.code for error in strict.errors], ["deadline"])
        self.assertIsNone(strict.statistics)
        late = validate_plan(scenario, original_team_plan(), strict_deadlines=False, team_plan=True)
        self.assertTrue(late.valid)
        self.assertFalse(late.deadline_compliant)
        self.assertEqual([warning.code for warning in late.warnings], ["deadline"])
        self.assertTrue(all(not row.on_time for row in late.assignments))
        self.assertEqual(late.statistics.completed_late, 1)

    def test_invalid_group_members_departures_and_partial_coverage(self):
        # Team rows are one synchronized commitment rather than separate jobs.
        """Reject group members departures and partial coverage."""
        scenario, _ = team_fixture([team_call()])
        first, second = original_team_plan()
        for rows, code in (([first], "capability"), ([first, first], "duplicate_member"),
                           ([first, {**second, "time": 1}], "team_departure")):
            with self.subTest(code=code):
                report = validate_plan(scenario, rows, team_plan=True)
                self.assertEqual([error.code for error in report.errors], [code])
                self.assertEqual(report.teams, ())

    def test_redundant_member_is_rejected_even_when_arriving_before_treatment_ends(self):
        # A solo responder already has full skill coverage at t=2. A redundant
        # specialist must be rejected both before and after the hypothetical t=5 finish.
        """Check that redundant member is rejected even when arriving before treatment ends."""
        solo = replace(responder("solo", "A"), capabilities=frozenset({"First aid", "Rescue"}))
        _, rescue = specialists()
        for travel in (3, 10):
            with self.subTest(travel=travel):
                scenario, _ = fixture([team_call(treatment=3)], responders=(solo, rescue),
                                      edges=(("A", "C", 2), ("B", "C", travel)))
                rows = [entry("solo", "team", ["A", "C"]), entry("rescue", "team", ["B", "C"])]
                report = validate_plan(scenario, rows, team_plan=True)
                self.assertEqual([error.code for error in report.errors], ["non_minimal_team"])
                self.assertEqual(report.errors[0].row, 1)
                self.assertEqual(report.assignments, ())

    def test_invalid_route_in_one_member_does_not_reserve_another_member(self):
        # The bad route invalidates the whole team. Aid is still available at A
        # for the next incident rather than moved or occupied by a partial replay.
        """Reject route in one member does not reserve another member."""
        scenario, _ = team_fixture([team_call(), incident("retry", "A", timestamp=1)])
        first, second = original_team_plan()
        plan = [first, {**second, "path": ["B", "A", "C"]}, entry("aid", "retry", ["A"], time=1)]
        report = validate_plan(scenario, plan, team_plan=True)
        self.assertEqual([error.code for error in report.errors], ["directed_road"])
        self.assertEqual([team.incident_id for team in report.teams], ["retry"])
        self.assertEqual([row.row for row in report.assignments], [2])

    def test_constituent_paths_use_original_bayesian_costs_and_threshold(self):
        # Both routes use the independent posterior formula. An excluded edge
        # on just one member's route invalidates the entire team.
        """Check that constituent paths use original bayesian costs and threshold."""
        scenario, _ = team_fixture([team_call(deadline=10, treatment=1)])
        beliefs = {("A", "C"): {"Open": .5, "Congested": .5, "Blocked": 0.},
                   ("B", "C"): {"Open": .4, "Congested": .4, "Blocked": .2}}
        with patch("emergency_response.plan_validation.infer_scenario", return_value=beliefs):
            report = validate_plan(scenario, original_team_plan(), team_plan=True,
                                   routing_policy="bayesian", blocked_threshold=.3)
            self.assertTrue(report.valid)
            self.assertEqual([a.travel_seconds for a in report.assignments], [2.5, 8.75])
            self.assertEqual(report.teams[0].completion_time, 9.75)
            blocked = validate_plan(scenario, original_team_plan(), team_plan=True,
                                    routing_policy="bayesian", blocked_threshold=.2)
        self.assertEqual([error.code for error in blocked.errors], ["blocked_road"])
        self.assertEqual(blocked.teams, ())


class TeamExportTests(unittest.TestCase):
    def test_zero_duration_commit_order_is_preserved_in_export_and_replay(self):
        # The zero-time team moves Aid to C before another departure at time 0.
        # Sorting by incident ID would reverse that causal order and break replay.
        """Keep the original order of zero-duration assignments so independent replay can reuse responders correctly."""
        first = replace(team_call("z_first", deadline=0, treatment=0), priority="Critical")
        second = incident("a_second", "B", deadline=1)
        scenario, graph = fixture([first, second], responders=specialists(),
                                  edges=(("A", "C", 0), ("B", "C", 0), ("C", "B", 1)))
        result = simulate_teams(scenario, graph)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            files = write_outputs(scenario, result, directory, team_plan=True)
            rows = load_plan(files["plan"])
        self.assertEqual(rows, make_plan(result))
        self.assertEqual([(row["incident_id"], row["time"]) for row in rows],
                         [("z_first", 0), ("z_first", 0), ("a_second", 0)])
        self.assertEqual([t["incident_id"] for t in files["validation"]["teams"]],
                         ["z_first", "a_second"])
        reversed_groups = rows[2:] + rows[:2]
        self.assertIn("endpoint", {error.code for error in
                                   validate_plan(scenario, reversed_groups, team_plan=True).errors})

    def test_late_team_export_statistics_match_independent_replay(self):
        # The on-time first member cannot turn the late incident into an on-time
        # completion, and the two member rows must not count as two incidents.
        """Check that late team export statistics match independent replay."""
        scenario, graph = team_fixture([team_call(deadline=5)])
        result = simulate_teams(scenario, graph, strict_deadlines=False)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            files = write_outputs(scenario, result, directory, team_plan=True)
            replay = validate_plan(scenario, load_plan(files["plan"]),
                                   strict_deadlines=False, team_plan=True)
        self.assertTrue(replay.valid)
        self.assertEqual(replay.statistics, summarize(result))
        self.assertEqual((replay.statistics.completed_late, replay.statistics.responders_used), (1, 2))

    def test_export_rejects_tampered_member_and_team_times_before_writing(self):
        # A member timestamp, shared completion, or team membership can be
        # corrupted in memory even though the path-only JSON looks valid.
        """Check that export rejects tampered member and team times before writing."""
        scenario, graph = team_fixture([team_call()])
        result = simulate_teams(scenario, graph)
        first, second = result.assignments
        view, = result.incidents
        cases = (
            replace(result, assignments=(replace(first, arrival_time=first.arrival_time + 1), second)),
            replace(result, incidents=(replace(view, completion_time=view.completion_time + 1),)),
            replace(result, incidents=(replace(view, responder_ids=("aid",)),)),
            replace(result, incidents=(replace(view, arrival_time=view.arrival_time - 1),)),
        )
        for bad in cases:
            with self.subTest(result=bad), TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
                with self.assertRaisesRegex(ValueError, "disagrees with independent"):
                    write_outputs(scenario, bad, directory, team_plan=True)
                self.assertFalse((Path(directory) / "plan.json").exists())
                self.assertFalse((Path(directory) / "statistics.txt").exists())
