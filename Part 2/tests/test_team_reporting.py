"""Verify replayable workload metrics and observation-only team reports."""

from dataclasses import replace
from math import inf, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from emergency_response.allocation import CspTeamAllocator
from emergency_response.models import Shift
from emergency_response.outputs import make_plan, write_outputs
from emergency_response.plan_validation import validate_plan
from emergency_response.simulation import simulate_teams
from emergency_response.statistics import summarize
from fixtures import entry, fixture, incident, responder
from test_team_execution import specialists, team_call


def reporting_day():
    extra = replace(responder("extra", "A", busy=True, ready=6),
                    capabilities=frozenset({"Security"}))
    calls = [
        replace(team_call("late-team", deadline=5, treatment=3), priority="Critical"),
        incident("on-time", "C", timestamp=8, deadline=11, treatment=2),
        incident("overdue", "C", timestamp=9, deadline=9.5, treatment=2, capability="Rescue"),
        replace(incident("missing", "C", deadline=20, capability="CPR"), priority="Low"),
    ]
    scenario, graph = fixture(calls, responders=(*specialists(), extra),
                              edges=(("A", "C", 2), ("B", "C", 7)))
    shifts = (Shift("aid", 0, 5), Shift("aid", 8, 20), Shift("rescue", 0, 20), Shift("extra", 2, 10))
    return replace(scenario, shifts=shifts), graph


class ReplayableReportingTests(unittest.TestCase):
    def test_priority_times_occupation_utilization_and_overdue_subset(self):
        # Hand calculation: two members occupy 20 seconds on the late team,
        # then two singleton jobs take 2 each. Only one singleton departs overdue.
        # Aid incurs 3 off-duty seconds. Extra contributes 4 initially busy
        # on-duty seconds to utilization only, giving (21 + 4) / 45.
        """Check the denominators for each priority, the busy and scheduled time totals, and the overdue subset."""
        scenario, graph = reporting_day()
        result = simulate_teams(scenario, graph, strict_deadlines=False)
        replay = validate_plan(scenario, make_plan(result), strict_deadlines=False, team_plan=True)
        stats = summarize(result)
        self.assertTrue(replay.valid)
        self.assertEqual(stats, replay.statistics)
        self.assertEqual((stats.completed_on_time, stats.completed_late, stats.unhandled), (1, 2, 1))
        self.assertEqual(stats.average_response_seconds, 10 / 3)
        self.assertEqual(stats.on_time_average_response_seconds, 2)
        self.assertEqual(stats.p90_response_seconds, 7)
        self.assertEqual(stats.mean_lateness_seconds, 1.25)
        self.assertEqual(replay.unhandled_incident_ids, ("missing",))
        high, low = (stats.priority_outcomes[p] for p in ("High", "Low"))
        self.assertEqual((high.released, high.on_time, high.late, high.unhandled,
                          high.mean_response_seconds), (2, 1, 1, 0, 1.5))
        self.assertEqual((low.released, low.unhandled, low.mean_response_seconds), (1, 1, None))
        self.assertEqual(high.on_time_percent, 50)
        self.assertIsNone(stats.priority_outcomes["Medium"].on_time_percent)
        work = stats.workload
        self.assertEqual((work.occupied_seconds, work.late_incident_seconds,
                          work.overdue_departure_seconds, work.overtime_seconds), (24, 22, 2, 3))
        self.assertEqual((work.scheduled_seconds, work.initial_busy_on_duty_seconds,
                          work.occupied_on_duty_seconds, work.utilization_percent), (45, 4, 25, 2500 / 45))

    def test_no_roster_and_empty_roster_have_distinct_workload_statistics(self):
        # Legacy work still contributes occupation. A supplied empty roster
        # schedules zero seconds; neither case has a defined utilization rate.
        """An absent shift roster and a roster with nobody on duty produce different workload statistics."""
        scenario, graph = fixture([incident(location="A")])
        legacy = summarize(simulate_teams(scenario, graph))
        empty_scenario = replace(scenario, shifts=())
        empty = summarize(simulate_teams(empty_scenario, graph))
        self.assertEqual((legacy.workload.overtime_seconds, legacy.workload.utilization_percent),
                         (None, None))
        self.assertEqual((empty.workload.scheduled_seconds, empty.workload.overtime_seconds,
                          empty.workload.utilization_percent, empty.unhandled), (0, 0, None, 1))
        self.assertEqual(validate_plan(empty_scenario, [], team_plan=True).statistics, empty)

    def test_execution_and_replay_use_the_same_exact_float_boundary(self):
        # The reconstructed 0.1 + 0.2 is one ULP above 0.3. Both paths reject
        # the late arrival under the tighter deadline and accept exact equality.
        """Check that execution and replay use the same exact float boundary."""
        departure = 0.1
        for deadline, accepted in ((0.3, False), (nextafter(0.3, inf), True)):
            with self.subTest(deadline=deadline):
                scenario, graph = fixture([incident("I", "B", timestamp=departure, deadline=deadline,
                                                     treatment=0)], edges=(("A", "B", 0.2),))
                result = simulate_teams(scenario, graph)
                plan = [entry("R", "I", ["A", "B"], time=departure)]
                replay = validate_plan(scenario, plan, team_plan=True)
                self.assertEqual(bool(result.assignments), accepted)
                self.assertEqual(replay.valid, accepted)
                self.assertEqual(validate_plan(scenario, make_plan(result), team_plan=True).statistics,
                                 summarize(result))

    def test_written_report_labels_replayable_and_decision_metrics(self):
        # Export still cross-checks the core statistics. The text gives the
        # deadline and workload metrics their units and labels barriers as observations.
        """Distinguish report metrics the validator can replay from metrics recorded during dispatch."""
        scenario, graph = reporting_day()
        result = simulate_teams(scenario, graph, strict_deadlines=False)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            written = write_outputs(scenario, result, directory, team_plan=True)
            text = Path(written["statistics"]).read_text(encoding="utf-8")
        for label in ("Mean lateness (late completed): 1.25 s", "Assigned overtime: 3.00",
                      "Occupation on assignments dispatched after the deadline: 2.00",
                      "Multi-member, no feasible solo candidate: 1", "do not prove a unique cause"):
            self.assertIn(label, text)


class DecisionReportingTests(unittest.TestCase):
    def test_feasible_solo_can_be_selected_for_another_call(self):
        # A specialist team covers the Critical call, leaving the feasible
        # solo responder available for the distinct Security call.
        """Check that feasible solo can be selected for another call."""
        solo = replace(responder("solo", "C"), capabilities=frozenset({"First aid", "Rescue", "Security"}))
        calls = [replace(team_call("critical"), priority="Critical"),
                 incident("security", "B", capability="Security")]
        scenario, graph = fixture(calls, responders=(*specialists(), solo),
                                  edges=(("A", "C", 2), ("B", "C", 3), ("C", "B", 1)))
        report = simulate_teams(scenario, graph).team_report
        counts = report.selections
        self.assertEqual((counts.singleton, counts.multi_without_solo, counts.multi_with_solo,
                          counts.multi_with_on_time_solo, counts.multi_with_solo_used_elsewhere),
                         (1, 0, 1, 1, 1))
        selected, = report.selection_evidence
        self.assertEqual((selected.member_ids, selected.solo_ids_used_elsewhere),
                         (("aid", "rescue"), ("solo",)))

    def test_only_late_solo_does_not_count_as_on_time_alternative(self):
        # The allow-late policy sees the slow solo, while still choosing the
        # on-time team. The solo counter and on-time solo counter must differ.
        """A one-person option that arrives late cannot replace a timely team in the on-time diagnostics."""
        aid, rescue = specialists()
        solo = replace(responder("solo", "A"), capabilities=frozenset({"First aid", "Rescue"}))
        scenario, graph = fixture([team_call(deadline=5)],
                                  responders=(replace(aid, start_location="C"), rescue, solo),
                                  edges=(("A", "C", 10), ("B", "C", 2)))
        report = simulate_teams(scenario, graph, strict_deadlines=False).team_report
        self.assertEqual((report.selections.multi_with_solo, report.selections.multi_with_on_time_solo,
                          report.selections.multi_with_solo_used_elsewhere), (1, 0, 0))
        self.assertEqual(report.selection_evidence[0].solo_ids, ("solo",))

    def test_skipped_batches_record_busy_and_off_duty_without_routing(self):
        # The only responder is busy before shift end and off duty afterward.
        # Observing either skipped state must not invoke generation at all.
        """Check that skipped batches record busy and off duty without routing."""
        scenario, graph = fixture([incident(location="A", deadline=3)],
                                  responders=[responder(busy=True, ready=5)])
        scenario = replace(scenario, shifts=(Shift("R", 0, 2),))
        with patch("emergency_response.simulation.build_team_candidates") as build:
            result = simulate_teams(scenario, graph)
        build.assert_not_called()
        evidence, = result.team_report.unhandled
        self.assertEqual(evidence.closure_reason, "strict_deadline_unassigned")
        self.assertEqual(evidence.barriers, ("busy", "off_duty"))
        self.assertFalse(evidence.feasible_team_seen)
        self.assertGreater(result.team_report.runtime.skipped_no_dispatchable, 0)

    def test_observed_roster_route_and_deadline_barriers_stay_distinct(self):
        # All four calls expire, but each had a different barrier during checks.
        """Check that observed shift roster route and deadline barriers stay distinct."""
        unscheduled = replace(responder("unscheduled", "C"), capabilities=frozenset({"Security"}))
        calls = [incident("absent", "A", deadline=1, capability="CPR"),
                 incident("unscheduled", "C", deadline=1, capability="Security"),
                 incident("no_route", "C", deadline=1),
                 incident("too_late", "B", deadline=1)]
        scenario, graph = fixture(calls, responders=[responder(), unscheduled], edges=(("A", "B", 2),))
        report = simulate_teams(replace(scenario, shifts=(Shift("R", 0, 10),)), graph).team_report
        self.assertEqual({row.incident_id: row.barriers for row in report.unhandled},
                         {"absent": ("skills_absent",), "unscheduled": ("skills_without_shifts",),
                          "no_route": ("no_route",), "too_late": ("no_on_time_team",)})

    def test_feasible_conflict_and_unproven_solver_are_separate_evidence(self):
        # A proven Critical dispatch uses the only resource. With a zero budget,
        # the same eligible options exist but the solver selects nobody.
        """Distinguish a known feasible competing team from a decision whose solver stopped without proof."""
        critical = replace(incident("critical", "A", treatment=5), priority="Critical")
        competing = incident("competing", "A", deadline=0)
        scenario, graph = fixture([critical, competing])
        proven = simulate_teams(scenario, graph).team_report
        missed, = proven.unhandled
        self.assertTrue(missed.feasible_team_seen)
        self.assertTrue(missed.all_options_conflicted_at_a_decision)
        self.assertFalse(missed.unproven_solve_with_options)
        zero = simulate_teams(scenario, graph, CspTeamAllocator(deterministic_work_limit=0)).team_report
        missed = next(row for row in zero.unhandled if row.incident_id == "competing")
        self.assertTrue(missed.feasible_team_seen)
        self.assertFalse(missed.all_options_conflicted_at_a_decision)
        self.assertTrue(missed.unproven_solve_with_options)
        self.assertGreater(zero.runtime.interrupted_without_incumbent, 0)

    def test_summary_suppresses_history_without_changing_decisions_or_metrics(self):
        # Retention affects only reporting. Compare full commitments, operational
        # events and metrics from independently reset engines with the same budget.
        """Check that summary suppresses history without changing decisions or metrics."""
        scenario, graph = reporting_day()
        light = CspTeamAllocator(deterministic_work_limit=1)
        full = CspTeamAllocator(deterministic_work_limit=1)
        summary = simulate_teams(scenario, graph, light, strict_deadlines=False, reporting="summary")
        report = simulate_teams(scenario, graph, full, strict_deadlines=False, reporting="report")
        self.assertEqual((summary.assignments, summary.events, summary.incidents, summary.responders),
                         (report.assignments, report.events, report.incidents, report.responders))
        self.assertEqual(summarize(summary), summarize(report))
        self.assertEqual(summary.team_report.selections, report.team_report.selections)
        self.assertEqual(summary.team_report.runtime.allocation_calls, len(full.diagnostics))
        self.assertEqual(light.diagnostics, [])
        self.assertEqual((summary.team_report.unhandled, summary.team_report.selection_evidence), ((), ()))
        self.assertTrue(report.team_report.unhandled)
        self.assertTrue(report.team_report.selection_evidence)
