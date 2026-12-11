"""Test live shift eligibility and event ordering."""

from dataclasses import replace
import unittest
from unittest.mock import patch

from emergency_response.allocation import CspDispatcher, validate_snapshot
from emergency_response.diagnostics import render_explanations
from emergency_response.models import Shift
from emergency_response.search import ucs
from emergency_response.simulation import simulate
from emergency_response.simulation_models import AssignmentRequest
from fixtures import fixture, incident, responder, scripted


class ShiftSimulationTests(unittest.TestCase):
    def run_with_shifts(self, incidents, shifts, *, responders=None, **options):
        # Capture the state visible to a policy and use the first eligible pair.
        scenario, graph = fixture(incidents, responders=responders)
        views = []

        def dispatch(snapshot):
            views.append(snapshot)
            if snapshot.candidates:
                candidate = snapshot.candidates[0]
                return (AssignmentRequest(candidate.responder_id, candidate.incident_id),)
            return ()

        result = simulate(replace(scenario, shifts=shifts), graph, dispatch, **options)
        return result, views

    def test_first_shift_start_revisits_pending_incident(self):
        # A free responder starts off duty. The shift event alone wakes dispatch
        # and the five-second journey arrives at the exact deadline.
        """The start of the first shift triggers reconsideration of a pending incident."""
        result, views = self.run_with_shifts([incident(deadline=9)], (Shift("R", 4, 20),))
        self.assertEqual((views[0].time, views[0].responders[0].status), (0, "available"))
        self.assertFalse(views[0].responders[0].on_duty)
        self.assertFalse(views[0].candidates)
        self.assertEqual([(a.departure_time, a.arrival_time) for a in result.assignments], [(4, 9)])

    def test_early_deadline_expires_before_first_shift(self):
        # The call expires before duty begins. Diagnostics should show off duty,
        # with no route calculated and no allocation callback at the idle boundary.
        """A call that expires before anyone starts work cannot be dispatched on time."""
        result, views = self.run_with_shifts(
            [incident(location="A", deadline=3)], (Shift("R", 4, 20),))
        self.assertEqual([view.time for view in views], [0, 3])
        self.assertEqual(result.assignments, ())
        self.assertEqual(result.incidents[0].deadline_result, "missed")
        explanation = result.unhandled_explanations[0]
        checks = [check for decision in explanation.decisions for check in decision.checks]
        self.assertTrue(checks)
        self.assertTrue(all(c.reason == "off_duty" and c.available and not c.on_duty
                            and c.arrival_time is None for c in checks))
        self.assertIn("off duty at every check", "\n".join(render_explanations((explanation,))))

    def test_arrival_and_completion_remain_off_duty_and_preserve_location(self):
        # The shift ends during travel. Both arrival and completion preserve the
        # off-duty flag. The next shift starts at the last incident location.
        """Check that arrival and completion remain off duty and preserve location."""
        jobs = [incident("first"), incident("second", "A", timestamp=7)]
        result, views = self.run_with_shifts(jobs, (Shift("R", 0, 3), Shift("R", 10, 20)))
        by_time = {view.time: view for view in views}
        self.assertEqual(by_time[5].responders[0].status, "treating")
        self.assertFalse(by_time[5].responders[0].on_duty)
        ready = by_time[7].responders[0]
        self.assertEqual((ready.status, ready.location, ready.on_duty, ready.can_dispatch),
                         ("available", "B", False, False))
        self.assertFalse(by_time[7].candidates)
        self.assertEqual([(a.departure_time, a.route.nodes) for a in result.assignments],
                         [(0, ("A", "B")), (10, ("B", "A"))])

    def test_commitment_survives_multiple_shift_changes_and_skips_empty_work(self):
        # A second incident stays pending while one job spans several shifts.
        # Even with pending work, pure boundaries cannot route or call CP-SAT
        # while the only responder is busy.
        """Check that commitment survives multiple shift changes and skips empty work."""
        scenario, graph = fixture([incident("first", treatment=6),
                                   incident("second", "A", timestamp=1)])
        shifts = tuple(Shift("R", start, end) for start, end in ((0, 2), (3, 4), (6, 8), (12, 20)))
        dispatcher = CspDispatcher()
        with patch("emergency_response.simulation.ucs", wraps=ucs) as search:
            result = simulate(replace(scenario, shifts=shifts), graph, dispatcher)
        self.assertEqual(search.call_count, 2)
        self.assertEqual([d.time for d in dispatcher.diagnostics if d.time in {2, 3, 4, 6, 8, 20}], [])
        self.assertEqual([(a.departure_time, a.completion_time) for a in result.assignments],
                         [(0, 11), (12, 17)])
        self.assertEqual([e.time for e in result.events if e.kind in {"shift_start", "shift_end"}],
                         [0, 2, 3, 4, 6, 8, 12, 20])

    def test_shift_boundaries_without_pending_work_never_route_or_call_dispatcher(self):
        # Shift events still update the final view when there were no incidents.
        """Check that shift boundaries without pending work never route or call dispatcher."""
        scenario, graph = fixture([])
        dispatcher = CspDispatcher()
        with patch("emergency_response.simulation.ucs") as search:
            result = simulate(replace(scenario, shifts=(Shift("R", 5, 10),)), graph, dispatcher)
        search.assert_not_called()
        self.assertEqual([d.time for d in dispatcher.diagnostics], [0])
        self.assertFalse(result.responders[0].on_duty)

    def test_initial_readiness_and_shift_start_are_independent(self):
        # Readiness during the shift and readiness before the shift both need
        # the later of the two conditions before dispatch is legal.
        """Being free and being on duty are separate conditions for dispatch."""
        for ready, start, dispatch in ((2, 5, 5), (5, 2, 5), (5, 5, 5)):
            with self.subTest(ready=ready, start=start):
                result, _ = self.run_with_shifts(
                    [incident(location="A")], (Shift("R", start, 20),),
                    responders=[responder(ready=ready, busy=True)])
                self.assertEqual([a.departure_time for a in result.assignments], [dispatch])

    def test_completion_and_release_at_shift_boundary_are_batched(self):
        # The first job finishes at 7. A second call at 7 is eligible only if
        # duty is active then, including when a new shift starts at that instant.
        """Check that completion and release at shift boundary are batched."""
        jobs = [incident("first"), incident("second", "B", timestamp=7, deadline=7, treatment=0)]
        for roster, expected in ((((0, 2), (7, 9)), ["first", "second"]),
                                 (((0, 7),), ["first"]),
                                 (((0, 7), (7, 9)), ["first", "second"])):
            with self.subTest(roster=roster):
                result, _ = self.run_with_shifts(jobs, tuple(Shift("R", *interval) for interval in roster))
                self.assertEqual([a.incident_id for a in result.assignments], expected)
                if roster == ((0, 7), (7, 9)):
                    self.assertFalse(any(e.time == 7 and e.kind.startswith("shift_") for e in result.events))

    def test_off_duty_requests_and_forged_candidates_are_rejected(self):
        # A scripted request cannot bypass simulator eligibility, and the CSP
        # validator also rejects a candidate with a tampered duty flag.
        """Check that off duty requests and forged candidates are rejected."""
        scenario, graph = fixture([incident()])
        with self.assertRaisesRegex(ValueError, "Ineligible dispatch"):
            scripted(replace(scenario, shifts=()), graph, {0: [("R", "I")]})
        _, views = self.run_with_shifts([incident()], (Shift("R", 0, 20),))
        snapshot = views[0]
        forged = replace(snapshot, responders=(replace(snapshot.responders[0], on_duty=False),))
        with self.assertRaisesRegex(ValueError, "duty"):
            validate_snapshot(forged)

    def test_generated_day_horizon_does_not_limit_rostered_dispatch(self):
        # The incident is known before 43,200, but an on-duty responder can
        # still reach it after that time while its deadline remains open.
        """A responder may dispatch beyond the generator's release horizon if their shift permits it."""
        result, _ = self.run_with_shifts(
            [incident(location="A", timestamp=43199, deadline=43210)], (Shift("R", 43201, 43220),))
        self.assertEqual([a.departure_time for a in result.assignments], [43201])

    def test_shift_state_resets_between_simulation_runs(self):
        # Running a day with no roster intervals in between two identical
        # rostered days must not affect the later starting state or decisions.
        """Check that shift state resets between simulation runs."""
        jobs = [incident()]
        shifts = (Shift("R", 2, 20),)
        first, _ = self.run_with_shifts(jobs, shifts)
        middle, _ = self.run_with_shifts(jobs, ())
        last, _ = self.run_with_shifts(jobs, shifts)
        self.assertEqual(middle.assignments, ())
        self.assertEqual(first, last)

    def test_multiskill_inputs_wait_for_team_dispatch(self):
        # Reject the unfinished combination explicitly rather than quietly
        # producing a plan that omits all multi-skill incidents.
        """Check that multi-skill inputs wait for team dispatch."""
        scenario, graph = fixture([incident(capability="First aid;Rescue")])
        with self.assertRaisesRegex(ValueError, "single-skill"):
            simulate(replace(scenario, shifts=(Shift("R", 0, 20),)), graph, lambda _: ())
