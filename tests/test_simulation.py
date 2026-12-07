"""Event timing, information boundary and deadline-policy contract tests.

unittest supplies self to each test. Valid supplied Scenario1 is used as a base
for small isolated fixtures; source files are never changed. On success each test
returns None with its stated assertions satisfied; failures propagate to unittest.
"""
import copy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import unittest
from unittest.mock import patch

from emergency_response.allocation import CspDispatcher, validate_snapshot
from emergency_response.diagnostics import render_explanations
from emergency_response.loaders import load_scenario
from emergency_response.models import Incident, Node, Responder, Road, Shift
from emergency_response.routing import build_graph
from emergency_response.bayesian import infer_scenario
from emergency_response.risk_routing import build_bayesian_graph
from emergency_response.search import ucs
from emergency_response.scripted import ScriptedDispatcher, load_script
from emergency_response.simulation import simulate, _Simulator
from emergency_response.simulation_models import AssignmentRequest

ROOT = Path(__file__).resolve().parents[1]


def incident(id="I", location="B", timestamp=0, deadline=100, treatment=2,
             capability="First aid"):
    """Build a small incident fixture.

    Parameters: id is unique string; location is destination; timestamp/deadline
        are absolute seconds; treatment is duration; capability is required skill.
    Preconditions: caller supplies nonnegative finite times and known labels/nodes.
    Postconditions: returns a frozen input record without modifying source data.
    """
    return Incident(id, location, "High", deadline, capability, timestamp, treatment)


def responder(id="R", location="A", ready=0, busy=False):
    """Build an ambulance fixture.

    Parameters: id/location identify responder/node; ready is initial remaining
        seconds; busy selects Busy versus Available input state.
    Preconditions: time nonnegative; Available implies zero (unless testing errors).
    Postconditions: returns frozen responder with First aid capability only.
    """
    return Responder(id, "Ambulance", location, frozenset({"First aid"}),
                     "Busy" if busy else "Available", ready)


def fixture(incidents, responders=None, edges=(("A", "B", 5), ("B", "A", 3))):
    """Build a three-node scenario/normal-cost graph for controlled mechanics.

    Parameters: incidents/responders are input record iterables; responders None
        creates one free ambulance; edges are source/target/travel-second triples.
    Preconditions: IDs/nodes/capabilities/times are appropriate for each test.
    Postconditions: returns (scenario, graph); replaces evidence with empty inputs
        rather than retaining unrelated Scenario1 references. No files are changed.
    """
    base = load_scenario(ROOT / "Part 1/Scenarios/Scenario1")
    s = replace(base,
        nodes=tuple(Node(n, n, 0, 0, "normal") for n in ("A", "B", "C")),
        roads=tuple(Road(a, b, seconds, 1, "main") for a, b, seconds in edges),
        responders=tuple(responders if responders is not None else [responder()]),
        incidents=tuple(incidents), road_reports=(), traffic_history={}, warnings=())
    return s, build_graph(s)


def scripted(s, graph, schedule, **options):
    """Execute one fresh scripted test run.

    Parameters: s/graph are fixture inputs; schedule maps times to (responder,incident)
        pairs; options are simulate keyword arguments such as strict_deadlines.
    Preconditions: script eligibility is checked by the simulator at dispatch.
    Postconditions: returns result or propagates invalid-dispatch errors; no CSP.
    """
    dispatcher = ScriptedDispatcher({time: tuple(AssignmentRequest(*pair) for pair in batch)
                                     for time, batch in schedule.items()})
    return simulate(s, graph, dispatcher, decision_times=dispatcher.decision_times, **options)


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
        result, views = self.run_with_shifts([incident(deadline=9)], (Shift("R", 4, 20),))
        self.assertEqual((views[0].time, views[0].responders[0].status), (0, "available"))
        self.assertFalse(views[0].responders[0].on_duty)
        self.assertFalse(views[0].candidates)
        self.assertEqual([(a.departure_time, a.arrival_time) for a in result.assignments], [(4, 9)])

    def test_early_deadline_expires_before_first_shift(self):
        # The call expires before duty begins. Diagnostics should show off duty,
        # with no route calculated and no allocation callback at the idle boundary.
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
        for ready, start, dispatch in ((2, 5, 5), (5, 2, 5), (5, 5, 5)):
            with self.subTest(ready=ready, start=start):
                result, _ = self.run_with_shifts(
                    [incident(location="A")], (Shift("R", start, 20),),
                    responders=[responder(ready=ready, busy=True)])
                self.assertEqual([a.departure_time for a in result.assignments], [dispatch])

    def test_completion_and_release_at_shift_boundary_are_batched(self):
        # The first job finishes at 7. A second call at 7 is eligible only if
        # duty is active then, including when a new shift starts at that instant.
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
        result, _ = self.run_with_shifts(
            [incident(location="A", timestamp=43199, deadline=43210)], (Shift("R", 43201, 43220),))
        self.assertEqual([a.departure_time for a in result.assignments], [43201])

    def test_shift_state_resets_between_simulation_runs(self):
        # Running a day with no roster intervals in between two identical
        # rostered days must not affect the later starting state or decisions.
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
        scenario, graph = fixture([incident(capability="First aid;Rescue")])
        with self.assertRaisesRegex(ValueError, "single-skill"):
            simulate(replace(scenario, shifts=(Shift("R", 0, 20),)), graph, lambda _: ())


class SimulationTests(unittest.TestCase):
    """Verify physical/logical event invariants without optimizing allocation."""

    def test_travel_then_treatment_and_position(self):
        """Travel ends at 5, treatment at 7; availability includes both intervals."""
        s, g = fixture([incident()])
        seen = []
        script = ScriptedDispatcher({0: [AssignmentRequest("R", "I")]})
        def dispatch(view):
            seen.append(view)
            return script(view)
        result = simulate(s, g, dispatch)
        self.assertEqual(result.time, 7)  # Obsolete deadline 100 must not extend horizon.
        self.assertEqual((result.incidents[0].arrival_time, result.incidents[0].completion_time), (5, 7))
        self.assertEqual((result.incidents[0].status, result.incidents[0].deadline_result), ("completed", "met"))
        self.assertEqual((result.responders[0].status, result.responders[0].location), ("available", "B"))
        during = next(v for v in seen if v.time == 5)
        self.assertEqual((during.responders[0].status, during.responders[0].location), ("treating", "B"))
        self.assertEqual(during.candidates, ())

    def test_future_incidents_are_absent_and_views_are_frozen(self):
        """No snapshot/candidate reveals input before release; snapshots cannot mutate state."""
        s, g = fixture([incident("I1", timestamp=5, treatment=0),
                        incident("I2", timestamp=10, treatment=0)])
        seen = []
        def dispatch(view):
            seen.append(view)
            self.assertFalse(hasattr(view, "scenario"))
            self.assertFalse(hasattr(view, "queue"))
            ids = {v.incident.id for v in view.incidents}
            self.assertTrue(all(v.incident.timestamp <= view.time for v in view.incidents))
            self.assertTrue(all(c.incident_id in ids for c in view.candidates))
            with self.assertRaises(FrozenInstanceError):
                view.time = 999
            with self.assertRaises(FrozenInstanceError):
                view.responders[0].status = "available"
            return [AssignmentRequest(c.responder_id, c.incident_id) for c in view.candidates[:1]]
        result = simulate(s, g, dispatch)
        self.assertEqual(seen[0].incidents, ())
        self.assertTrue(all(v.incident.id != "I2" for snap in seen if snap.time < 10 for v in snap.incidents))
        self.assertEqual(len(result.assignments), 2)

    def test_simultaneous_releases_are_batched_regardless_of_input_order(self):
        """At time 5 both incidents are visible to the first dispatch call."""
        s, g = fixture([incident("I2", timestamp=5), incident("I1", timestamp=5)],
                        [responder("R1"), responder("R2")])
        seen = []
        script = ScriptedDispatcher({5: [AssignmentRequest("R1", "I1"), AssignmentRequest("R2", "I2")]})
        def dispatch(view):
            seen.append(view)
            return script(view)
        result = simulate(s, g, dispatch)
        at_five = next(v for v in seen if v.time == 5)
        self.assertEqual({v.incident.id for v in at_five.incidents}, {"I1", "I2"})
        self.assertEqual(len(result.assignments), 2)

    def test_completion_and_release_same_time_use_updated_location(self):
        """First job ends at 7 in B; new job at 7 routes from B, not station A."""
        s, g = fixture([incident("I1"), incident("I2", location="A", timestamp=7, treatment=0)])
        result = scripted(s, g, {0: [("R", "I1")], 7: [("R", "I2")]})
        self.assertEqual(result.assignments[1].route.nodes, ("B", "A"))
        self.assertEqual(result.assignments[1].arrival_time, 10)
        events = [e.kind for e in result.events if e.time == 7]
        self.assertLess(events.index("completion"), events.index("dispatch"))
        self.assertLess(events.index("release"), events.index("dispatch"))

    def test_initial_busy_and_unknown_position_until_ready(self):
        """An initially busy responder is released at its supplied start node."""
        s, g = fixture([incident()], [responder(ready=10, busy=True)])
        seen = []
        script = ScriptedDispatcher({10: [AssignmentRequest("R", "I")]})
        def dispatch(view):
            seen.append(view)
            return script(view)
        result = simulate(s, g, dispatch)
        self.assertEqual((seen[0].responders[0].status, seen[0].responders[0].location),
                         ("initially_busy", None))
        self.assertEqual(seen[0].candidates, ())
        self.assertEqual(result.assignments[0].departure_time, 10)
        self.assertEqual(result.assignments[0].arrival_time, 15)

    def test_initial_busy_zero_is_ready_before_zero_dispatch(self):
        """Busy with zero remaining time is released before decisions at zero."""
        s, g = fixture([incident(location="A", deadline=0, treatment=0)],
                        [responder(ready=0, busy=True)])
        result = scripted(s, g, {0: [("R", "I")]})
        self.assertEqual(result.time, 0)
        self.assertEqual(result.incidents[0].deadline_result, "met")

    def test_multiple_zero_jobs_at_exact_deadline_terminate(self):
        """Same-node zero-service jobs can chain at one timestamp before deadline expiry."""
        s, g = fixture([incident(str(i), "A", timestamp=5, deadline=5, treatment=0) for i in range(4)])
        calls = []
        def dispatch(view):
            calls.append(view.time)
            return [AssignmentRequest(c.responder_id, c.incident_id) for c in view.candidates[:1]]
        result = simulate(s, g, dispatch)
        self.assertEqual(len(result.assignments), 4)
        self.assertEqual(result.time, 5)
        self.assertTrue(all(i.status == "completed" and i.deadline_result == "met" for i in result.incidents))
        self.assertLess(len(calls), 10)

    def test_zero_travel_positive_treatment_and_zero_treatment_positive_travel(self):
        """Zero durations preserve event order without releasing a responder early."""
        for location, treatment, arrival, completion in (("A", 3, 0, 3), ("B", 0, 5, 5)):
            s, g = fixture([incident(location=location, treatment=treatment)])
            result = scripted(s, g, {0: [("R", "I")]})
            self.assertEqual((result.incidents[0].arrival_time, result.time), (arrival, completion))
            self.assertEqual([e.kind for e in result.events if e.kind in {"dispatch", "arrival", "completion"}],
                             ["dispatch", "arrival", "completion"])

    def test_arrival_equality_and_service_after_deadline(self):
        """Arrival at deadline 5 meets it; treatment may legitimately finish at 15."""
        s, g = fixture([incident(deadline=5, treatment=10)])
        result = scripted(s, g, {0: [("R", "I")]})
        self.assertEqual(result.time, 15)
        self.assertEqual(result.incidents[0].deadline_result, "met")
        self.assertFalse(any(e.kind == "deadline_missed" for e in result.events))

    def test_strict_deadline_closure_is_separate_from_outcome(self):
        """Strict unhandled work is closed for policy reasons and independently marked missed."""
        s, g = fixture([incident(deadline=2)])
        result = simulate(s, g, lambda view: ())
        view = result.incidents[0]
        self.assertEqual((view.status, view.deadline_result), ("closed_unassigned", "missed"))
        self.assertEqual(view.unassigned_reason, "strict_deadline_unassigned")
        self.assertEqual(result.assignments, ())

    def test_late_response_can_complete_after_missing_deadline(self):
        """Allow-late policy preserves missed outcomes while finishing assigned work."""
        s, g = fixture([incident(deadline=2)])
        result = scripted(s, g, {0: [("R", "I")]}, strict_deadlines=False)
        view = result.incidents[0]
        self.assertEqual((view.status, view.deadline_result), ("completed", "missed"))
        self.assertEqual((view.arrival_time, view.completion_time), (5, 7))
        self.assertEqual([e.time for e in result.events if e.kind == "deadline_missed"], [2])

    def test_late_dispatch_after_deadline_keeps_pending_until_response(self):
        """At time 3 the missed incident is still pending in allow-late mode."""
        s, g = fixture([incident(deadline=2)])
        seen = []
        script = ScriptedDispatcher({3: [AssignmentRequest("R", "I")]})
        def dispatch(view):
            seen.append(view)
            return script(view)
        result = simulate(s, g, dispatch, strict_deadlines=False, decision_times=script.decision_times)
        at_three = next(v for v in seen if v.time == 3).incidents[0]
        self.assertEqual((at_three.status, at_three.deadline_result), ("pending", "missed"))
        self.assertEqual(result.incidents[0].arrival_time, 8)

    def test_strict_rejects_late_assignment(self):
        """A predicted-late request is invalid in strict mode, not silently accepted."""
        s, g = fixture([incident(deadline=2)])
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            scripted(s, g, {0: [("R", "I")]})

    def test_unreachable_work_is_explicitly_unhandled(self):
        """Missing routes never create assignments or infinite retry loops."""
        for strict in (True, False):
            s, g = fixture([incident(deadline=4)], edges=())
            calls = []
            def dispatch(view):
                calls.append(view.time)
                self.assertEqual(view.candidates, ())
                return ()
            result = simulate(s, g, dispatch, strict_deadlines=strict)
            self.assertEqual(result.incidents[0].status, "closed_unassigned")
            self.assertEqual(result.incidents[0].deadline_result, "missed")
            self.assertEqual(result.time, 4)
            self.assertEqual(calls, [0, 4])

    def test_empty_decisions_advance_to_future_releases_and_deadlines(self):
        """No free responders/assignments must not hide future incidents or spin."""
        s, g = fixture([incident("I1", timestamp=100, deadline=101),
                        incident("I2", timestamp=5000, deadline=5001)], responders=[])
        seen = []
        def dispatch(view):
            seen.append(view.time)
            return ()
        result = simulate(s, g, dispatch)
        self.assertEqual(seen, [0, 100, 101, 5000, 5001])
        self.assertEqual(len(result.incidents), 2)

    def test_deadline_before_release_and_fractional_times(self):
        """Badly timed incidents are revealed, never scheduled backwards; fractions remain."""
        s, g = fixture([incident(timestamp=2.5, deadline=1)])
        result = simulate(s, g, lambda view: ())
        self.assertEqual(result.time, 2.5)
        self.assertEqual(result.incidents[0].deadline_result, "missed")
        seen = []
        def inspect(view):
            seen.append(view)
            return ()
        simulate(s, g, inspect, strict_deadlines=False)
        at_release = next(view for view in seen if view.time == 2.5)
        self.assertEqual(at_release.incidents[0].deadline_result, "missed")
        s, g = fixture([incident(timestamp=.25, deadline=2, treatment=.125)], edges=(("A", "B", .5),))
        result = scripted(s, g, {.25: [("R", "I")]})
        self.assertEqual((result.assignments[0].arrival_time, result.time), (.75, .875))

    def test_no_epsilon_reveals_nearly_simultaneous_future_work(self):
        """Different float timestamps stay distinct rather than being merged by tolerance."""
        s, g = fixture([incident("I1", timestamp=1), incident("I2", timestamp=1.000000001)])
        seen = []
        def dispatch(view):
            seen.append(view)
            return ()
        simulate(s, g, dispatch)
        at_one = next(v for v in seen if v.time == 1)
        self.assertEqual([i.incident.id for i in at_one.incidents], ["I1"])

    def test_invalid_batches_are_atomic_and_no_double_booking(self):
        """One invalid request prevents every dispatch in its batch from committing."""
        s, g = fixture([incident("I1"), incident("I2")], [responder("R1"), responder("R2")])
        batches = [
            [AssignmentRequest("R1", "I1"), AssignmentRequest("R1", "I2")],
            [AssignmentRequest("R1", "I1"), AssignmentRequest("R2", "I1")],
            [AssignmentRequest("R1", "I1"), AssignmentRequest("R2", "unknown")],
        ]
        for batch in batches:
            engine = _Simulator(s, g, lambda view: batch, True, ())
            with self.assertRaises(ValueError):
                engine.run()
            self.assertEqual(engine.assignments, [])
            self.assertTrue(all(r.view.status == "available" for r in engine.responders.values()))

    def test_invalid_capability_busy_and_unrevealed_requests(self):
        """The engine validates current eligibility even if a script knows future IDs."""
        cases = [fixture([incident(capability="CPR")]),
                 fixture([incident()], [responder(ready=10, busy=True)]),
                 fixture([incident(timestamp=10)])]
        for s, g in cases:
            with self.assertRaisesRegex(ValueError, "Ineligible"):
                scripted(s, g, {0: [("R", "I")]})

    def test_nonpreemption_with_new_critical_incident(self):
        """A later urgent release cannot free or redirect a committed travelling responder."""
        s, g = fixture([incident("I1", treatment=10),
                        replace(incident("I2", timestamp=1), priority="Critical")])
        seen = []
        script = ScriptedDispatcher({0: [AssignmentRequest("R", "I1")]})
        def dispatch(view):
            seen.append(view)
            return script(view)
        result = simulate(s, g, dispatch)
        at_one = next(v for v in seen if v.time == 1)
        self.assertEqual((at_one.responders[0].status, at_one.responders[0].location), ("travelling", None))
        self.assertEqual(at_one.candidates, ())
        self.assertEqual(result.assignments[0].incident_id, "I1")

    def test_snapshot_isolation_and_input_preservation(self):
        """Earlier views and original records/graph remain unchanged after later transitions."""
        s, g = fixture([incident()])
        original = copy.deepcopy(s)
        edges = {n.id: g.neighbors(n.id) for n in s.nodes}
        seen = []
        script = ScriptedDispatcher({0: [AssignmentRequest("R", "I")]})
        def dispatch(view):
            seen.append(view)
            return script(view)
        simulate(s, g, dispatch)
        self.assertEqual(s, original)
        self.assertEqual(edges, {n.id: g.neighbors(n.id) for n in s.nodes})
        self.assertEqual(seen[0].responders[0].status, "available")
        self.assertEqual(seen[0].incidents[0].status, "pending")

    def test_invalid_times_and_inconsistent_initial_state(self):
        """Reject invalid wake-ups/policies and invalid initial availability."""
        s, g = fixture([incident()])
        for time in (-1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                simulate(s, g, lambda view: (), decision_times=[time])
        with self.assertRaises(ValueError):
            simulate(s, g, lambda view: (), strict_deadlines="strict")
        bad = replace(s, responders=(responder(ready=2),))
        with self.assertRaises(ValueError):
            simulate(bad, g, lambda view: ())

    def test_empty_scenario_terminates(self):
        """An empty input stream needs one initial decision, not an infinite loop."""
        s, g = fixture([])
        result = simulate(s, g, lambda view: ())
        self.assertEqual((result.time, result.assignments, result.incidents), (0, (), ()))

    def test_unrepresentable_clock_advance_fails_instead_of_becoming_zero(self):
        """At huge times, small positive travel must not collapse into immediate arrival."""
        s, g = fixture([incident(timestamp=1e20, deadline=1e21)], edges=(("A", "B", 1),))
        with self.assertRaisesRegex(ValueError, "not representable"):
            simulate(s, g, lambda view: ())

    def test_real_scenario_script_uses_estimates_and_finishes_service_after_deadline(self):
        """Real Scenario1 scripts exercise Bayesian routing, initial busy time and completion."""
        s = load_scenario(ROOT / "Part 1/Scenarios/Scenario1")
        g = build_bayesian_graph(s, infer_scenario(s), blocked_threshold=.2)
        script = load_script(ROOT / "Part 1/examples/scenario1_script.json")
        result = simulate(s, g, script, decision_times=script.decision_times)
        self.assertEqual(len(result.assignments), 4)
        states = {v.incident.id: v for v in result.incidents}
        self.assertAlmostEqual(states["I1"].arrival_time, 66.96878612716763)
        self.assertAlmostEqual(states["I2"].completion_time, 116.77803468208094)
        self.assertAlmostEqual(states["I5"].arrival_time, 197.34714003944772)
        self.assertAlmostEqual(states["I5"].completion_time, 217.34714003944772)
        self.assertEqual(states["I5"].deadline_result, "met")
        self.assertTrue(all(v.deadline_result == "missed" for key, v in states.items()
                            if key in {"I3", "I6", "I7"}))

    def test_all_real_scenarios_reveal_all_incidents_without_an_allocator(self):
        """No-op dispatch verifies complete streams and finite strict/late termination."""
        for name in ("Scenario1", "Scenario2", "Scenario3"):
            s = load_scenario(ROOT / "Part 1/Scenarios" / name)
            g = build_bayesian_graph(s, infer_scenario(s), blocked_threshold=.2)
            for strict in (True, False):
                result = simulate(s, g, lambda view: (), strict_deadlines=strict)
                self.assertEqual(len(result.incidents), len(s.incidents))
                self.assertTrue(all(v.deadline_result == "missed" and v.status == "closed_unassigned"
                                    for v in result.incidents))

    def test_real_commitments_independent_replay(self):
        """Replay Scenario1 commitments without consulting the controller's private state."""
        s = load_scenario(ROOT / "Part 1/Scenarios/Scenario1")
        graph = build_bayesian_graph(s, infer_scenario(s), blocked_threshold=.2)
        script = load_script(ROOT / "Part 1/examples/scenario1_script.json")
        result = simulate(s, graph, script, decision_times=script.decision_times)
        responders = {r.id: r for r in s.responders}
        incidents = {i.id: i for i in s.incidents}
        locations = {r.id: r.start_location for r in s.responders}
        ready = {r.id: r.time_until_available for r in s.responders}
        handled = set()
        for record in result.assignments:
            incident_input = incidents[record.incident_id]
            self.assertNotIn(record.incident_id, handled)
            self.assertIn(incident_input.required_capability, responders[record.responder_id].capabilities)
            self.assertGreaterEqual(record.departure_time, incident_input.timestamp)
            self.assertGreaterEqual(record.departure_time, ready[record.responder_id])
            self.assertEqual(record.route.nodes[0], locations[record.responder_id])
            self.assertEqual(record.route.nodes[-1], incident_input.location)
            cost = 0
            for a, b, road in zip(record.route.nodes, record.route.nodes[1:], record.route.roads):
                edge = next(e for e in graph.neighbors(a) if e.target == b and e.road_id == road)
                cost += edge.seconds
            self.assertAlmostEqual(record.route.seconds, cost)
            self.assertAlmostEqual(record.arrival_time, record.departure_time + cost)
            self.assertLessEqual(record.arrival_time, incident_input.deadline)
            self.assertAlmostEqual(record.completion_time, record.arrival_time + incident_input.time_required)
            locations[record.responder_id] = incident_input.location
            ready[record.responder_id] = record.completion_time
            handled.add(record.incident_id)


if __name__ == "__main__":
    unittest.main()
