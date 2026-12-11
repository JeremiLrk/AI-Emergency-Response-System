"""Verify the decision and completion interface before adding learning."""

from dataclasses import replace
import unittest

from emergency_response.learning.late_admission.allocator import LateAdmissionAllocator, simulate_late_admission
from emergency_response.outputs import make_plan
from emergency_response.plan_validation import validate_plan
from emergency_response.simulation import build_team_candidates
from fixtures import fixture, incident, network
from test_team_generation import decision, responder_view


class LearningInterfaceTests(unittest.TestCase):
    def test_mask_is_read_only_and_removes_duplicate_batches(self):
        # A single compatible late team makes accept an alias of accept-one.
        """Reading the allowed actions leaves the state unchanged and removes actions that produce the same assignments."""
        graph, _, _ = network([("A", "B", 5, 0)])
        snapshot = decision([incident(deadline=2)], [responder_view("R", "A", "First aid")],
                            strict=False)
        teams = build_team_candidates(snapshot, graph)

        def choose(current, options):
            self.assertIs(current, snapshot)
            self.assertEqual(tuple(options), ("preserve", "accept_one"))
            with self.assertRaises(TypeError):
                options["accept"] = ()
            return "accept"

        allocator = LateAdmissionAllocator("preserve", chooser=choose)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            allocator.solve_prepared(allocator.prepare(snapshot, teams))

    def test_same_time_completions_follow_the_decisions_that_caused_them(self):
        # Both zero-duration Critical calls complete at time zero with the same
        # responder. A later unrouteable call causes no chooser call or reward.
        """Check that same-time completions follow the decisions that caused them."""
        events = []
        calls = [replace(incident(name, "A", deadline=0, treatment=0), priority="Critical")
                 for name in ("one", "two")]
        calls.append(incident("unrouteable", "C", timestamp=3, deadline=4))
        scenario, graph = fixture(calls, edges=())

        class Trace:
            def choose(self, snapshot, options):
                events.append(("decision", snapshot.time, tuple(options)))
                return "preserve"

            def completed(self, priority, on_time):
                events.append(("completion", priority, on_time))

            def finish(self):
                events.append(("terminal",))

        trace = Trace()
        allocator = LateAdmissionAllocator("preserve", chooser=trace.choose)
        result = simulate_late_admission(scenario, graph, allocator, episode_observer=trace)
        self.assertEqual(events, [
            ("decision", 0, ("preserve",)), ("completion", "Critical", True),
            ("decision", 0, ("preserve",)), ("completion", "Critical", True),
            ("terminal",),
        ])
        self.assertTrue(validate_plan(scenario, make_plan(result), strict_deadlines=False,
                                      team_plan=True).valid)

    def test_optional_zero_budget_keeps_anchor_and_selective_action(self):
        # A zero optional allowance must never erase the independently ranked
        # single late team or make the full action available without an incumbent.
        """A zero optional work budget keeps the strict anchor and the supported selective action."""
        graph, _, _ = network([("A", "B", 5, 0)])
        snapshot = decision([incident(deadline=2)], [responder_view("R", "A", "First aid")],
                            strict=False)
        teams = build_team_candidates(snapshot, graph)
        portfolio = LateAdmissionAllocator("preserve", optional_work_limit=0).build_portfolio(snapshot, teams)
        self.assertEqual(tuple(portfolio.available_actions()), ("preserve", "accept_one"))
        self.assertEqual(portfolio.optional.status, "BUDGET_EXHAUSTED")
