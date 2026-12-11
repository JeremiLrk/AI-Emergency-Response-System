"""Bounded deferral, scheduler and training accounting regression tests."""
from dataclasses import replace
from random import Random
import unittest

from emergency_response.allocation import CspTeamAllocator
from emergency_response.learning.allocation.deferral import DeferralAllocator, DeferralQ, WAIT, simulate_deferrals
from emergency_response.learning.allocation.learner import AllocationQ, Episode
from emergency_response.learning.relocation.coverage import fit_demand
from emergency_response.outputs import make_plan
from emergency_response.plan_validation import validate_plan
from fixtures import fixture, incident, responder


class Once(CspTeamAllocator):
    def __init__(self, wait):
        super().__init__(deterministic_work_limit=1)
        self.wait, self.times = wait, []

    def solve(self, snapshot, candidates, *, decision_scope=None):
        native = super().solve(snapshot, candidates, decision_scope=decision_scope)
        self.times.append(snapshot.time)
        if len(self.times) == 1:
            self.reconsider_at = snapshot.time + self.wait
            return replace(native, selected=())
        return native


class DeferralTests(unittest.TestCase):
    def test_explicit_reconsideration_runs_without_release_or_completion(self):
        """Check that explicit reconsideration runs without release or completion."""
        call = replace(incident(deadline=1000), priority="Medium")
        s, graph = fixture([call])
        allocator = Once(WAIT)
        result = simulate_deferrals(s, graph, allocator, reporting="summary")
        self.assertEqual(allocator.times[:2], [0, WAIT])
        self.assertEqual(result.assignments[0].departure_time, WAIT)
        self.assertEqual(result.incidents[0].incident, call)
        self.assertTrue(validate_plan(s, make_plan(result), team_plan=True).valid)
        with self.assertRaisesRegex(ValueError, "advance"):
            simulate_deferrals(s, graph, Once(0), reporting="summary")

    def scenario(self, priority="Medium", deadline=1000):
        early = incident("early", location="B", treatment=90)
        flexible = replace(incident("flexible", location="A", timestamp=10, deadline=deadline, treatment=1000),
                           priority=priority)
        s, graph = fixture([early, flexible], [responder("rare", "A"), responder("backup", "B")])
        demand = fit_demand([("training", [replace(early, priority="Critical")])])
        return s, graph, DeferralAllocator(graph=graph, shifts=None, nodes=s.nodes,
                                          forecast=lambda _: [1/6]*6, demand=demand, fixed=True,
                                          deterministic_work_limit=1)

    def test_real_deferral_records_once_and_preserves_input(self):
        """A real deferral is logged once and keeps the original incident data."""
        s, graph, allocator = self.scenario()
        result = simulate_deferrals(s, graph, allocator, reporting="summary")
        self.assertEqual(allocator.deferrals, {"flexible": 10})
        dispatch = next(a for a in result.assignments if a.incident_id == "flexible")
        self.assertGreater(dispatch.departure_time, 10)
        self.assertLessEqual(dispatch.departure_time, 10+WAIT)
        self.assertEqual(result.incidents[1].incident, s.incidents[1])
        self.assertTrue(validate_plan(s, make_plan(result), team_plan=True).valid)

    def test_no_deferral_of_urgent_or_small_slack(self):
        """Do not intentionally delay urgent calls or calls with too little time left to reach them."""
        for priority, deadline in (("High", 1000), ("Critical", 1000), ("Medium", 500)):
            with self.subTest(priority=priority, deadline=deadline):
                s, graph, allocator = self.scenario(priority, deadline)
                result = simulate_deferrals(s, graph, allocator, reporting="summary")
                self.assertEqual(allocator.deferrals, {})
                self.assertEqual(result.assignments[1].departure_time, 10)

    def test_reward_buffer_and_terminal_feedback(self):
        """Rewards accumulate between choices, and the final update includes the remaining reward."""
        q = AllocationQ(shared=True)
        episode = Episode(q, None, training=True, epsilon=0., rng=Random(31), variant="preservation")
        zero = (0.,)*10
        feature = (1., 0., 0., 0., 0., 0., 1., 0., 0., 0.)
        episode.choose({"scarce": feature, "strict": zero}, now=5)
        episode._book(12)
        episode.finish()
        self.assertEqual(episode.updates, 1)
        self.assertAlmostEqual(episode.terminal_td, (12+.3)/12)
        self.assertEqual(episode.diagnostics()["td_by_action"]["scarce"][0], 1)
        self.assertEqual(DeferralQ().weights, zero)
