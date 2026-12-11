"""Verify exact team enumeration and the read-only, route-aware team preview."""

from copy import deepcopy
from dataclasses import replace
from itertools import combinations
from math import inf, nextafter
import random
import unittest
from unittest.mock import patch

from emergency_response.search import Route, ucs
from emergency_response.simulation import build_team_candidates
from emergency_response.simulation_models import DecisionSnapshot, IncidentView, ResponderView, TeamMember
from emergency_response.team_generation import minimal_teams
from fixtures import incident, network


def responder_view(id, location, *skills, status="available", on_duty=True):
    return ResponderView(id, frozenset(skills), status, location, 0, None, on_duty)


def decision(incidents, responders, *, now=0.0, strict=True):
    return DecisionSnapshot(now, tuple(responders),
                            tuple(IncidentView(i, "pending", "not_due") for i in incidents),
                            (), strict)


def member(id, skills):
    return TeamMember(id, frozenset(skills), Route(("A",), (), 0), 0)


def team_ids(teams):
    return tuple(tuple(m.responder_id for m in team) for team in teams)


def exhaustive_teams(required, members):
    # Independent reference: try every subset and every single-member removal.
    def covers(team):
        return required <= set().union(*(m.skills for m in team))

    return tuple(sorted(
        tuple(sorted(m.responder_id for m in subset))
        for size in range(1, len(members) + 1)
        for subset in combinations(members, size)
        if covers(subset) and not any(covers(subset[:i] + subset[i+1:]) for i in range(size))
    ))


class TeamGenerationTests(unittest.TestCase):
    def test_solo_and_specialist_teams_are_kept_with_distinct_responder_ids(self):
        # A faster solo responder does not eliminate a pair of specialists, and
        # two different responders with identical skills remain distinct choices.
        """Check that solo and specialist teams are kept with distinct responder ids."""
        required = frozenset({"A", "B"})
        members = (member("solo", "AB"), member("a2", "A"), member("b", "B"), member("a1", "A"))
        actual = team_ids(minimal_teams(required, members))
        self.assertEqual(actual, (("a1", "b"), ("a2", "b"), ("solo",)))

    def test_redundant_prefixes_and_repeated_branch_orders(self):
        # The same team of overlapping specialists can be found from different
        # branches. A redundant member must never survive into the output.
        """Team enumeration drops redundant members and avoids duplicate teams from different search orders."""
        required = frozenset("ABC")
        members = tuple(member(str(i), skills) for i, skills in enumerate(("AB", "AC", "BC", "A", "ABC")))
        actual = team_ids(minimal_teams(required, members))
        self.assertEqual(actual, exhaustive_teams(required, members))
        self.assertEqual(len(actual), len(set(actual)))

    def test_random_small_skill_pools_match_the_exhaustive_oracle(self):
        # Seeded cases include missing skills, irrelevant skills, overlapping
        # contributors, no responders, and requirements up to four skills.
        """Check that random small skill pools match the exhaustive reference implementation."""
        rng = random.Random(20261206)
        for trial in range(350):
            required = frozenset(rng.sample("ABCD", rng.randint(1, 4)))
            members = [member(str(i), [skill for skill in "ABCDE" if rng.random() < 0.4])
                       for i in range(rng.randint(0, 7))]
            expected = exhaustive_teams(required, members)
            rng.shuffle(members)
            with self.subTest(trial=trial):
                self.assertEqual(team_ids(minimal_teams(required, tuple(members))), expected)

    def test_preview_timings_include_waiting_and_leave_inputs_unchanged(self):
        # The first member waits on scene. Response includes the ten seconds
        # before dispatch, while occupation starts when both members leave.
        """Check that preview timings include waiting and leave inputs unchanged."""
        graph, _, _ = network([("A", "D", 3, 0), ("B", "D", 5, 0)])
        call = incident(location="D", timestamp=10, deadline=25, treatment=7,
                        capability="Rescue;First aid")
        snapshot = decision([call], [responder_view("B", "B", "Rescue"),
                                     responder_view("A", "A", "First aid")], now=20)
        before = deepcopy(snapshot)
        original_edges = {node: graph.neighbors(node) for node in ("A", "B", "D")}
        team, = build_team_candidates(snapshot, graph)
        self.assertEqual([(m.responder_id, m.arrival_time) for m in team.members], [("A", 23), ("B", 25)])
        self.assertEqual((team.departure_time, team.arrival_time, team.response_time,
                          team.completion_time, team.occupation_time, team.on_time),
                         (20, 25, 15, 32, 12, True))
        self.assertEqual(snapshot, before)
        self.assertEqual({node: graph.neighbors(node) for node in original_edges}, original_edges)
        self.assertEqual(build_team_candidates(snapshot, graph), (team,))

    def test_impossible_skill_union_skips_routes(self):
        # Off-duty and busy specialists do not count toward the covered skills.
        """Skip route searches when the responder pool cannot supply every required skill."""
        graph, _, _ = network([("A", "D", 3, 0)])
        call = incident(location="D", capability="First aid;Rescue")
        snapshot = decision([call], [responder_view("a", "A", "First aid"),
                                     responder_view("b", "A", "Rescue", on_duty=False),
                                     responder_view("c", "A", "Rescue", status="initially_busy")])
        with patch("emergency_response.simulation.ucs") as search:
            self.assertEqual(build_team_candidates(snapshot, graph), ())
        search.assert_not_called()

    def test_late_and_unreachable_members_and_zero_travel(self):
        # A same-node responder arrives immediately. An unreachable specialist
        # is always excluded, while a reachable late one is allowed only in late mode.
        """Exclude unreachable and late routes when required, and allow a responder already at the incident node."""
        graph, _, _ = network([("D", "X", 1, 0), ("B", "D", 6, 0)])
        call = incident(location="D", deadline=5, treatment=0, capability="First aid;Rescue")
        snapshot = decision([call], [responder_view("a", "D", "First aid"),
                                     responder_view("b", "B", "Rescue"),
                                     responder_view("c", "X", "Rescue")])
        self.assertEqual(build_team_candidates(snapshot, graph), ())
        team, = build_team_candidates(replace(snapshot, strict_deadlines=False), graph)
        self.assertEqual([(m.responder_id, m.arrival_time) for m in team.members], [("a", 0), ("b", 6)])
        self.assertFalse(team.on_time)

    def test_ucs_reuses_directed_routes_across_responders_and_deadlines(self):
        # UCS is deadline-independent. Reuse its path, then check each incident
        # against its own absolute deadline so the tight one remains infeasible.
        """Check that uniform-cost search reuses directed routes across responders and deadlines."""
        graph, _, _ = network([("A", "D", 5, 0)])
        calls = [incident("tight", "D", deadline=4), incident("open", "D", deadline=5)]
        snapshot = decision(calls, [responder_view("b", "A", "First aid"),
                                    responder_view("a", "A", "First aid")])
        with patch("emergency_response.simulation.ucs", wraps=ucs) as search:
            candidates = build_team_candidates(snapshot, graph)
        self.assertEqual(search.call_count, 1)
        self.assertEqual([(c.incident_id, c.members[0].responder_id) for c in candidates],
                         [("open", "a"), ("open", "b")])

    def test_hmm_team_routes_use_budget_specific_cache_keys(self):
        # Two calls share one budget and accept the cleaner detour. The tighter
        # call needs the fastest route. A different budget must trigger a new search.
        """Check that HMM team routes use budget specific cached routes."""
        arcs = [("A", "B", 10, .9), ("B", "D", 10, .9), ("A", "C", 10, .1),
                ("C", "D", 11, .1)]
        graph, _, router = network(arcs, policy="bounded", max_extra_fraction=.05)
        calls = [incident(id, "D", deadline=deadline, capability="First aid;Rescue")
                 for id, deadline in (("open2", 21), ("tight", 20), ("open1", 21))]
        responders = [responder_view("b", "A", "Rescue"), responder_view("a", "A", "First aid")]
        snapshot = decision(calls, responders)
        with patch.object(router, "_shortest", wraps=router._shortest) as shortest:
            candidates = build_team_candidates(snapshot, graph, route_planner=router)
            self.assertEqual(shortest.call_count, 2)
            reversed_snapshot = decision(reversed(calls), reversed(responders))
            self.assertEqual(build_team_candidates(reversed_snapshot, graph, route_planner=router), candidates)
            self.assertEqual(shortest.call_count, 4)  # No cache reuse across decisions.
        self.assertEqual([(c.incident_id, c.arrival_time, c.members[0].route.nodes) for c in candidates],
                         [("open1", 21, ("A", "C", "D")), ("open2", 21, ("A", "C", "D")),
                          ("tight", 20, ("A", "B", "D"))])
        self.assertTrue(all(c.members[0].route is c.members[1].route for c in candidates))

    def test_budget_rounding_falls_back_to_ucs_at_the_exact_deadline(self):
        # The remaining budget rounds to 1.0, but adding the slightly larger
        # route duration to now still rounds to the absolute deadline of 2.0.
        """Check that budget rounding falls back to uniform-cost search at the exact deadline."""
        duration = nextafter(1.0, inf)
        graph, _, router = network([("A", "D", duration, .5)])
        call = incident(location="D", deadline=2, capability="First aid;Rescue")
        snapshot = decision([call], [responder_view("a", "A", "First aid"),
                                     responder_view("b", "D", "Rescue")], now=1)
        self.assertIsNone(router(graph, "A", "D", max_seconds=1))
        with patch("emergency_response.simulation.ucs", wraps=ucs) as search:
            team, = build_team_candidates(snapshot, graph, route_planner=router)
        self.assertEqual(search.call_count, 1)
        self.assertEqual((team.arrival_time, team.on_time), (2, True))

    def test_custom_callbacks_are_not_cached_and_unreleased_work_is_excluded(self):
        # A callback may be stateful, so preserve one call per relevant responder.
        # A future incident supplied by a direct caller must not get routed.
        """Check that custom callbacks are not cached and unreleased work is excluded."""
        graph, _, _ = network([("A", "D", 2, 0)])
        calls = [incident("future", "D", timestamp=10), incident("released", "D")]
        snapshot = decision(calls, [responder_view("a", "A", "First aid"),
                                    responder_view("b", "A", "First aid")])
        requests = []

        def custom(g, start, goal, *, max_seconds):
            requests.append((start, goal, max_seconds))
            return ucs(g, start, goal)

        candidates = build_team_candidates(snapshot, graph, route_planner=custom)
        self.assertEqual(requests, [("A", "D", 100), ("A", "D", 100)])
        self.assertEqual([c.incident_id for c in candidates], ["released", "released"])
