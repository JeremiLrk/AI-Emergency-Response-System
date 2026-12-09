"""One bounded deferral of a flexible call with a known near-term replacement."""
from collections import Counter, defaultdict
from dataclasses import replace
from math import isfinite

from ...allocation import CspTeamAllocator
from ...relocation import TravelTimes, district
from ...simulation import _Simulator, _time
from .learner import AllocationQ

WAIT = 120
MIN_SLACK = 600
MIN_OCCUPATION = 600
RARE = 2
FEATURE_NAMES = ("bias", "free_fraction", "urgent_pressure", "intentional_deferral",
                 "excess_slack", "low_priority", "rare_skills_preserved",
                 "occupation_avoided", "replacement_readiness", "demand_at_origin")


class DeferralQ(AllocationQ):
    def __init__(self, weights=None):
        super().__init__(shared=True)
        self.feature_version = "deferral-v1"
        self.feature_names = FEATURE_NAMES
        self.weights = (0.,) * len(FEATURE_NAMES) if weights is None else tuple(weights)
        if len(self.weights) != len(FEATURE_NAMES) or not all(isfinite(w) for w in self.weights):
            raise ValueError("Invalid deferral checkpoint weights")


def proposal(snapshot, selected, times, roster, urgent_skills, deferred):
    """Use only the current view, including the expected end of committed jobs."""
    pending = {v.incident.id: v.incident for v in snapshot.incidents}
    responders = {r.id: r for r in snapshot.responders}
    free = [r for r in snapshot.responders if r.can_dispatch]
    counts = Counter(s for r in free for s in r.capabilities)
    spent = {m.responder_id for t in selected for m in t.members}
    choices = []
    for team in selected:
        incident = pending[team.incident_id]
        slack = incident.deadline - team.arrival_time
        if (incident.priority not in ("Medium", "Low") or incident.id in deferred or not team.on_time
                or slack < MIN_SLACK or team.occupation_time < MIN_OCCUPATION):
            continue
        rare = {s for m in team.members for s in responders[m.responder_id].capabilities & urgent_skills
                if counts[s] <= RARE and not any(s in r.capabilities and r.id not in spent for r in free)}
        if not rare:
            continue
        backup = []
        for r in snapshot.responders:
            if (r.id in spent or r.incident_id not in pending or r.status not in ("travelling", "waiting", "treating")
                    or not snapshot.time < r.available_at <= snapshot.time + WAIT
                    or not incident.required_capabilities <= r.capabilities):
                continue
            if roster is not None and not any(s.contains(r.available_at) and s.contains(snapshot.time + WAIT)
                                              for s in roster.get(r.id, ())):
                continue
            travel = times.seconds(pending[r.incident_id].location, incident.location)
            if snapshot.time + WAIT + travel + MIN_SLACK/2 <= incident.deadline:
                backup.append((r.available_at, r.id))
        if backup:
            available, responder = min(backup)
            choices.append((team, incident, slack, rare, available, responder))
    return min(choices, key=lambda x: (-len(x[3]), x[1].priority != "Low", -x[2], x[1].id), default=None)


def vectors(snapshot, option, nodes, forecast):
    team, incident, slack, rare, available, _ = option
    free = sum(r.can_dispatch for r in snapshot.responders) / max(1, len(snapshot.responders))
    urgent = min(1., sum(v.status == "pending" and v.incident.priority in ("High", "Critical")
                         for v in snapshot.incidents) / 5)
    common = (1., free, urgent)
    weights = forecast(snapshot)
    responders = {r.id: r for r in snapshot.responders}
    pressure = max(weights[district(nodes[responders[m.responder_id].location])] for m in team.members)
    return {"strict": (*common, *(0.,)*7),
            "defer": (*common, 1., min(1., slack/1800), float(incident.priority == "Low"),
                      min(1., len(rare)/4), min(1., team.occupation_time/2400),
                      (available-snapshot.time)/WAIT, pressure)}


class DeferralAllocator(CspTeamAllocator):
    def __init__(self, *, graph, shifts, nodes, forecast, demand, episode=None, fixed=False,
                 force=None, **kwargs):
        super().__init__(**kwargs)
        self.episode, self.fixed, self.force = episode, fixed, force
        self.times, self.forecast = TravelTimes(graph), forecast
        self.nodes = {node.id: node for node in nodes}
        self.roster = None if shifts is None else defaultdict(list)
        for shift in shifts or ():
            self.roster[shift.responder_id].append(shift)
        self.urgent_skills = {s for entries in demand.blocks for p, required, _ in entries
                              if p in ("Critical", "High") for s in required}
        self.deferrals = {}
        self.reconsider_at = None
        self.counts = Counter()
        self.offers = []

    def solve(self, snapshot, team_candidates, *, decision_scope=None):
        if not snapshot.strict_deadlines:
            raise ValueError("Deferral requires strict deadline dispatch")
        normal = super().solve(snapshot, team_candidates, decision_scope=decision_scope)
        selection, wake = normal.selected, None
        option = proposal(snapshot, selection, self.times, self.roster, self.urgent_skills, self.deferrals
                          ) if normal.diagnostic.lexicographic_optimal else None
        if option:
            team, incident, slack, rare, available, backup = option
            self.counts["genuine"] += 1
            choice = self.episode.choose(vectors(snapshot, option, self.nodes, self.forecast), now=snapshot.time
                                         ) if self.episode else ("defer" if self.fixed or self.force == (
                                             snapshot.time, incident.id) else "strict")
            self.offers.append({"time": snapshot.time, "incident": incident.id, "priority": incident.priority,
                                "slack": slack, "rare": sorted(rare), "occupation_seconds": team.occupation_time,
                                "release": incident.timestamp, "deadline": incident.deadline,
                                "backup_ready": available, "backup": backup, "selected": choice,
                                "responders": [m.responder_id for m in team.members]})
            if choice == "defer":
                wake = snapshot.time + WAIT
                self.deferrals[incident.id] = snapshot.time
                self.counts["deferred"] += 1
                selection = tuple(t for t in selection if t != team)
        if self.episode:
            self.episode.book(selection, snapshot)
        self.reconsider_at = wake
        return replace(normal, selected=selection)


class _DeferralSimulation(_Simulator):
    """Bridge the opt-in allocator to the existing wake event, only in this study."""

    def _dispatch_teams(self, snapshot):
        self.dispatcher.reconsider_at = None
        super()._dispatch_teams(snapshot)
        wake = self.dispatcher.reconsider_at
        if wake is not None:
            if _time(wake, "reconsideration") <= snapshot.time:
                raise ValueError("Reconsideration must advance simulated time")
            self._schedule(wake, "wake", None)


def simulate_deferrals(scenario, graph, allocator, *, strict_deadlines=True, route_planner=None,
                       reporting="summary", relocation=None):
    if relocation is not None or not strict_deadlines:
        raise ValueError("The deferral study uses strict dispatch without relocations")
    return _DeferralSimulation(scenario, graph, allocator, strict_deadlines, (), route_planner, False,
                               team_mode=True, reporting=reporting).run()
