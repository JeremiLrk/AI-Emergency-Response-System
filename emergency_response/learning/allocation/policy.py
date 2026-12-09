"""Opt-in team substitutions after the original strict allocator has chosen a batch."""
from collections import Counter, defaultdict
from dataclasses import replace
from math import fsum

from ...allocation import CspTeamAllocator
from ...relocation import RelocationSettings, TravelTimes
from ..relocation.coverage import block

ACTIONS = ("strict", "scarce", "spatial")
FEATURE_NAMES = tuple(f"{action}_{name}" for action in ACTIONS for name in
                      ("bias", "free_fraction", "urgent_pending", "last_provider_fraction",
                       "response_extra", "workload_delta", "scarcity_gain", "spatial_gain"))
SHARED_FEATURE_NAMES = ("bias", "free_fraction", "urgent_pending", "last_provider_fraction",
                        "response_extra", "workload_delta", "scarcity_gain", "spatial_gain",
                        "scarcity_when_busy", "coverage_when_urgent")
WORKLOAD_FEATURE_NAMES = (*SHARED_FEATURE_NAMES, "response_extra_when_busy",
                          "workload_delta_when_recently_busy", "coverage_gain_when_recently_busy")
MAX_RESPONSE_EXTRA = 60


def overtime(team, roster):
    start, end = team.departure_time, team.completion_time
    return fsum(max(0., end-start-fsum(max(0., min(end, shift.end)-max(start, shift.start))
                                      for shift in roster.get(member.responder_id, ())))
                for member in team.members)


def scan_substitutions(selected, candidates, *, max_extra=MAX_RESPONSE_EXTRA, overtime_roster=None):
    """Retain the same incidents with at most one feasible team substitution."""
    by_incident = defaultdict(list)
    for candidate in candidates:
        by_incident[candidate.incident_id].append(candidate)
    used = {member.responder_id for team in selected for member in team.members}
    for index, team in enumerate(selected):
        reserved = used - {member.responder_id for member in team.members}
        slack = max_extra(team) if callable(max_extra) else max_extra
        limit = overtime(team, overtime_roster) if overtime_roster is not None else None
        for other in by_incident[team.incident_id]:
            if (other != team and other.on_time and other.response_time <= team.response_time + slack
                    and reserved.isdisjoint(member.responder_id for member in other.members)
                    and (limit is None or overtime(other, overtime_roster) <= limit + 1e-9)):
                yield selected[:index] + (other,) + selected[index + 1:]


class Scores:
    def __init__(self, snapshot, times, district_weights, demand):
        self.free = {r.id: r for r in snapshot.responders if r.can_dispatch}
        self.providers = Counter(s for r in self.free.values() for s in r.capabilities)
        self.spatial_providers = []
        if district_weights is not None:
            profiles = [(skills, count) for p, skills, count in demand.blocks[block(snapshot.time)]
                        if p == "Critical"]
            skills = {s for required, _ in profiles for s in required}
            total = sum(count for _, count in profiles)
            if total:
                for site, weight in zip(RelocationSettings().staging, district_weights, strict=True):
                    near = {rid for rid, r in self.free.items() if times.seconds(r.location, site) <= 300}
                    providers = {s: near.intersection(rid for rid, r in self.free.items() if s in r.capabilities)
                                 for s in skills}
                    for required, count in profiles:
                        pools = tuple(providers[s] for s in required)
                        if all(pools):
                            self.spatial_providers.append((pools, weight * count / total))

    def measure(self, batch, *, spatial=False):
        durations = {m.responder_id: t.occupation_time for t in batch for m in t.members}
        spent = Counter(s for rid in durations for s in self.free[rid].capabilities)
        # Each successive removed provider of a skill is costlier.
        scarcity = fsum(sum(1 / (self.providers[s] - i) for i in range(n))
                        for s, n in sorted(spent.items()))
        workload = fsum(durations.values())
        loss = fsum(w for providers, w in self.spatial_providers
                    if any(pool <= durations.keys() for pool in providers)) if spatial else 0.0
        return (fsum(t.response_time for t in batch), workload, scarcity, loss)


def action_features(snapshot, metrics, providers, *, shared=False, workload_aware=False):
    base = metrics["strict"]
    free = sum(r.can_dispatch for r in snapshot.responders) / max(1, len(snapshot.responders))
    urgent = min(1., sum(v.status == "pending" and v.incident.priority in ("High", "Critical")
                         for v in snapshot.incidents) / 5)
    rare = sum(n == 1 for n in providers.values()) / max(1, len(providers))
    if workload_aware:
        on_duty = [r for r in snapshot.responders if r.on_duty]
        busy = 1 - sum(r.can_dispatch for r in on_duty)/max(1, len(on_duty)) if on_duty else 0.
        pressure = min(1., sum(snapshot.time-600 < v.incident.timestamp <= snapshot.time
                               for v in snapshot.incidents)/10)
    result = {}
    for action, (response, work, scarce, spatial) in metrics.items():
        local = (1., free, urgent, rare, (response-base[0])/60, (work-base[1])/1800,
                 (base[2]-scarce)/5, base[3]-spatial)
        if shared:
            result[action] = (*local, local[6] * (1-free), local[7] * urgent)
            if workload_aware:
                result[action] += (local[4] * busy, local[5] * pressure, local[7] * pressure)
        else:
            result[action] = tuple(x for category in ACTIONS
                                   for x in (local if category == action else (0.,)*len(local)))
    return result


class PortfolioAllocator(CspTeamAllocator):
    def __init__(self, *, policy, forecast=None, demand=None, graph=None, episode=None,
                 max_extra=MAX_RESPONSE_EXTRA, overtime_guard=False, shifts=None, observe=None, **kwargs):
        super().__init__(**kwargs)
        self.policy, self.forecast, self.demand, self.episode = policy, forecast, demand, episode
        self.max_extra = max_extra
        self.observe = observe
        self.overtime_roster = None if not overtime_guard or shifts is None else defaultdict(list)
        if self.overtime_roster is not None:
            for shift in shifts:
                self.overtime_roster[shift.responder_id].append(shift)
        self.times = TravelTimes(graph) if forecast else None
        self.counts = Counter()

    def solve(self, snapshot, team_candidates, *, decision_scope=None):
        if not snapshot.strict_deadlines:
            raise ValueError("Capability substitutions require strict deadlines")
        normal = super().solve(snapshot, team_candidates, decision_scope=decision_scope)
        # Proof of every phase is required before exposing an alternative.
        if not normal.diagnostic.lexicographic_optimal or not normal.selected:
            self.counts["unproven_or_empty"] += 1
            if self.episode:
                self.episode.book(normal.selected, snapshot)
            return normal
        alternatives = list(scan_substitutions(normal.selected, team_candidates, max_extra=self.max_extra,
                                               overtime_roster=self.overtime_roster))
        self.counts["batches"] += 1
        self.counts["selected_incidents"] += len(normal.selected)
        if not alternatives:
            self.counts["forced"] += 1
            if self.episode:
                self.episode.book(normal.selected, snapshot)
            return normal
        spatial = self.forecast is not None and self.policy != "scarce"
        scores = Scores(snapshot, self.times, self.forecast(snapshot) if spatial else None, self.demand)
        baseline = scores.measure(normal.selected, spatial=spatial)
        best = {"strict": (normal.selected, baseline), "scarce": (normal.selected, baseline)}
        if spatial:
            best["spatial"] = normal.selected, baseline
        # Response and occupation trade-offs are in seconds. Scarcity counts inverse providers.
        def key(action, m):
            response, work, scarcity, loss = m
            return (response + work / 20 + 40 * scarcity + (120 * loss if action == "spatial" else 0),
                    response, work)

        for batch in alternatives:
            metrics = scores.measure(batch, spatial=spatial)
            for action in tuple(best)[1:]:
                if key(action, metrics) < key(action, best[action][1]):
                    best[action] = batch, metrics
        self.counts["substitution_batches"] += 1
        self.counts["feasible_substitutions"] += len(alternatives)
        metrics = {}
        allocations = {}
        for action, (batch, stats) in best.items():
            if batch not in allocations.values():
                allocations[action], metrics[action] = batch, stats
        if len(allocations) > 1:
            self.counts["genuine"] += 1
        if self.episode:
            chosen = self.episode.choose(action_features(
                snapshot, metrics, scores.providers, shared=self.episode.learner.shared,
                workload_aware=getattr(self.episode.learner, "workload_aware", False)), now=snapshot.time,
                attribution={name: {team.incident_id: {"responders": [m.responder_id for m in team.members],
                                                       "occupation": team.occupation_time}
                                    for team in batch}
                             for name, batch in allocations.items()} if len(self.episode.feedback) < 6 else None)
        else:
            chosen = self.policy
        if self.observe is not None and len(allocations) > 1:
            replacement = self.observe(
                snapshot, chosen, {a: pair[0] for a, pair in best.items()}, scores, len(alternatives))
            if replacement is not None:
                if self.episode is None or self.episode.training or replacement not in best:
                    raise ValueError("A diagnostic intervention requires an eligible frozen action")
                chosen = replacement
        batch = best[chosen][0]
        self.counts["chosen_" + chosen] += 1
        if batch != normal.selected:
            self.counts["changed"] += 1
        if self.episode:
            self.episode.book(batch, snapshot)
        return replace(normal, selected=batch)
