"""Public relocation rules, independent of any particular relocation policy."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf, isfinite
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .search import Route

STAGING = ("N33", "N52", "F3", "N123", "N98", "N119")
PROTECTED = (("Medical emergency", "Rescue"), ("Life support",), ("Fire suppression",))
STAY = None


@dataclass(frozen=True)
class RelocationSettings:
    staging: tuple[str, ...] = STAGING
    interval: int = 600
    max_seconds: float = 300
    cooldown: float = 900
    horizon: int = 43_200
    protected_profiles: tuple[tuple[str, ...], ...] = PROTECTED
    protection_seconds: float = 300

    def __post_init__(self):
        if (type(self.interval) is not int or type(self.horizon) is not int
                or self.interval < 1 or self.horizon < 1):
            raise ValueError("Relocation interval and horizon must be positive integer seconds")
        for value in (self.max_seconds, self.cooldown, self.protection_seconds):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("Relocation durations must be finite nonnegative seconds")
        if not self.max_seconds or not self.protection_seconds:
            raise ValueError("Trip and coverage limits must be positive")
        if (not isinstance(self.staging, (tuple, list)) or not self.staging
                or any(not isinstance(node, str) or not node for node in self.staging)
                or len(set(self.staging)) != len(self.staging)):
            raise ValueError("Staging nodes must be unique nonempty names")
        profiles = self.protected_profiles
        if not isinstance(profiles, (tuple, list)) or any(
            not isinstance(profile, (tuple, list)) or not profile
            or any(not isinstance(skill, str) or not skill for skill in profile) for profile in profiles
        ):
            raise ValueError("Protected profiles must contain skill names")
        object.__setattr__(self, "staging", tuple(self.staging))
        object.__setattr__(self, "protected_profiles", tuple(tuple(p) for p in profiles))


@dataclass(frozen=True)
class RelocationRecord:
    responder_id: str
    departure_time: float
    route: "Route"
    arrival_time: float

    @property
    def path(self):
        return self.route.nodes


def district(node):
    """The six public teaching-city districts, in generator order."""
    return int(node.x // 5000 + 3 * (node.y // 5000))


def duty_end(shifts, time):
    """End of the active continuous duty interval, including adjacent shifts."""
    end = None
    for shift in sorted(shifts, key=lambda s: s.start):
        if end is None:
            if shift.contains(time):
                end = shift.end
        elif shift.start <= end:
            end = max(end, shift.end)
        else:
            break
    return end


class TravelTimes:
    """Lazy shortest-path trees on one immutable directed cost graph."""

    def __init__(self, graph):
        self.graph = graph
        self.trees = {}

    def from_node(self, origin):
        if origin not in self.trees:
            times, queue = {origin: 0.0}, [(0.0, origin)]
            while queue:
                duration, node = heappop(queue)
                if duration != times[node]:
                    continue
                for edge in self.graph.neighbors(node):
                    travel = duration + edge.seconds
                    if travel < times.get(edge.target, inf):
                        times[edge.target] = travel
                        heappush(queue, (travel, edge.target))
            self.trees[origin] = times
        return self.trees[origin]

    def seconds(self, origin, destination):
        return self.from_node(origin).get(destination, inf)


def staging_medoids(nodes, times):
    """Select the fastest central road-network node in each supplied district."""
    areas = defaultdict(list)
    for node in nodes:
        areas[district(node)].append(node.id)
    result = []
    for _, ids in sorted(areas.items()):
        def rank(origin):
            reachable = [t for target in ids if isfinite(t := times.seconds(origin, target))]
            return len(ids) - len(reachable), sum(reachable) / len(reachable), origin
        result.append(min(ids, key=rank))
    return tuple(result)


class RelocationSession:
    """One day of masked relocation decisions. Only immutable views reach the policy."""

    def __init__(self, settings, choose, *, times=None, observer=None):
        self.settings = settings
        self.choose = choose
        self.times = times
        self.observer = observer
        self.last_arrival = {}
        self.counts = Counter()
        self.rejected = Counter()
        self.decision_seconds = 0.0

    def bind(self, graph, nodes, shifts):
        if self.times is None or self.times.graph is not graph:
            self.times = TravelTimes(graph)
        self.regions = {n.id: district(n) for n in nodes}
        self.roster = None if shifts is None else defaultdict(list)
        for shift in shifts or ():
            self.roster[shift.responder_id].append(shift)
        self.centers = {}
        for node in self.settings.staging:
            if node not in graph or node not in self.regions:
                raise ValueError(f"Unknown relocation staging node: {node}")
            self.centers.setdefault(self.regions[node], node)

    def options(self, snapshot, route_to):
        settings, time = self.settings, snapshot.time
        actions = {STAY: None}
        free = tuple(r for r in snapshot.responders if r.can_dispatch and r.location is not None)

        # A union of individually timely capabilities suffices for one pending call.
        for view in snapshot.incidents:
            if view.status != "pending":
                continue
            incident = view.incident
            reachable = set().union(*(r.capabilities for r in free
                if time + self.times.seconds(r.location, incident.location) <= incident.deadline))
            if incident.required_capabilities <= reachable:
                self.rejected["pending_emergency_tick"] += 1
                return actions

        protected = {}
        for center in self.centers.values() if settings.protected_profiles else ():
            counts = Counter(skill for r in free if self.times.seconds(r.location, center)
                             <= settings.protection_seconds for skill in r.capabilities)
            protected[center] = (counts, tuple(p for p in settings.protected_profiles
                                              if all(counts[skill] for skill in p)))

        for responder in snapshot.responders:
            rid, origin = responder.id, responder.location
            if responder.status != "available":
                self.rejected["busy"] += len(settings.staging)
                continue
            if not responder.on_duty or origin is None or origin not in self.regions:
                self.rejected["off_duty" if not responder.on_duty else "unknown_origin"] += len(settings.staging)
                continue
            if time < self.last_arrival.get(rid, -inf) + settings.cooldown:
                self.rejected["cooldown"] += len(settings.staging)
                continue
            end = inf if self.roster is None else duty_end(self.roster[rid], time)
            center = self.centers.get(self.regions[origin])
            origin_loss = False
            if center in protected and self.times.seconds(origin, center) <= settings.protection_seconds:
                counts, profiles = protected[center]
                origin_loss = any(any(counts[k] == 1 and k in responder.capabilities for k in p)
                                  for p in profiles)
            limit = min(time + settings.max_seconds, settings.horizon, end if end is not None else time)
            for destination in settings.staging:
                shortest = self.times.seconds(origin, destination)
                if destination == origin:
                    reason = "same_location"
                elif not isfinite(shortest):
                    reason = "unreachable"
                elif not shortest or shortest > settings.max_seconds:
                    reason = "trip_duration"
                elif end is None or time + shortest > end:
                    reason = "shift_end"
                elif time + shortest > settings.horizon:
                    reason = "horizon"
                elif origin_loss:
                    reason = "source_coverage"
                else:
                    route = route_to(origin, destination, limit)
                    if route is not None and 0 < route.seconds <= settings.max_seconds and time + route.seconds <= limit:
                        actions[rid, destination] = RelocationRecord(rid, time, route, time + route.seconds)
                        continue
                    reason = "route_cap"
                self.rejected[reason] += 1
        return actions

    def decide(self, snapshot, route_to, ongoing):
        started = perf_counter()
        actions = self.options(snapshot, route_to)
        action = self.choose(snapshot, MappingProxyType(actions), tuple(ongoing))
        if action not in actions:
            raise ValueError("Relocation policy selected an unavailable action")
        self.decision_seconds += perf_counter() - started
        self.counts["ticks"] += 1
        self.counts["genuine" if len(actions) > 1 else "forced_stay"] += 1
        self.counts["move_options"] += len(actions) - 1
        self.counts["stays" if action is STAY else "moves"] += 1
        return actions[action]
