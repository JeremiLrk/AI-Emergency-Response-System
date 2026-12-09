"""Discrete-event, deterministic execution of route estimates; no allocator/CSP.

A dispatcher receives only frozen views of revealed work and may propose an
immediate batch. The engine validates it independently and commits atomically.
All releases/completions/arrivals at a time are applied before a decision. New
zero-duration events are drained before deadline expiry at that same time.
"""
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from heapq import heappop, heappush
from itertools import count
from math import fsum, isfinite
from time import perf_counter

from .allocation import CspTeamAllocator, TeamAllocationResult, TeamDecisionScope
from .diagnostics import (DecisionEvidence, TeamReportCollector, explain_unhandled,
                          on_duty_skills, record_check)
from .graph import Graph
from .models import Scenario
from .relocation import RelocationRecord
from .search import ucs
from .simulation_models import (AssignmentRequest, AssignmentRecord, Candidate,
    DecisionSnapshot, IncidentView, ResponderView, SimulationEvent, SimulationResult,
    TeamCandidate, TeamMember)
from .team_generation import minimal_teams
from .traffic_routing import TrafficRouter


def _time(value, name):
    """Validate one absolute time/duration, preserving fractional seconds.

    Parameters: value is a number to check; name labels errors.
    Preconditions: none beyond normal numeric input; bool/type/range are checked.
    Postconditions: returns a finite nonnegative float, or raises ValueError.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric seconds")
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _add_time(start, duration):
    """Add modeled seconds, detecting overflow and unrepresentable positive advances.

    Parameters: start is current absolute time; duration is a nonnegative interval.
    Preconditions: both have passed _time; input precision is float precision.
    Postconditions: returns finite time >= start. A positive duration that cannot
        advance a large floating-point clock raises ValueError instead of acting zero.
    """
    try:
        result = fsum((start, duration))
    except OverflowError as error:
        raise ValueError("Simulation clock overflow") from error
    if not isfinite(result) or (duration > 0 and result <= start):
        raise ValueError("Simulation time advance is not representable")
    return result


def _check_route(graph, route, start, goal):
    """Check injected route endpoints and duration against the original graph."""
    if (not route.nodes or route.nodes[0] != start or route.nodes[-1] != goal
            or len(route.nodes) != len(route.roads)+1):
        raise ValueError("Planner returned invalid route endpoints/shape")
    seconds = 0.0
    for a, b, road_id in zip(route.nodes, route.nodes[1:], route.roads):
        edges = [e for e in graph.neighbors(a) if e.target == b and e.road_id == road_id]
        if len(edges) != 1:
            raise ValueError("Planner returned unknown/ambiguous directed edge")
        seconds += edges[0].seconds
    if not isfinite(seconds) or route.seconds != seconds:
        raise ValueError("Planner duration must equal original graph travel seconds")


class _CandidateRoutes:
    """Reuse fixed-graph routes within one decision, never across policy states."""

    def __init__(self, graph, now, strict, route_planner, *, prefer_on_time_routes=False,
                 uncapped_routes=None):
        self.graph = graph
        self.now = now
        self.strict = strict
        self.route_planner = route_planner
        self.prefer_on_time_routes = prefer_on_time_routes
        self.uncapped_routes = uncapped_routes
        self.shortest = {}
        self.traffic_routes = {}

    def _ucs(self, start, goal):
        key = (start, goal)
        if key not in self.shortest:
            self.shortest[key] = ucs(self.graph, start, goal)
        return self.shortest[key]

    def route_to(self, start, goal, deadline):
        if self.route_planner is None:
            return self._ucs(start, goal)

        if self.strict or (self.prefer_on_time_routes and self.now <= deadline):
            route = self._traffic_route(start, goal, max(0.0, deadline - self.now))
            if route is not None and _add_time(self.now, route.seconds) <= deadline:
                return route
            # Budget subtraction can round down. The absolute arrival check wins.
            shortest = self._ucs(start, goal)
            if self.strict or shortest is None or _add_time(self.now, shortest.seconds) <= deadline:
                return shortest
        return self._traffic_route(start, goal, None)

    def _traffic_route(self, start, goal, budget):
        if budget is None and self.uncapped_routes is not None:
            return self.uncapped_routes(start, goal)
        key = (start, goal, budget)
        # An injected callback may be stateful. Cache only the known built-in policy.
        cacheable = type(self.route_planner) is TrafficRouter
        if cacheable and key in self.traffic_routes:
            route = self.traffic_routes[key]
        else:
            route = _checked_traffic_route(self.graph, self.route_planner, start, goal, budget)
            if cacheable:
                self.traffic_routes[key] = route
        return route


def _checked_traffic_route(graph, planner, start, goal, budget):
    route = planner(graph, start, goal, max_seconds=budget)
    if route is not None:
        _check_route(graph, route, start, goal)
    return route


def build_team_candidates(snapshot, graph, *, route_planner=None, observer=None,
                          prefer_on_time_routes=False, on_time_candidates_only=False,
                          uncapped_routes=None) -> tuple[TeamCandidate, ...]:
    """Preview feasible teams from an immutable decision view and a fixed graph.

    Routes are reused within this preview. A custom route planner must treat the
    graph as read-only. The optional report observer sees existing checks only.
    This preview neither updates the snapshot nor dispatches.
    """
    now = snapshot.time
    timely_only = snapshot.strict_deadlines or on_time_candidates_only
    routes = _CandidateRoutes(graph, now, timely_only, route_planner,
                              prefer_on_time_routes=prefer_on_time_routes, uncapped_routes=uncapped_routes)
    responders = sorted((r for r in snapshot.responders if r.can_dispatch), key=lambda r: r.id)
    dispatchable_skills = set().union(*(responder.capabilities for responder in responders))
    relevant_by_requirements = {}
    duty_skills = None
    candidates = []
    pending = (view for view in snapshot.incidents
               if view.status == "pending" and view.incident.timestamp <= now)
    for view in sorted(pending, key=lambda view: view.incident.id):
        incident = view.incident
        if on_time_candidates_only and incident.deadline < now:
            if observer is not None:
                observer.record_barrier(incident.id, "no_on_time_team")
            continue
        required = incident.required_capabilities
        if not required <= dispatchable_skills:
            if observer is not None:
                if duty_skills is None:
                    duty_skills = on_duty_skills(snapshot.responders)
                observer.record_unavailable(incident, duty_skills)
            continue
        if required not in relevant_by_requirements:
            relevant_by_requirements[required] = tuple(
                (r, skills) for r in responders if (skills := r.capabilities & required))
        members = []
        if observer is not None:
            reachable, timely = set(), set()
        for responder, skills in relevant_by_requirements[required]:
            route = routes.route_to(responder.location, incident.location, incident.deadline)
            if route is None:
                continue
            arrival = _add_time(now, route.seconds)
            if observer is not None:
                reachable.update(skills)
                if arrival <= incident.deadline:
                    timely.update(skills)
            if timely_only and arrival > incident.deadline:
                continue
            members.append(TeamMember(responder.id, skills, route, arrival))
        if observer is not None:
            if not required <= reachable:
                observer.record_barrier(incident.id, "no_route")
            elif not required <= timely:
                observer.record_barrier(incident.id, "no_on_time_team")
        for team in minimal_teams(required, tuple(members)):
            arrival = max(member.arrival_time for member in team)
            completion = _add_time(arrival, incident.time_required)
            candidates.append(TeamCandidate(
                incident.id, team, now, arrival, arrival - incident.timestamp,
                completion, completion - now, arrival <= incident.deadline,
            ))
    return tuple(candidates)


@dataclass
class _ResponderState:
    """Private mutable state; never passed to a dispatcher.

    Parameters: view is an immutable current ResponderView; start is the supplied
        node assumed to be the completion position of an initially busy job.
    Preconditions: simulator constructs consistent state from validated input.
    Postconditions: engine can replace view without mutating earlier snapshots.
    """
    view: ResponderView
    start: str


@dataclass
class _ActiveTeam:
    """Committed member records and skills that have reached the scene."""

    records: tuple[AssignmentRecord, ...]
    arrived: set[str] = field(default_factory=set)
    skills_on_scene: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class RelocationResult(SimulationResult):
    """The original emergency result with optional relocation commitments."""

    relocations: tuple[RelocationRecord, ...] = ()


class _Simulator:
    """Private single-run controller; use simulate() as the public entry point.

    Parameters: see __init__ and simulate for scenario, graph and policy arguments.
    Preconditions: initialize once, then call run once; no callback gets this object.
    Postconditions: state transitions and commitments are recorded in isolated state.
    """

    def __init__(self, scenario, graph, dispatcher, strict_deadlines, decision_times,
                 route_planner=None, record_diagnostics=True, *, team_mode=False, reporting="report",
                 prefer_on_time_routes=False, on_time_candidates_only=False, episode_observer=None,
                 relocation=None):
        """Create isolated engine state and a private copy of the routing graph.

        Parameters:
            self: New engine receiver.
            scenario: Validated Scenario; future inputs stay inside this controller.
            graph: Fixed routing snapshot, possibly Bayesian-threshold filtered.
            dispatcher: Callable DecisionSnapshot -> iterable AssignmentRequest.
            strict_deadlines: bool; True forbids late dispatch and closes missed
                pending work, False leaves missed work eligible for later response.
            decision_times: Explicit optional wake-up times, unrelated to hidden input.
            record_diagnostics: Boolean enabling read-only decision evidence.
            route_planner: Optional callable(graph,start,goal,max_seconds=...);
                receives a strict arrival-duration budget, never future incidents.
        Preconditions: input IDs/field consistency follow load_scenario; duplicate
            entity IDs, graph coverage, time ranges and policy type are rechecked.
        Postconditions: initializes events at zero, releases, initial availability
            and explicit wake-ups; source inputs/graph are not changed.
        """
        policy = getattr(dispatcher, "solve", None) if team_mode else dispatcher
        if not isinstance(strict_deadlines, bool) or not callable(policy):
            raise ValueError("Expected bool strict_deadlines and callable dispatcher")
        if not isinstance(record_diagnostics, bool):
            raise ValueError("record_diagnostics must be bool")
        self.record_diagnostics = record_diagnostics
        self.histories = {}
        self.decision_index = 0
        self.dispatcher = dispatcher
        self.team_mode = team_mode
        self.prefer_on_time_routes = prefer_on_time_routes
        self.on_time_candidates_only = on_time_candidates_only
        self.episode_observer = episode_observer
        if relocation is not None and (not team_mode or not strict_deadlines):
            raise ValueError("Relocation requires strict team dispatch")
        self.relocation = relocation
        self.relocations = []
        self.active_relocations = {}
        if team_mode and reporting not in ("summary", "report"):
            raise ValueError("Team reporting must be 'summary' or 'report'")
        self.team_reports = TeamReportCollector(scenario, reporting) if team_mode else None
        self.shifts = scenario.shifts
        self.initial_busy = tuple((r.id, r.initial_ready_at) for r in scenario.responders
                                  if r.availability == "Busy")
        if route_planner is not None and not callable(route_planner):
            raise ValueError("route_planner must be callable or None")
        self.route_planner = route_planner
        self.strict = strict_deadlines
        self.now = 0.0
        self.serial = count()
        self.queue = []
        self.log = []
        self.assignments = []
        self.active_teams: dict[str, _ActiveTeam] = {}
        self.revealed = {}
        self.inputs = {i.id: i for i in scenario.incidents}
        if len(self.inputs) != len(scenario.incidents):
            raise ValueError("Duplicate incident IDs")
        if not team_mode and any(len(i.required_capabilities) != 1 for i in scenario.incidents):
            raise ValueError("Individual dispatch supports only single-skill incidents; use simulate_teams")
        self.shifts_by_responder = defaultdict(list)
        for shift in scenario.shifts or ():
            self.shifts_by_responder[shift.responder_id].append(shift)
        self.responders = {}
        nodes = {n.id for n in scenario.nodes}
        if len(nodes) != len(scenario.nodes) or any(n not in graph for n in nodes):
            raise ValueError("Routing graph must contain every unique scenario node")
        # Copy edges before the dispatcher can run: it receives neither graph nor Scenario.
        if (type(route_planner) is TrafficRouter and type(graph) is Graph
                and graph.frozen and graph.node_count == len(nodes)):
            self.graph = graph
        else:
            self.graph = Graph(nodes)
            for node in sorted(nodes):
                for edge in graph.neighbors(node):
                    if edge.target not in nodes:
                        raise ValueError("Routing edge endpoint outside scenario")
                    self.graph.add_edge(node, edge.target, edge.seconds, edge.road_id)
            if type(route_planner) is TrafficRouter:
                self.graph.freeze()
        # Uncapped routes have no clock input on this fixed graph with the built-in HMM router.
        # Capped routes and injected callbacks retain their existing per-decision behavior.
        self.uncapped_team_routes = None
        if prefer_on_time_routes and not on_time_candidates_only and type(route_planner) is TrafficRouter:
            self.uncapped_team_routes = lru_cache(maxsize=8192)(
                partial(_checked_traffic_route, self.graph, route_planner, budget=None))
        self._schedule(0, "start", None)
        if relocation is not None:
            relocation.bind(self.graph, scenario.nodes, scenario.shifts)
            for tick in range(0, relocation.settings.horizon, relocation.settings.interval):
                self._schedule(tick, "relocation_tick", None)
        for responder in scenario.responders:
            if responder.id in self.responders or responder.start_location not in nodes:
                raise ValueError("Invalid responder ID/location")
            ready = _time(responder.time_until_available, "initial availability")
            if responder.availability not in {"Available", "Busy"}:
                raise ValueError("Unknown initial availability")
            if responder.availability == "Available" and ready != 0:
                raise ValueError("Available responder has nonzero initial busy time")
            busy = responder.availability == "Busy"
            view = ResponderView(responder.id, responder.capabilities,
                "initially_busy" if busy else "available",
                None if busy else responder.start_location, ready, None,
                on_duty=scenario.shifts is None)
            self.responders[responder.id] = _ResponderState(view, responder.start_location)
            if busy:
                self._schedule(ready, "initial_available", responder.id)
            shifts = self.shifts_by_responder.get(responder.id, ())
            # A shared end/start of adjacent shifts is continuous duty.
            boundaries = {shift.start for shift in shifts} ^ {shift.end for shift in shifts}
            for time in sorted(boundaries):
                self._schedule(time, "shift_boundary", responder.id)
        for incident in scenario.incidents:
            if incident.location not in nodes:
                raise ValueError("Incident location outside scenario")
            self._schedule(_time(incident.timestamp, "release"), "release", incident.id)
            _time(incident.deadline, "deadline")
            _time(incident.time_required, "treatment duration")
        for time in decision_times:
            self._schedule(_time(time, "decision wake-up"), "wake", None)

    def _schedule(self, time, kind, entity):
        """Queue a stable timestamped event without revealing it to dispatchers.

        Parameters: self is engine; time is absolute seconds; kind identifies an
            engine event; entity is an input ID, AssignmentRecord or None.
        Preconditions: time is finite and >= current clock; checked here.
        Postconditions: one heap entry added; ties use a monotone insertion counter.
        """
        time = _time(time, "event time")
        if time < self.now:
            raise ValueError("Cannot schedule an event in the past")
        heappush(self.queue, (time, next(self.serial), kind, entity))

    def _event(self, kind, responder=None, incident=None, message=""):
        """Append a processed event to the audit log.

        Parameters: self is engine; kind is log category; responder/incident are
            affected IDs or None; message is descriptive text.
        Preconditions: current clock and state transition are already valid.
        Postconditions: one immutable log record added at current time.
        """
        self.log.append(SimulationEvent(self.now, kind, responder, incident, message))

    def _apply(self, kind, entity):
        """Apply one non-deadline event, potentially scheduling immediate successors.

        Parameters: self is engine; kind/entity come from the private queue.
        Preconditions: all earlier times processed; deadline events are handled
            separately after same-time dispatch/zero-duration closure.
        Postconditions: updates revealed/operational state, never source records;
            full skill coverage begins treatment; completion frees the team.
        """
        if kind in {"start", "wake"}:
            return
        if kind == "release":
            incident = self.inputs[entity]
            self.revealed[entity] = IncidentView(incident, "pending", "not_due")
            self._event("release", incident=entity)
            # A strictly past deadline is already missed; unlike equality, no
            # same-time zero-travel assignment can rescue it before dispatch.
            if incident.deadline < self.now:
                self._deadline(entity)
            else:
                self._schedule(incident.deadline, "deadline", entity)
        elif kind == "shift_boundary":
            state = self.responders[entity]
            on_duty = any(shift.contains(self.now) for shift in self.shifts_by_responder[entity])
            state.view = replace(state.view, on_duty=on_duty)
            self._event("shift_start" if on_duty else "shift_end", responder=entity)
        elif kind == "initial_available":
            state = self.responders[entity]
            state.view = replace(state.view, status="available", location=state.start)
            self._event("initial_available", responder=entity)
        elif kind == "arrival":
            self._member_arrived(entity)
        elif kind == "completion":
            self._complete_team(entity)
        elif kind == "relocation_arrival":
            move = self.active_relocations.pop(entity)
            state = self.responders[entity]
            state.view = replace(state.view, status="available", location=move.route.nodes[-1])
            self.relocation.last_arrival[entity] = self.now
            self._event("relocation_arrival", entity, message=move.route.nodes[-1])
        else:
            raise ValueError(f"Unknown internal event: {kind}")

    def _member_arrived(self, record):
        incident_id = record.incident_id
        team = self.active_teams[incident_id]
        view = self.revealed[incident_id]
        state = self.responders[record.responder_id]
        if state.view.status != "travelling" or state.view.incident_id != incident_id:
            raise RuntimeError("Unexpected team member arrival")
        state.view = replace(state.view, status="waiting", location=view.incident.location)
        team.arrived.add(record.responder_id)
        team.skills_on_scene.update(state.view.capabilities)
        self._event("arrival", record.responder_id, incident_id)
        if not view.incident.required_capabilities <= team.skills_on_scene:
            self.revealed[incident_id] = replace(view, status="waiting_for_team")
            return
        if len(team.arrived) != len(team.records):
            raise RuntimeError("Committed team reached coverage before all its required members arrived")
        completion = _add_time(self.now, view.incident.time_required)
        for assignment in team.records:
            member = self.responders[assignment.responder_id]
            member.view = replace(member.view, status="treating")
        on_time = self.now <= view.incident.deadline
        self.revealed[incident_id] = replace(view, status="treating",
            deadline_result="met" if on_time else "missed", arrival_time=self.now)
        if self.team_mode:
            self._event("treatment_start", view.responder_id, incident_id)
        self._schedule(completion, "completion", incident_id)

    def _complete_team(self, incident_id):
        team = self.active_teams.pop(incident_id)
        view = self.revealed[incident_id]
        self.revealed[incident_id] = replace(view, status="completed", completion_time=self.now)
        for record in team.records:
            state = self.responders[record.responder_id]
            state.view = replace(state.view, status="available", incident_id=None,
                                 available_at=self.now)
        self._event("completion", view.responder_id, incident_id)
        if self.episode_observer is not None:
            self.episode_observer.completed(view.incident.priority, view.deadline_result == "met")
        if self.relocation is not None and self.relocation.observer is not None:
            self.relocation.observer.completed(view.incident.priority, view.deadline_result == "met", team.records)

    def _relocate(self):
        routes = _CandidateRoutes(self.graph, self.now, True, self.route_planner)
        move = self.relocation.decide(self._snapshot(), routes.route_to, self.active_relocations.values())
        if move is None:
            return False
        state = self.responders[move.responder_id]
        _check_route(self.graph, move.route, state.view.location, move.route.nodes[-1])
        arrival = _add_time(self.now, move.route.seconds)
        if arrival != move.arrival_time or not state.view.can_dispatch:
            raise RuntimeError("Relocation option changed before commitment")
        state.view = replace(state.view, status="relocating", location=None, available_at=arrival)
        self.active_relocations[move.responder_id] = move
        self.relocations.append(move)
        self._event("relocation_departure", move.responder_id, message=move.route.nodes[-1])
        self._schedule(arrival, "relocation_arrival", move.responder_id)
        if self.relocation.observer is not None:
            self.relocation.observer.departed(move)
        return True

    def _snapshot(self, checks=None):
        """Build an immutable current-time decision view and immediate UCS candidates.

        Parameters: self is initialized engine with all due state changes applied;
            checks is an optional list collecting existing eligibility results.
        Preconditions: source graph fixed; only revealed pending work is considered.
        Postconditions: returns no future incidents, event queue or engine reference.
            Candidates obey capabilities, availability, connectivity and selected
            deadline policy. Does not alter state or reserve a busy responder.
        """
        candidates = []
        responders = tuple(self.responders[key].view for key in sorted(self.responders))
        incidents = tuple(self.revealed[key] for key in sorted(self.revealed))
        if self.team_mode:
            return DecisionSnapshot(self.now, responders, incidents, (), self.strict)
        pending = tuple(view.incident for view in incidents if view.status == "pending")
        routes = _CandidateRoutes(self.graph, self.now, self.strict, self.route_planner)
        for responder in responders:
            for incident in pending:
                if not incident.required_capabilities <= responder.capabilities:
                    record_check(checks, responder, incident, "lacks_capability")
                    continue
                if not responder.can_dispatch:
                    reason = "busy" if responder.on_duty else "off_duty"
                    record_check(checks, responder, incident, reason)
                    continue
                route = routes.route_to(responder.location, incident.location, incident.deadline)
                if route is None:
                    record_check(checks, responder, incident, "no_route", route_exists=False)
                    continue
                arrival = _add_time(self.now, route.seconds)
                on_time = arrival <= incident.deadline
                if self.strict and not on_time:
                    record_check(checks, responder, incident, "late", route_exists=True,
                                 arrival_time=arrival, on_time=False)
                    continue
                record_check(checks, responder, incident, "eligible", route_exists=True,
                             arrival_time=arrival, on_time=on_time, eligible=True)
                completion = _add_time(arrival, incident.time_required)
                candidates.append(Candidate(responder.id, incident.id, route, arrival, completion, on_time))
        return DecisionSnapshot(self.now, responders, incidents, tuple(candidates), self.strict)

    def _dispatch(self, snapshot):
        """Validate a proposed batch completely before committing any assignment.

        Parameters: self is engine; snapshot is the current frozen decision state.
        Preconditions: dispatcher returns iterable AssignmentRequest, or raises.
        Postconditions: all valid requests commit at current time with frozen routes,
            travel state and arrival events. Invalid batches raise ValueError before
            any dispatch in that batch; earlier processed events are not rolled back.
        """
        if self.team_mode:
            self._dispatch_teams(snapshot)
            return
        requests = tuple(self.dispatcher(snapshot))
        eligible = {(c.responder_id, c.incident_id): c for c in snapshot.candidates}
        chosen = []
        for request in requests:
            if not isinstance(request, AssignmentRequest):
                raise ValueError("Dispatcher must return AssignmentRequest objects")
            if any(not isinstance(value, str) or not value for value in
                   (request.responder_id, request.incident_id)):
                raise ValueError("Dispatch IDs must be nonempty strings")
            key = (request.responder_id, request.incident_id)
            if key not in eligible:
                raise ValueError(f"Ineligible dispatch at time {self.now}: {key}")
            candidate = eligible[key]
            incident = self.revealed[candidate.incident_id].incident
            member = TeamMember(candidate.responder_id, incident.required_capabilities,
                                candidate.route, candidate.arrival_time)
            chosen.append(TeamCandidate(
                incident.id, (member,), self.now, candidate.arrival_time,
                candidate.arrival_time - incident.timestamp, candidate.completion_time,
                candidate.completion_time - self.now, candidate.on_time,
            ))
        self._commit_teams(self._stage_teams(chosen))

    def _dispatch_teams(self, snapshot):
        observer = self.team_reports
        if not any(view.status == "pending" for view in snapshot.incidents):
            return
        if not any(r.can_dispatch for r in snapshot.responders):
            observer.record_skipped(snapshot.incidents, snapshot.responders)
            return
        started = perf_counter()
        candidates = build_team_candidates(snapshot, self.graph, route_planner=self.route_planner,
                                           observer=observer if observer.detailed else None,
                                           prefer_on_time_routes=self.prefer_on_time_routes,
                                           on_time_candidates_only=self.on_time_candidates_only,
                                           uncapped_routes=self.uncapped_team_routes)
        observer.record_candidates(perf_counter() - started)
        if not candidates:
            return
        scope = TeamDecisionScope(retain_diagnostics=observer.detailed)
        try:
            result = self.dispatcher.solve(snapshot, candidates, decision_scope=scope)
            if not isinstance(result, TeamAllocationResult) or result.decision_scope is not scope:
                raise ValueError("Team allocation result is outside the current decision scope")
            scope.require_active()
            eligible = {self._team_key(team): team for team in candidates}
            chosen = []
            for selection in result.selected:
                key = self._team_key(selection)
                if key not in eligible or selection != eligible[key]:
                    raise ValueError(f"Ineligible team dispatch at time {self.now}: {key}")
                chosen.append(eligible[key])
            staged = self._stage_teams(chosen)
        finally:
            # Nothing prepared in this decision can be solved after state changes.
            scope.close()
        self._commit_teams(staged)
        observer.record_allocation(candidates, chosen, result.diagnostic,
                                   portfolio_diagnostic=result.portfolio_diagnostic)

    @staticmethod
    def _team_key(team):
        if not isinstance(team, TeamCandidate) or any(not isinstance(member, TeamMember) for member in team.members):
            raise ValueError("Team allocator must select complete TeamCandidate records")
        return team.incident_id, tuple(member.responder_id for member in team.members)

    def _stage_teams(self, chosen):
        """Check the complete batch before changing responders, incidents or the heap."""
        staged = []
        used_responders, used_incidents = set(), set()
        for team in chosen:
            incident_id = team.incident_id
            if incident_id in used_incidents:
                raise ValueError("Dispatch batch repeats a responder or incident")
            used_incidents.add(incident_id)
            if self.revealed[incident_id].status != "pending" or team.departure_time != self.now:
                raise ValueError("Team dispatch requires a current pending incident")
            records = []
            for member in team.members:
                responder_id = member.responder_id
                if responder_id in used_responders:
                    raise ValueError("Dispatch batch repeats a responder or incident")
                used_responders.add(responder_id)
                responder = self.responders[responder_id].view
                if (not responder.can_dispatch or responder.available_at > self.now
                        or responder.location != member.route.nodes[0]):
                    raise ValueError("Team member is no longer eligible for dispatch")
                records.append(AssignmentRecord(responder_id, incident_id, self.now,
                    member.route, member.arrival_time, team.completion_time))
            staged.append(_ActiveTeam(tuple(records)))
        return staged

    def _commit_teams(self, staged):
        """Commit a fully validated batch; both dispatch modes use this path."""
        for team in staged:
            incident_id = team.records[0].incident_id
            member_ids = tuple(record.responder_id for record in team.records)
            self.active_teams[incident_id] = team
            self.assignments.extend(team.records)
            self.revealed[incident_id] = replace(self.revealed[incident_id],
                status="travelling", responder_id=member_ids[0] if len(member_ids) == 1 else None,
                responder_ids=member_ids)
            for record in team.records:
                state = self.responders[record.responder_id]
                state.view = replace(state.view, status="travelling", location=None,
                                     incident_id=incident_id, available_at=record.completion_time)
                self._event("dispatch", record.responder_id, incident_id)
                self._schedule(record.arrival_time, "arrival", record)

    def _deadline(self, incident_id):
        """Record a deadline miss independently, optionally closing pending work.

        Parameters: self is engine; incident_id identifies a revealed due incident.
        Preconditions: same-time arrivals and zero-duration dispatches have settled,
            or the deadline strictly precedes a just-revealed incident's release.
        Postconditions: no-arrival incidents become missed; strict pending ones
            close_unassigned. Late-enabled pending/travelling work remains active.
            Met incidents continue treatment without expiry or extra log events.
        """
        view = self.revealed[incident_id]
        if view.arrival_time is not None:
            return
        self.revealed[incident_id] = replace(view, deadline_result="missed")
        self._event("deadline_missed", incident=incident_id)
        if self.strict and view.status == "pending":
            self._close(incident_id, "strict_deadline_unassigned")

    def _close(self, incident_id, reason):
        """Close unassigned work without overwriting its deadline result.

        Parameters: self is engine; incident_id is pending; reason explains policy.
        Preconditions: pending status established by caller; no active job is closed.
        Postconditions: status becomes closed_unassigned; deadline_result is retained.
        """
        self.revealed[incident_id] = replace(self.revealed[incident_id],
            status="closed_unassigned", unassigned_reason=reason)
        self._event("closed_unassigned", incident=incident_id, message=reason)

    def run(self):
        """Drain event batches with same-time causal closure, then return final views.

        Parameters: self is initialized, not previously run engine.
        Preconditions: dispatcher must return promptly and not depend on hidden input.
        Postconditions: returns SimulationResult. Every source incident was revealed;
            all committed travel/treatment finishes. Pending allow-late work closes
            only when no events remain. Empty decisions never cause a busy loop.
        """
        started = perf_counter() if self.team_reports is not None else None
        while self.queue:
            # Completed/met incidents' obsolete deadline events do not extend horizon.
            time, _, kind, entity = self.queue[0]
            if kind == "deadline" and self.revealed[entity].deadline_result != "not_due":
                heappop(self.queue)
                continue
            previous_time = self.now
            self.now = time
            deadlines = set()
            relocation_due = operational = False
            while True:
                # This loop also drains arrival->completion chains of zero duration.
                shift_only = True
                had_operational_event = False
                while self.queue and self.queue[0][0] == self.now:
                    _, _, kind, entity = heappop(self.queue)
                    # A relocation tick alone must never retry emergency allocation.
                    if kind == "relocation_tick":
                        relocation_due = True
                        continue
                    if (not operational and kind == "deadline"
                            and self.revealed[entity].deadline_result != "not_due"):
                        continue  # Preserve the original leading obsolete-deadline skip.
                    had_operational_event = operational = True
                    shift_only = shift_only and kind == "shift_boundary"
                    if kind == "deadline":
                        deadlines.add(entity)
                    else:
                        self._apply(kind, entity)
                if not had_operational_event:
                    break
                # Boundaries still update duty and the event log when we skip a decision.
                if shift_only and (
                    not any(view.status == "pending" for view in self.revealed.values())
                    or not any(state.view.can_dispatch for state in self.responders.values())
                ):
                    if self.team_reports is not None:
                        self.team_reports.record_skipped(
                            self.revealed.values(), (state.view for state in self.responders.values()))
                    break
                checks = [] if self.record_diagnostics else None
                snapshot = self._snapshot(checks)
                before = len(self.assignments)
                solver_records = getattr(self.dispatcher, "diagnostics", ())
                solver_before = len(solver_records)
                self._dispatch(snapshot)
                if self.record_diagnostics:
                    # Observe only this committed batch, including repeated decisions
                    # at one timestamp. Never call the dispatcher or router again.
                    solver_records = getattr(self.dispatcher, "diagnostics", ())
                    solver = solver_records[-1] if len(solver_records) > solver_before else None
                    selected = tuple((a.responder_id, a.incident_id)
                                     for a in self.assignments[before:])
                    by_incident = {}
                    for check in checks:
                        by_incident.setdefault(check.incident_id, []).append(check)
                    for view in snapshot.incidents:
                        if view.status == "pending":
                            self.histories.setdefault(view.incident.id, []).append(DecisionEvidence(
                                self.decision_index, snapshot.time, view.incident.deadline,
                                tuple(by_incident.get(view.incident.id, ())), selected,
                                getattr(solver, "status", None),
                                getattr(solver, "lexicographic_optimal", None)))
                    self.decision_index += 1
                if not self.queue or self.queue[0][0] != self.now:
                    break
                # A same-time dispatch requires real state progress: each job commits
                # once, so finite incidents imply this closure loop terminates.
            for incident_id in sorted(deadlines):
                if self.revealed[incident_id].deadline_result == "not_due":
                    self._deadline(incident_id)
            if relocation_due and not self._relocate() and not operational:
                # A pure stay tick is not an operational event or a new finish time.
                self.now = previous_time
        for incident_id, view in tuple(self.revealed.items()):
            if view.status == "pending":
                self._close(incident_id, "no_more_events_unassigned")
        if self.episode_observer is not None:
            self.episode_observer.finish()
        extra = {}
        result_type = SimulationResult
        if self.relocation is not None:
            if self.relocation.observer is not None:
                self.relocation.observer.finish()
            result_type = RelocationResult
            extra["relocations"] = tuple(self.relocations)
        final = self._snapshot()
        return result_type(self.now, self.strict, tuple(self.assignments),
            final.responders, final.incidents, tuple(self.log),
            explain_unhandled(final.incidents, self.histories) if self.record_diagnostics else (),
            shifts=self.shifts, initial_busy=self.initial_busy,
            team_report=self.team_reports.finish(final.incidents, perf_counter() - started)
            if self.team_reports is not None else None, **extra)


def simulate(scenario: Scenario, graph: Graph, dispatcher, *, strict_deadlines=True,
             decision_times=(), route_planner=None, record_diagnostics=True):
    """Execute scripted/callback dispatches using deterministic route estimates.

    Parameters:
        scenario: Validated Scenario; original records remain unchanged.
        graph: Fixed routing snapshot, from baseline or Bayesian policy. Copied
            privately; its finite nonnegative costs become modeled travel durations.
        dispatcher: Callable taking only DecisionSnapshot and returning an iterable
            of AssignmentRequest. No CSP/greedy optimization is supplied here.
        strict_deadlines: True baseline rejects predicted late arrival and closes
            pending missed work. False permits late candidates and later responses;
            all arrivals still receive independent met/missed results.
        record_diagnostics: True records existing checks and committed batches for
            unhandled explanations; False disables this observer for comparisons.
            No extra routes or allocations are computed in either mode.
        decision_times: Optional explicit nonnegative wake-ups for scripted tests;
            releases, arrivals, completions, deadlines and useful shift boundaries
            trigger decisions automatically.
        route_planner: Optional independent routing callable; None preserves UCS.
            Strict mode caps selected travel at the remaining arrival budget.
            Returned durations are checked against graph costs; historical exposure
            is never used for arrivals, completion times or responder availability.

    Preconditions:
        Scenario validated, callback finite/prompt, no concurrent input mutation.
        No preemption/rerouting is supported. Float times are not fuzzily grouped;
        equality is exact and no tolerance admits early releases/late deadlines.

    Postconditions:
        Returns an immutable final result/log after all relevant queued work and
        explicit wake-ups. Source inputs/graph unchanged. Snapshot API never passes
        unreleased incidents to dispatchers. Deadline outcome is separate from work
        status. No actual road-failure model or guaranteed arrival is claimed.

    Raises:
        ValueError: Invalid policy/time/dispatch batch or unrepresentable time advance.
        Dispatcher exceptions propagate; an invalid run is not returned as success.
    """
    return _Simulator(scenario, graph, dispatcher, strict_deadlines, decision_times, route_planner, record_diagnostics).run()


def simulate_teams(scenario: Scenario, graph: Graph, allocator=None, *, strict_deadlines=True,
                   decision_times=(), route_planner=None, reporting="report",
                   prefer_on_time_routes=False, on_time_candidates_only=False,
                   episode_observer=None, relocation=None) -> SimulationResult:
    """Run team execution directly, without CLI activation or team-plan replay.

    The default allocator uses a fixed CP-SAT deterministic work allowance per
    decision. Summary mode keeps counters and discards team evidence and solver
    phase histories. Both modes use the same policy-facing snapshots.
    The optional deadline-aware preference avoids a late HMM detour when a
    timely route exists. Ordinary allow-late runs keep their original routing.
    """
    if allocator is None:
        allocator = CspTeamAllocator(deterministic_work_limit=1.0)
    return _Simulator(scenario, graph, allocator, strict_deadlines, decision_times,
                      route_planner, False, team_mode=True, reporting=reporting,
                      prefer_on_time_routes=prefer_on_time_routes,
                      on_time_candidates_only=on_time_candidates_only,
                      episode_observer=episode_observer, relocation=relocation).run()
