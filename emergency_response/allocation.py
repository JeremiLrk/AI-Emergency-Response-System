"""Online Boolean assignment optimization, following the course CSP formulation.

One Boolean per eligible incident-team option, including singleton teams;
at most one selected option per responder and incident.
Objectives: lexicographic priority counts; optional on-time counts in late mode;
then minimum predicted response milliseconds. No deadline ranks, lookahead,
reservations, multi-job scheduling, routing choices or treatment-time objective.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field, replace
from math import ceil, fsum, isfinite
from time import monotonic, perf_counter

from .search import Route
from .simulation_models import AssignmentRequest, DecisionSnapshot, TeamCandidate, TeamMember

PRIORITY_ORDER = ("Critical", "High", "Medium", "Low")


class AllocationError(RuntimeError):
    """An invalid model or unexpected infeasibility; never disguise this as no work.

    Parameters: standard RuntimeError message explaining the solver failure.
    Preconditions: raised for MODEL_INVALID/INFEASIBLE or an unexpected status.
    Postconditions: simulation aborts visibly instead of returning a successful run.
    """


@dataclass(frozen=True)
class SolvePhase:
    """One attempted objective level's solver diagnostics.

    Parameters:
        name: coverage/on_time priority level or response_milliseconds.
        status: CP-SAT status string or BUDGET_EXHAUSTED before a solve.
        objective_value: Exact integer achieved by the selected variables, or None.
        best_bound: Solver bound if a feasible solution exists, otherwise None.
        wall_seconds: Solver-reported wall time, zero when no solve was attempted.
        deterministic_work: Actual time reported by this solver, in deterministic units.
        requested_work: Deterministic allowance passed to this solve, when configured.
    Preconditions: constructed by CspDispatcher; direct construction not validated.
    Postconditions: frozen audit record; FEASIBLE is not a proof of optimality.
    """
    name: str
    status: str
    objective_value: int | None
    best_bound: float | None
    wall_seconds: float
    deterministic_work: float = 0.0
    requested_work: float | None = None

    @property
    def work_overrun(self) -> float:
        if self.requested_work is None:
            return 0.0
        return max(0.0, self.deterministic_work - self.requested_work)


@dataclass(frozen=True)
class AllocationDiagnostic:
    """Outcome of one current-snapshot allocation call.

    Parameters:
        time: Current simulation seconds, not solver elapsed time.
        candidate_count: Number of eligible assignment variables.
        phases: Attempted objective levels in order.
        status: Last solve status, NO_CANDIDATES or BUDGET_EXHAUSTED.
        lexicographic_optimal: True only when every relevant level was proven optimal.
        assigned_count: Number of distinct incidents selected.
        fallback_reason: None, valid earlier incumbent retained, or no incumbent.
        model_build_seconds: Model construction and validation, excluding input preparation.
        unattempted_phases: Objective phases skipped after an earlier interruption.
    Preconditions: recorded after each normal allocator return or solver model error.
    Postconditions: no hidden future data; caller can distinguish timeout from no work.
    """
    time: float
    candidate_count: int
    phases: tuple[SolvePhase, ...]
    status: str
    lexicographic_optimal: bool
    assigned_count: int
    fallback_reason: str | None
    model_build_seconds: float = 0.0
    unattempted_phases: tuple[str, ...] = ()

    @property
    def solver_seconds(self) -> float:
        """Sum CP-SAT wall times across attempted phases."""
        return fsum(phase.wall_seconds for phase in self.phases)


@dataclass(frozen=True)
class TeamAllocationResult:
    """Selected whole teams and the solver evidence for this batch."""

    selected: tuple[TeamCandidate, ...]
    diagnostic: AllocationDiagnostic
    decision_scope: TeamDecisionScope | None = field(default=None, compare=False, repr=False)
    portfolio_diagnostic: AllocationDiagnostic | None = None  # Includes alternatives that were evaluated and declined.


class TeamDecisionScope:
    """One live decision's authority to solve and commit, independent of clock time."""

    def __init__(self, *, retain_diagnostics=True):
        self._active = True
        self.retain_diagnostics = retain_diagnostics

    def require_active(self):
        if not self._active:
            raise ValueError("Team decision scope has expired")

    def close(self):
        self._active = False


@dataclass(frozen=True)
class _AllocationOption:
    """Model inputs shared by legacy singleton and team callers."""

    incident_id: str
    responder_ids: tuple[str, ...]
    on_time: bool
    response_time: float


@dataclass(frozen=True)
class _PreparedAllocation:
    time: float
    strict_deadlines: bool
    responder_ids: tuple[str, ...]
    pending_priorities: tuple[tuple[str, str], ...]
    options: tuple[_AllocationOption, ...]


class AllocationMemo:
    """Bounded, process-local memo for deterministic CP-SAT results."""

    def __init__(self):
        self.phases = _ResultCache()
        self.problems = _ResultCache()

    def clear(self):
        self.phases.clear()
        self.problems.clear()


class _ResultCache:
    def __init__(self):
        self._entries = OrderedDict()

    def get(self, key):
        result = self._entries.get(key)
        if result is not None:
            self._entries.move_to_end(key)
        return result

    def store(self, key, result):
        self._entries[key] = result
        if len(self._entries) > 4096:
            self._entries.popitem(last=False)

    def clear(self):
        self._entries.clear()


@dataclass(frozen=True)
class PreparedTeamAllocation:
    """Validated immutable candidates that can be solved again without revalidation."""

    teams: tuple[TeamCandidate, ...]
    _problem: _PreparedAllocation
    _decision_scope: TeamDecisionScope | None = field(default=None, compare=False, repr=False)
    _snapshot: DecisionSnapshot | None = field(default=None, compare=False, repr=False)


def _snapshot_entities(snapshot):
    if not isinstance(snapshot, DecisionSnapshot) or not isinstance(snapshot.strict_deadlines, bool):
        raise ValueError("Expected a simulation DecisionSnapshot with bool policy")
    if not _valid_seconds(snapshot.time):
        raise ValueError("Invalid current simulation time")
    responders = {r.id: r for r in snapshot.responders}
    incidents = {v.incident.id: v for v in snapshot.incidents}
    if len(responders) != len(snapshot.responders) or len(incidents) != len(snapshot.incidents):
        raise ValueError("Duplicate snapshot entity IDs")
    for view in snapshot.incidents:
        if not _valid_seconds(view.incident.timestamp):
            raise ValueError("Invalid incident release time")
        if view.incident.timestamp > snapshot.time:
            raise ValueError("Snapshot exposes an unreleased incident")
        if view.incident.priority not in PRIORITY_ORDER:
            raise ValueError("Unknown incident priority")
    return responders, incidents


def _valid_seconds(value):
    try:
        return (not isinstance(value, bool) and isinstance(value, (int, float))
                and isfinite(value) and value >= 0)
    except OverflowError:
        return False


def _prepare_problem(snapshot, options):
    return _PreparedAllocation(
        snapshot.time, snapshot.strict_deadlines, tuple(r.id for r in snapshot.responders),
        tuple(sorted((v.incident.id, v.incident.priority) for v in snapshot.incidents
                     if v.status == "pending")),
        tuple(options),
    )


def validate_snapshot(snapshot):
    """Validate allocator-facing facts without reading Scenario or external inputs.

    Parameters: snapshot is a DecisionSnapshot from the event controller.
    Preconditions: records have their documented types; original graph/incident
        stream are intentionally unavailable. Statistical road estimates are trusted.
    Postconditions: returns None if IDs, revealed timestamps and candidates are
        consistent. ValueError on duplicates, future exposure, ineligible pairs or
        inconsistent estimated times. Does not mutate input or regenerate routes.
    """
    responders, incidents = _snapshot_entities(snapshot)
    seen = set()
    for candidate in snapshot.candidates:
        key = candidate.responder_id, candidate.incident_id
        if key in seen:
            raise ValueError("Duplicate assignment candidate")
        seen.add(key)
        if key[0] not in responders or key[1] not in incidents:
            raise ValueError("Candidate references unknown current entity")
        r, view = responders[key[0]], incidents[key[1]]
        i = view.incident
        if (not r.can_dispatch or r.available_at > snapshot.time
                or view.status != "pending" or not i.required_capabilities <= r.capabilities):
            raise ValueError("Candidate violates duty/availability/status/capability")
        route = candidate.route
        if (not route.nodes or route.nodes[0] != r.location or route.nodes[-1] != i.location
                or len(route.roads) != len(route.nodes)-1):
            raise ValueError("Candidate route endpoints/shape are inconsistent")
        times = (route.seconds, candidate.arrival_time, candidate.completion_time)
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not isfinite(v) or v < 0 for v in times):
            raise ValueError("Candidate contains invalid modeled times")
        if (candidate.arrival_time != fsum((snapshot.time, route.seconds))
                or candidate.completion_time != fsum((candidate.arrival_time, i.time_required))):
            raise ValueError("Candidate modeled times are inconsistent")
        on_time = candidate.arrival_time <= i.deadline
        if not isinstance(candidate.on_time, bool) or candidate.on_time != on_time:
            raise ValueError("Candidate on_time flag is inconsistent")
        if snapshot.strict_deadlines and not on_time:
            raise ValueError("Late candidate in a strict-deadline snapshot")


def _validate_team(snapshot, responders, incidents, team):
    """Check allocator-visible facts without rerunning routing or reading the graph."""
    if (not isinstance(team, TeamCandidate) or not isinstance(team.incident_id, str)
            or team.incident_id not in incidents):
        raise ValueError("Team candidate references an unknown incident")
    view = incidents[team.incident_id]
    incident = view.incident
    if view.status != "pending":
        raise ValueError("Team candidate requires a released pending incident")
    times = (team.departure_time, team.arrival_time, team.response_time,
             team.completion_time, team.occupation_time, incident.deadline, incident.time_required)
    if not all(_valid_seconds(value) for value in times) or team.departure_time != snapshot.time:
        raise ValueError("Team candidate contains invalid modeled times")
    if not isinstance(team.members, tuple) or not team.members:
        raise ValueError("Team candidate needs a nonempty immutable member tuple")
    required = incident.required_capabilities
    seen = set()
    contributors = defaultdict(int)
    for member in team.members:
        if (not isinstance(member, TeamMember) or not isinstance(member.responder_id, str)
                or member.responder_id not in responders):
            raise ValueError("Team candidate references an unknown responder")
        if member.responder_id in seen:
            raise ValueError("Team candidate repeats a responder")
        seen.add(member.responder_id)
        responder = responders[member.responder_id]
        if not responder.can_dispatch or not _valid_seconds(responder.available_at) or responder.available_at > snapshot.time:
            raise ValueError("Team candidate violates duty or availability")
        skills = responder.capabilities & required
        if not skills or not isinstance(member.skills, frozenset) or member.skills != skills:
            raise ValueError("Team member skill contribution is inconsistent")
        for skill in skills:
            contributors[skill] += 1
        route = member.route
        if (not isinstance(route, Route) or not isinstance(route.nodes, tuple)
                or not isinstance(route.roads, tuple) or not route.nodes
                or route.nodes[0] != responder.location or route.nodes[-1] != incident.location
                or len(route.roads) != len(route.nodes) - 1):
            raise ValueError("Team member route endpoints/shape are inconsistent")
        if not _valid_seconds(route.seconds) or not _valid_seconds(member.arrival_time):
            raise ValueError("Team member contains invalid modeled times")
        if member.arrival_time != _team_time_sum(snapshot.time, route.seconds):
            raise ValueError("Team member arrival time is inconsistent")
    if contributors.keys() != required:
        raise ValueError("Team candidate does not cover every required skill")
    if any(not any(contributors[skill] == 1 for skill in member.skills) for member in team.members):
        raise ValueError("Team candidate is not inclusion-minimal")
    arrival = max(member.arrival_time for member in team.members)
    completion = _team_time_sum(arrival, incident.time_required)
    if (team.arrival_time, team.response_time, team.completion_time, team.occupation_time) != (
            arrival, arrival - incident.timestamp, completion, completion - snapshot.time):
        raise ValueError("Team candidate modeled times are inconsistent")
    on_time = arrival <= incident.deadline
    if not isinstance(team.on_time, bool) or team.on_time != on_time:
        raise ValueError("Team candidate on_time flag is inconsistent")
    if snapshot.strict_deadlines and not on_time:
        raise ValueError("Late team candidate in a strict-deadline snapshot")
    return replace(team, members=tuple(sorted(team.members, key=lambda member: member.responder_id)))


def _team_time_sum(start, duration):
    try:
        end = fsum((start, duration))
    except OverflowError as error:
        raise ValueError("Team time advance is not representable") from error
    if not _valid_seconds(end) or (duration > 0 and end <= start):
        raise ValueError("Team time advance is not representable")
    return end


class _CspAllocator:
    """Shared OR-Tools model and phase runner for singleton and team options.

    Parameters: see __init__ for budget/response precision settings.
    Preconditions: receives only prepared current options; each solve builds a fresh model.
    Postconditions: returns selected option indices and a phase-by-phase diagnostic.
    """

    def __init__(self, *, time_limit_seconds=2.0, response_scale=1000,
                 deterministic_work_limit=None, memo=None):
        """Configure a shared wall-time budget per snapshot and integer precision.

        Parameters:
            self: New dispatcher instance.
            time_limit_seconds: Finite nonnegative budget across model building and
                all objective phases. Zero intentionally returns no incumbent.
            response_scale: Positive integer response-cost units per second;
                default 1000 uses ceil(response_seconds*1000). Execution stays float.
            deterministic_work_limit: Optional nonnegative solver work budget shared
                across phases instead of a wall-clock cutoff. Wall time is still measured.
        Preconditions: settings checked; OR-Tools must be installed in this interpreter.
        Postconditions: empty diagnostics, fixed single-worker/seed solver settings.
            No file access, Scenario reference or incident lookahead is introduced.
        """
        if (isinstance(time_limit_seconds, bool) or not isinstance(time_limit_seconds, (int, float))
                or not isfinite(time_limit_seconds) or time_limit_seconds < 0):
            raise ValueError("Solver time limit must be finite nonnegative seconds")
        if isinstance(response_scale, bool) or not isinstance(response_scale, int) or response_scale < 1:
            raise ValueError("response_scale must be a positive integer")
        if deterministic_work_limit is not None and not _valid_seconds(deterministic_work_limit):
            raise ValueError("Deterministic work limit must be finite nonnegative")
        try:
            from ortools.sat.python import cp_model
        except ImportError as error:
            raise AllocationError("OR-Tools missing: install requirements.txt in your active environment") from error
        self.cp = cp_model
        self.time_limit_seconds = float(time_limit_seconds)
        self.response_scale = response_scale
        self.deterministic_work_limit = deterministic_work_limit
        self._memo = memo
        self.diagnostics = []

    def _solve_phase(self, model, remaining):
        """Solve one objective with the remaining shared budget.

        Parameters: self is dispatcher; model is current CpModel; remaining is
            strictly positive wall seconds. Called only with a validated model.
        Preconditions: remaining > 0; prior objective bounds are already fixed.
        Postconditions: returns (solver,status). No values may be read by the caller
            unless status is OPTIMAL or FEASIBLE. Search uses one worker/seed 0.
        """
        solver = self.cp.CpSolver()
        if self.deterministic_work_limit is None:
            solver.parameters.max_time_in_seconds = remaining
        else:
            solver.parameters.max_deterministic_time = remaining
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        return solver, solver.solve(model)

    def _record_diagnostic(self, diagnostic, retain):
        if retain:
            self.diagnostics.append(diagnostic)

    def _solve(self, problem, started, *, retain_diagnostics=True, deterministic_work_used=0.0,
               deterministic_work_ceiling=None):
        """Fix only proven objective levels and retain a feasible incumbent on interruption."""
        memo = self._memo if self.deterministic_work_limit is not None and problem.options else None
        if memo is not None:
            key = (problem.strict_deadlines, problem.responder_ids, problem.pending_priorities, problem.options,
                   self.response_scale, self.deterministic_work_limit, deterministic_work_used,
                   deterministic_work_ceiling)
            cached = memo.problems.get(key)
            if cached is not None:
                selected, diagnostic = cached
                diagnostic = replace(diagnostic, time=problem.time)
                self._record_diagnostic(diagnostic, retain_diagnostics)
                return selected, diagnostic
        selected, diagnostic = self._solve_uncached(
            problem, started, retain_diagnostics=retain_diagnostics,
            deterministic_work_used=deterministic_work_used, deterministic_work_ceiling=deterministic_work_ceiling)
        if memo is not None:
            memo.problems.store(key, (selected, replace(diagnostic, model_build_seconds=0.0,
                                phases=tuple(replace(phase, wall_seconds=0.0) for phase in diagnostic.phases))))
        return selected, diagnostic

    def _solve_uncached(self, problem, started, *, retain_diagnostics, deterministic_work_used,
                        deterministic_work_ceiling):
        options = problem.options
        if not options:
            diagnostic = AllocationDiagnostic(problem.time, 0, (), "NO_CANDIDATES", True, 0, None)
            self._record_diagnostic(diagnostic, retain_diagnostics)
            return (), diagnostic
        build_started = perf_counter()
        priorities = dict(problem.pending_priorities)
        model = self.cp.CpModel()
        x = []
        by_incident, by_responder, by_priority = defaultdict(list), defaultdict(list), defaultdict(list)
        for index, option in enumerate(options):
            members = ",".join(option.responder_ids)
            variable = model.new_bool_var(f"x[{members},{option.incident_id}]")
            x.append(variable)
            by_incident[option.incident_id].append(variable)
            by_priority[priorities[option.incident_id]].append(index)
            for responder_id in option.responder_ids:
                by_responder[responder_id].append(variable)
        for responder_id in problem.responder_ids:
            model.add(sum(by_responder[responder_id]) <= 1)
        y = {}
        for incident_id in priorities:
            y[incident_id] = model.new_bool_var(f"assigned[{incident_id}]")
            model.add(y[incident_id] == sum(by_incident[incident_id]))
        # A Boolean y enforces at most one selected team and counts the incident once.
        phases = []
        for priority in PRIORITY_ORDER:
            indices = set(by_priority[priority])
            if indices:
                # Store coefficients over x too, for exact incumbent-value accounting.
                phases.append((f"coverage_{priority}", True,
                    sum(y[i] for i, level in priorities.items() if level == priority),
                    tuple(1 if k in indices else 0 for k in range(len(x)))))
        if not problem.strict_deadlines:
            for priority in PRIORITY_ORDER:
                coefficients = tuple(int(option.on_time and priorities[option.incident_id] == priority)
                                     for option in options)
                if any(coefficients):
                    phases.append((f"on_time_{priority}", True,
                        sum(coefficient*variable for coefficient, variable in zip(coefficients, x)), coefficients))
        costs = []
        for option in options:
            try:
                scaled = option.response_time * self.response_scale
            except OverflowError as error:
                raise ValueError("Response objective exceeds supported integer precision") from error
            if not isfinite(scaled) or scaled < 0 or scaled > 2**62-1:
                raise ValueError("Response objective exceeds supported integer precision")
            costs.append(ceil(scaled))
        if sum(costs) > 2**62-1:
            raise ValueError("Response objective sum exceeds safe integer range")
        phases.append(("response_milliseconds" if self.response_scale == 1000 else "response_scaled",
                       False, sum(cost*variable for cost, variable in zip(costs, x)), tuple(costs)))
        validation_error = model.validate()
        model_build_seconds = perf_counter() - build_started
        if validation_error:
            self._record_diagnostic(AllocationDiagnostic(problem.time, len(x), (), "MODEL_INVALID", False,
                0, validation_error, model_build_seconds, tuple(phase[0] for phase in phases)), retain_diagnostics)
            raise AllocationError(f"Invalid CP-SAT model: {validation_error}")
        incumbent = None
        phase_results = []
        status_name = "BUDGET_EXHAUSTED"
        complete = True
        reason = None
        work_used = deterministic_work_used
        work_limit = self.deterministic_work_limit
        if deterministic_work_ceiling is not None:
            work_limit = min(work_limit, deterministic_work_ceiling)
        memo = self._memo.phases if self._memo is not None and work_limit is not None else None
        if memo is not None:
            # Keep ordering and variable identities, which are part of the model.
            structure = (problem.strict_deadlines, problem.responder_ids, problem.pending_priorities,
                         tuple((o.incident_id, o.responder_ids, o.on_time) for o in options))
            fixed_bounds = ()
        for name, maximize, expression, coefficients in phases:
            if self.deterministic_work_limit is None:
                remaining = self.time_limit_seconds - (monotonic() - started)
            else:
                remaining = work_limit - work_used
            if remaining <= 0:
                complete = False
                status_name = "BUDGET_EXHAUSTED"
                phase_results.append(SolvePhase(name, status_name, None, None, 0))
                reason = "previous_incumbent_retained" if incumbent is not None else "no_incumbent_available"
                break
            requested_work = remaining if self.deterministic_work_limit is not None else None
            cached = None
            if memo is not None:
                # Coverage phases do not contain response costs. Earlier proven
                # bounds and the exact remaining budget affect every subsequent solve.
                key = (structure, fixed_bounds, name, remaining, None if maximize else coefficients)
                cached = memo.get(key)
            if cached is None:
                if maximize:
                    model.maximize(expression)
                else:
                    model.minimize(expression)
                solver, status = self._solve_phase(model, remaining)
                status_name = solver.status_name(status)
                work = float(solver.response_proto.deterministic_time) if requested_work is not None else 0.0
                selected = (tuple(k for k, variable in enumerate(x) if solver.value(variable))
                            if status in (self.cp.OPTIMAL, self.cp.FEASIBLE) else None)
                bound = float(solver.best_objective_bound) if selected is not None else None
                wall_time = float(solver.wall_time)
                if memo is not None and status in (self.cp.OPTIMAL, self.cp.FEASIBLE, self.cp.UNKNOWN):
                    memo.store(key, (status, status_name, work, selected, bound))
            else:
                status, status_name, work, selected, bound = cached
                wall_time = 0.0
            work_used += work
            if status in (self.cp.OPTIMAL, self.cp.FEASIBLE):
                incumbent = selected
                value = sum(coefficients[k] for k in incumbent)
                phase_results.append(SolvePhase(name, status_name, value, bound, wall_time,
                                                work, requested_work))
                if status == self.cp.FEASIBLE:
                    complete = False
                    reason = "feasible_solution_not_proven_optimal"
                    break  # Never freeze an unproven priority optimum.
                model.add(expression == value)
                if memo is not None:
                    fixed_bounds += ((name, value),)
            elif status == self.cp.UNKNOWN:
                complete = False
                phase_results.append(SolvePhase(name, status_name, None, None,
                                                wall_time, work, requested_work))
                reason = "previous_incumbent_retained" if incumbent is not None else "no_incumbent_available"
                break  # No solver.value calls are valid here.
            else:
                phase_results.append(SolvePhase(name, status_name, None, None,
                                                wall_time, work, requested_work))
                self._record_diagnostic(AllocationDiagnostic(problem.time, len(x), tuple(phase_results),
                    status_name, False, 0, "solver_model_error", model_build_seconds,
                    tuple(phase[0] for phase in phases[len(phase_results):])), retain_diagnostics)
                raise AllocationError(f"Unexpected CP-SAT status {status_name}: optional assignments must admit all-zero")
        selected = () if incumbent is None else incumbent
        diagnostic = AllocationDiagnostic(problem.time, len(x), tuple(phase_results), status_name,
            complete, len(selected), reason, model_build_seconds,
            tuple(phase[0] for phase in phases[len(phase_results):]))
        self._record_diagnostic(diagnostic, retain_diagnostics)
        return selected, diagnostic


class CspDispatcher(_CspAllocator):
    """Keep the live Part 1 interface by adapting individuals as singleton options."""

    def __call__(self, snapshot):
        started = monotonic()
        validate_snapshot(snapshot)
        candidates = tuple(sorted(snapshot.candidates, key=lambda c: (c.responder_id, c.incident_id)))
        releases = {view.incident.id: view.incident.timestamp for view in snapshot.incidents}
        problem = _prepare_problem(snapshot, (
            _AllocationOption(c.incident_id, (c.responder_id,), c.on_time,
                              c.arrival_time - releases[c.incident_id]) for c in candidates
        ))
        selected, _ = self._solve(problem, started)
        return tuple(AssignmentRequest(candidates[k].responder_id, candidates[k].incident_id)
                     for k in selected)


class CspTeamAllocator(_CspAllocator):
    """Select whole teams from a snapshot without dispatching anyone."""

    def prepare(self, snapshot, team_candidates, *, decision_scope=None) -> PreparedTeamAllocation:
        """Validate once before optimizing this immutable set of candidates."""
        if decision_scope is not None:
            decision_scope.require_active()
        responders, incidents = _snapshot_entities(snapshot)
        by_key = {}
        for candidate in team_candidates:
            team = _validate_team(snapshot, responders, incidents, candidate)
            member_ids = tuple(member.responder_id for member in team.members)
            key = (team.incident_id, member_ids)
            if key in by_key:
                raise ValueError("Duplicate incident-team candidate")
            by_key[key] = team
        ordered_keys = sorted(by_key)
        teams = tuple(by_key[key] for key in ordered_keys)
        problem = _prepare_problem(snapshot, (
            _AllocationOption(team.incident_id, member_ids, team.on_time, team.response_time)
            for (_, member_ids), team in zip(ordered_keys, teams)
        ))
        return PreparedTeamAllocation(teams, problem, decision_scope, snapshot)

    def solve(self, snapshot, team_candidates, *, decision_scope=None) -> TeamAllocationResult:
        """Validate and solve one batch within the configured shared budget."""
        started = monotonic()
        return self._solve_prepared(
            self.prepare(snapshot, team_candidates, decision_scope=decision_scope), started)

    def solve_prepared(self, prepared: PreparedTeamAllocation) -> TeamAllocationResult:
        """Solve an already validated batch with a fresh budget and working model."""
        return self._solve_prepared(prepared, monotonic())

    def _solve_prepared(self, prepared, started):
        scope = prepared._decision_scope
        if scope is not None:
            scope.require_active()
        selected, diagnostic = self._solve(
            prepared._problem, started, retain_diagnostics=scope is None or scope.retain_diagnostics)
        return TeamAllocationResult(tuple(prepared.teams[k] for k in selected),
                                    diagnostic, scope)
