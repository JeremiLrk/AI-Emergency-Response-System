"""Independent replay of assignment-section-5.1 plans against original inputs.

No simulator, search, graph builder, allocator or exported timing fields are used.
The supplied Bayesian inference is reused, but road filtering/costs and resource
timelines are reconstructed here. Validity is relative to explicit estimates and
deadline policy, never a proof of optimality, hidden road truth or future-blindness.
"""
from dataclasses import dataclass
from itertools import groupby
import json
from math import fsum, isfinite
from pathlib import Path

from .bayesian import infer_scenario
from .statistics import Statistics, summarize_timeline


@dataclass(frozen=True)
class PlanIssue:
    """One validation finding.

    Parameters: row is original zero-based plan index (None for whole document);
        code is stable error category; message explains the violated constraint.
    Preconditions: created by validate_plan; fields do not validate themselves.
    Postconditions: immutable diagnostic; no claim about other rows being correct.
    """
    row: int | None
    code: str
    message: str


@dataclass(frozen=True)
class ReplayedAssignment:
    """Times independently reconstructed from a schema-valid plan row.

    Parameters: row identifies original entry; responder_id/incident_id are input
        references; departure_time is plan time; travel_seconds is original-road
        estimate; arrival_time is the member's arrival. Completion time and
        deadline outcome are shared by all members of the team.
    Preconditions: original scenario validated; row has usable references/path.
    Postconditions: immutable estimate, possibly accompanied by validation errors
        in the report. A reconstructed row alone is not a validity certificate.
    """
    row: int
    responder_id: str
    incident_id: str
    departure_time: float
    travel_seconds: float
    arrival_time: float
    completion_time: float
    on_time: bool


@dataclass(frozen=True)
class ReplayedTeam:
    """Incident-level timing reconstructed from its member routes and skills."""

    incident_id: str
    responder_ids: tuple[str, ...]
    departure_time: float
    arrival_time: float  # First instant all required skills are present.
    completion_time: float
    on_time: bool


@dataclass(frozen=True)
class PlanValidation:
    """Policy-relative validity, deadline compliance and independent replay metrics.

    Parameters: valid means no errors under selected policy; strict_deadlines is
        the selected arrival rule; deadline_compliant means every assigned arrival
        is on time AND the plan has no errors; errors/warnings explain failures or
        permitted lateness; assignments are chronological replay records;
        unhandled_incident_ids are absent from replay; statistics is independent
        final-run summary when valid, otherwise None to avoid scoring invalid work.
    Preconditions: created by validate_plan, with original validated Scenario.
    Postconditions: frozen report. An empty plan is valid but may perform poorly.
        Deadline compliance does not mean all incidents were handled. Late-mode
        validity is not strict assignment-deadline compliance. No optimality claim.
    """
    valid: bool
    strict_deadlines: bool
    deadline_compliant: bool
    errors: tuple[PlanIssue, ...]
    warnings: tuple[PlanIssue, ...]
    assignments: tuple[ReplayedAssignment, ...]
    unhandled_incident_ids: tuple[str, ...]
    statistics: Statistics | None
    teams: tuple[ReplayedTeam, ...] = ()


@dataclass(frozen=True)
class _PlanRow:
    index: int
    responder_id: str
    incident_id: str
    path: tuple[str, ...]
    departure_time: float


def _unique_object(pairs):
    """Reject duplicate JSON object keys rather than silently overwriting evidence.

    Parameters: pairs is decoder-provided sequence of (key,value).
    Preconditions: called as json object_pairs_hook.
    Postconditions: returns dict or raises ValueError on any duplicate key.
    """
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    """Reject JSON NaN/Infinity extensions; value names the decoded constant.

    Preconditions: called by JSON decoder. Postconditions: always raises ValueError.
    """
    raise ValueError(f"Nonstandard JSON numeric constant: {value}")


def load_plan(path):
    """Read strict JSON without interpreting assignments or trusting extra metadata.

    Parameters: path is readable UTF-8 plan.json (an optional BOM is accepted).
    Preconditions: file exists/readable; no concurrent file mutation.
    Postconditions: returns decoded document for validate_plan; rejects malformed
        JSON, duplicate keys and nonstandard NaN/Infinity. No scenario/file changes.
    """
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def _advance(start, duration):
    """Independently add a nonnegative duration without losing positive intervals.

    Parameters: start/duration are finite nonnegative seconds.
    Preconditions: caller validated values and source durations.
    Postconditions: finite representable result or ValueError; no tolerance admits
        early release, overlapping service or late strict arrival.
        For example, 0.1 plus 0.2 is one representable float above 0.3. As in
        execution and candidate validation, exact modeled times determine eligibility.
    """
    try:
        end = fsum((start, duration))
    except OverflowError as error:
        raise ValueError("Unrepresentable event time") from error
    if not isfinite(end) or (duration > 0 and end <= start):
        raise ValueError("Unrepresentable event time")
    return end


def _read_row(index, row, nodes, responders, incidents):
    """Validate one exported row without changing responder timelines."""
    if not isinstance(row, dict) or set(row) != {"responder_id", "incident_id", "path", "time"}:
        return PlanIssue(index, "schema", "Expected exactly responder_id, incident_id, path, time")
    if any(not isinstance(row[key], str) or not row[key] for key in ("responder_id", "incident_id")):
        return PlanIssue(index, "schema", "Responder/incident IDs must be nonempty strings")
    path = row["path"]
    if not isinstance(path, list) or not path or any(not isinstance(n, str) or n not in nodes for n in path):
        return PlanIssue(index, "path", "Path must be a nonempty list of existing node IDs")
    time = row["time"]
    try:
        valid_time = (not isinstance(time, bool) and isinstance(time, (int, float))
                      and isfinite(time) and time >= 0)
    except OverflowError:
        valid_time = False
    if not valid_time:
        return PlanIssue(index, "time", "Start time must be finite nonnegative seconds, not bool")
    if row["responder_id"] not in responders or row["incident_id"] not in incidents:
        return PlanIssue(index, "reference", "Unknown responder or incident ID")
    return _PlanRow(index, row["responder_id"], row["incident_id"], tuple(path), time)


def _path_duration(row, roads, beliefs, blocked_threshold, errors):
    """Reconstruct travel seconds directly from the supplied directed roads."""
    travel = 0.0
    for a, b in zip(row.path, row.path[1:]):
        road = roads.get((a, b))
        if road is None:
            errors.append(PlanIssue(row.index, "directed_road", f"No original directed road {a}->{b}"))
            return None
        seconds = road.distance / road.speed
        if beliefs is not None:
            belief = beliefs[road.key]
            traversable = belief["Open"] + belief["Congested"]
            if belief["Blocked"] >= blocked_threshold or traversable <= 0:
                errors.append(PlanIssue(row.index, "blocked_road",
                                        f"Road {a}->{b} excluded by declared Bayesian policy"))
                return None
            seconds *= (belief["Open"] + 1.5 * belief["Congested"]) / traversable
        # Match ordinary path accumulation, independently of Route or Graph.
        travel += seconds
    if not isfinite(travel):
        errors.append(PlanIssue(row.index, "duration", "Nonfinite travel duration"))
        return None
    return travel


def _coverage_time(arrivals, required):
    """Find the first arrival instant whose combined on-scene skills suffice."""
    skills_on_scene = set()
    ordered = sorted(arrivals, key=lambda member: member[0])
    for time, simultaneous in groupby(ordered, key=lambda member: member[0]):
        for _, _, _, skills in simultaneous:
            skills_on_scene.update(skills)
        if required <= skills_on_scene:
            return time
    return None


def _replay_group(rows, incident, responders, ready, locations, shifts_by_responder,
                  roads, beliefs, blocked_threshold, strict_deadlines, errors, warnings):
    """Stage a whole incident group, without updating any responder timeline."""
    first = rows[0]
    time = first.departure_time
    if any(row.departure_time != time for row in rows):
        errors.append(PlanIssue(first.index, "team_departure", "All team members must depart together"))
        return None
    member_ids = tuple(row.responder_id for row in rows)
    if len(set(member_ids)) != len(member_ids):
        errors.append(PlanIssue(first.index, "duplicate_member", "A team cannot repeat a responder"))
        return None
    if time < incident.timestamp:
        errors.append(PlanIssue(first.index, "release", "Dispatch precedes incident release"))
        return None

    error_count = len(errors)
    arrivals = []
    for row in rows:
        responder_id = row.responder_id
        if time < ready[responder_id]:
            errors.append(PlanIssue(row.index, "availability", "Responder still initially busy, travelling or treating"))
        if shifts_by_responder is not None and not any(
                shift.contains(time) for shift in shifts_by_responder.get(responder_id, ())):
            errors.append(PlanIssue(row.index, "off_duty", "Responder must be on duty at dispatch"))
        if row.path[0] != locations[responder_id] or row.path[-1] != incident.location:
            errors.append(PlanIssue(row.index, "endpoint",
                                    "Path must start at current responder location and end at incident"))
        travel = _path_duration(row, roads, beliefs, blocked_threshold, errors)
        if travel is None:
            continue
        try:
            arrival = _advance(time, travel)
        except ValueError as error:
            errors.append(PlanIssue(row.index, "duration", str(error)))
            continue
        arrivals.append((arrival, row, travel, responders[responder_id].capabilities))
    if len(errors) != error_count:
        return None

    required = incident.required_capabilities
    coverage = _coverage_time(arrivals, required)
    if coverage is None:
        errors.append(PlanIssue(first.index, "capability", "Team does not cover every required skill"))
        return None
    for row in rows:
        other_skills = set().union(*(responders[other.responder_id].capabilities
                                     for other in rows if other is not row))
        if required <= other_skills:
            errors.append(PlanIssue(row.index, "non_minimal_team",
                                    "Removing this responder still covers all required skills"))
            return None
    try:
        completion = _advance(coverage, incident.time_required)
    except ValueError as error:
        errors.append(PlanIssue(first.index, "duration", str(error)))
        return None
    on_time = coverage <= incident.deadline
    if not on_time:
        issue = PlanIssue(first.index, "deadline", "Full skill coverage exceeds the absolute arrival deadline")
        (errors if strict_deadlines else warnings).append(issue)
        if strict_deadlines:
            return None
    team = ReplayedTeam(incident.id, member_ids, time, coverage, completion, on_time)
    members = tuple(ReplayedAssignment(row.index, row.responder_id, incident.id, time,
                                      travel, arrival, completion, on_time)
                    for arrival, row, travel, _ in arrivals)
    return team, members


def validate_plan(scenario, plan, *, routing_policy="baseline", blocked_threshold=None,
                  strict_deadlines=True, team_plan=False):
    """Replay a plan from original roads/responders/incidents, independently of execution.

    Parameters:
        scenario: Original validated Scenario, not SimulationResult or graph.
        plan: Decoded JSON list of exactly responder_id,incident_id,path,time rows.
        routing_policy: baseline (all-open estimates) or bayesian (posterior-
            conditional seconds and configured blocked-edge threshold).
        blocked_threshold: Required finite fraction [0,1] for bayesian, otherwise
            None; must match the run. plan.json intentionally has no extra wrapper.
        strict_deadlines: True rejects every late arrival; False warns and records
            lateness without relaxing capabilities, releases, paths or occupancy.
        team_plan: Group member rows by incident and validate inclusion-minimal,
            simultaneous teams. Equal departure times are replayed in the order
            of each team's first row so zero-duration work can release responders.
    Preconditions: scenario passed load_scenario and remains unchanged. Configuration
        checked; bad plan content becomes diagnostics rather than an exception.
    Postconditions: PlanValidation with chronological reconstruction and independently
        computed Statistics only when valid. Unknown IDs, duplicate incidents, early
        dispatch, missing capability, unavailable units, invalid directed paths,
        rejected roads and invalid numbers/schema are errors. Responders may work
        again at exact completion when on duty, remaining at the incident; initially busy units
        become ready at their supplied start location. Unhandled incidents allowed.
        Does not require shortest routes, good priority decisions or optimal scores;
        cannot establish absence of future-aware reasoning from final output alone.
    Raises: ValueError for configuration or inconsistent original scenario input.
    """
    if not isinstance(team_plan, bool):
        raise ValueError("Expected bool team_plan")
    if not isinstance(strict_deadlines, bool) or routing_policy not in {"baseline", "bayesian"}:
        raise ValueError("Expected bool strict_deadlines and baseline/bayesian routing policy")
    if routing_policy == "baseline":
        if blocked_threshold is not None:
            raise ValueError("Baseline validation does not use a blockage threshold")
    elif (isinstance(blocked_threshold, bool) or not isinstance(blocked_threshold, (int,float))
          or not isfinite(blocked_threshold) or not 0 <= blocked_threshold <= 1):
        raise ValueError("Bayesian validation requires a finite blockage threshold in [0,1]")
    responders = {r.id:r for r in scenario.responders}
    incidents = {i.id:i for i in scenario.incidents}
    if not team_plan and any(len(i.required_capabilities) != 1 for i in incidents.values()):
        raise ValueError("Multi-skill incidents require team_plan=True for plan replay")
    shifts_by_responder = None if scenario.shifts is None else {}
    for shift in scenario.shifts or ():
        shifts_by_responder.setdefault(shift.responder_id, []).append(shift)
    nodes = {n.id for n in scenario.nodes}
    roads = {r.key:r for r in scenario.roads}
    if (len(responders) != len(scenario.responders) or len(incidents) != len(scenario.incidents)
            or len(roads) != len(scenario.roads)):
        raise ValueError("Original input IDs/directed road keys must be unique")
    beliefs = infer_scenario(scenario) if routing_policy == "bayesian" else None
    errors, warnings, replayed, teams = [], [], [], []
    if not isinstance(plan, list):
        errors.append(PlanIssue(None,"schema","plan.json must be a top-level list"))
        plan = []
    groups, rejected_incidents = {}, set()
    for index, row in enumerate(plan):
        parsed = _read_row(index, row, nodes, responders, incidents)
        if isinstance(parsed, PlanIssue):
            errors.append(parsed)
            if isinstance(row, dict) and isinstance(row.get("incident_id"), str):
                rejected_incidents.add(row["incident_id"])
        else:
            groups.setdefault(parsed.incident_id, []).append(parsed)
    # Keep the first row's order at equal departures. A zero-duration group
    # can release a responder for the next group without advancing the clock.
    ready = {r.id:r.time_until_available for r in scenario.responders}
    locations = {r.id:r.start_location for r in scenario.responders}
    for rows in sorted(groups.values(), key=lambda group: (group[0].departure_time, group[0].index)):
        first = rows[0]
        if first.incident_id in rejected_incidents:
            continue
        if not team_plan and len(rows) > 1:
            errors.append(PlanIssue(rows[1].index, "duplicate_incident", "An incident may be assigned only once"))
            continue
        incident = incidents[first.incident_id]
        result = _replay_group(rows, incident, responders, ready, locations, shifts_by_responder,
                               roads, beliefs, blocked_threshold, strict_deadlines, errors, warnings)
        if result is None:
            continue
        team, members = result
        teams.append(team)
        replayed.extend(members)
        for responder_id in team.responder_ids:
            ready[responder_id] = team.completion_time
            locations[responder_id] = incident.location
    assigned = {team.incident_id for team in teams}
    unhandled = tuple(sorted(set(incidents)-assigned))
    valid = not errors
    statistics = None
    if valid:
        statistics = summarize_timeline(
            scenario.incidents, {team.incident_id: team.arrival_time for team in teams},
            replayed, shifts=scenario.shifts,
            initial_busy=tuple((r.id, r.initial_ready_at) for r in scenario.responders
                               if r.availability == "Busy"),
        )
    return PlanValidation(valid, strict_deadlines, valid and all(team.on_time for team in teams),
                          tuple(errors), tuple(warnings), tuple(replayed), unhandled, statistics,
                          tuple(teams))
