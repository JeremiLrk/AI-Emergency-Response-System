"""Modeled execution metrics with explicit handling of unhandled incidents."""
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, fsum

from .models import PRIORITIES
from .simulation_models import SimulationResult


@dataclass(frozen=True)
class PriorityOutcomes:
    released: int
    on_time: int
    late: int
    unhandled: int
    mean_response_seconds: float | None

    @property
    def on_time_percent(self) -> float | None:
        return 100 * self.on_time / self.released if self.released else None


@dataclass(frozen=True)
class WorkloadStatistics:
    """Durations are responder-seconds; initial jobs count only in utilization."""

    occupied_seconds: float
    late_incident_seconds: float
    overdue_departure_seconds: float
    overtime_seconds: float | None
    scheduled_seconds: float | None
    initial_busy_on_duty_seconds: float | None
    occupied_on_duty_seconds: float | None
    utilization_percent: float | None


@dataclass(frozen=True)
class Statistics:
    """Summary of a completed modeled run, with seconds as the time unit.

    Parameters:
        total_incidents: All revealed incidents; full runs reveal all source inputs.
        handled: Completed treatment count, including late responses.
        deadlines_met: Arrived on time count, separate from completed status.
        unhandled: Total minus completed treatments.
        responders_used: Distinct responders in dispatch commitments.
        average_response_seconds: Mean arrival-release over completed incidents;
            None when none completed, never a misleading zero in that case.
        deadlines_met_percent_all: Met/all incidents *100; None for an empty stream.
        deadlines_met_percent_handled: Met/completed *100; None if none handled.
        handled_by_priority: Completed counts, for interpreting priority tradeoffs.
    Preconditions: constructed by summarize on a final valid SimulationResult.
    Postconditions: frozen summary (nested priority dict treated read-only).
        Measures modeled execution, not actual road-failure/forecast accuracy.
    """
    total_incidents: int
    handled: int
    deadlines_met: int
    unhandled: int
    responders_used: int
    average_response_seconds: float | None
    deadlines_met_percent_all: float | None
    deadlines_met_percent_handled: float | None
    handled_by_priority: dict[str, int]
    on_time_average_response_seconds: float | None
    p90_response_seconds: float | None
    mean_lateness_seconds: float | None
    priority_outcomes: dict[str, PriorityOutcomes]
    workload: WorkloadStatistics

    @property
    def completed_on_time(self) -> int:
        return self.deadlines_met

    @property
    def completed_late(self) -> int:
        return self.handled - self.completed_on_time


def _mean(values):
    return fsum(values) / len(values) if values else None


def _workload(incidents, arrivals, commitments, shifts, initial_busy):
    occupied = fsum(a.completion_time - a.departure_time for a in commitments)
    late = fsum(a.completion_time - a.departure_time for a in commitments
                if arrivals[a.incident_id] > incidents[a.incident_id].deadline)
    overdue = fsum(a.completion_time - a.departure_time for a in commitments
                   if a.departure_time > incidents[a.incident_id].deadline)
    if shifts is None:
        return WorkloadStatistics(occupied, late, overdue, None, None, None, None, None)

    roster = defaultdict(list)
    for shift in shifts:
        roster[shift.responder_id].append(shift)

    def on_duty(responder_id, start, end):
        return fsum(max(0.0, min(end, shift.end) - max(start, shift.start))
                    for shift in roster.get(responder_id, ()))

    scheduled = fsum(shift.end - shift.start for shift in shifts)
    busy_at_start = fsum(on_duty(responder_id, 0.0, ready) for responder_id, ready in initial_busy)
    duty_commitments = [on_duty(a.responder_id, a.departure_time, a.completion_time)
                        for a in commitments]
    on_duty_occupied = fsum((*duty_commitments, busy_at_start))
    overtime = fsum(max(0.0, (a.completion_time - a.departure_time) - overlap)
                    for a, overlap in zip(commitments, duty_commitments))
    return WorkloadStatistics(occupied, late, overdue, overtime, scheduled, busy_at_start,
                              on_duty_occupied, 100 * on_duty_occupied / scheduled if scheduled else None)


def summarize_timeline(incidents, arrivals, commitments, *, shifts, initial_busy) -> Statistics:
    """Aggregate a completed timeline supplied independently by execution or replay."""
    incident_by_id = {incident.id: incident for incident in incidents}
    by_priority = defaultdict(list)
    responses, on_time_responses, lateness = [], [], []
    for incident in incidents:
        arrival = arrivals.get(incident.id)
        by_priority[incident.priority].append((incident, arrival))
        if arrival is not None:
            response = arrival - incident.timestamp
            responses.append(response)
            if arrival <= incident.deadline:
                on_time_responses.append(response)
            else:
                lateness.append(arrival - incident.deadline)

    outcomes = {}
    for priority in sorted(PRIORITIES):
        rows = by_priority[priority]
        completed_responses = [arrival - i.timestamp for i, arrival in rows if arrival is not None]
        met = sum(arrival is not None and arrival <= i.deadline for i, arrival in rows)
        outcomes[priority] = PriorityOutcomes(
            len(rows), met, len(completed_responses) - met, len(rows) - len(completed_responses),
            _mean(completed_responses),
        )
    total, handled, met = len(incidents), len(responses), len(on_time_responses)
    p90 = sorted(responses)[ceil(.9 * handled) - 1] if handled else None
    return Statistics(
        total, handled, met, total - handled, len({a.responder_id for a in commitments}),
        _mean(responses), 100 * met / total if total else None, 100 * met / handled if handled else None,
        {priority: row.on_time + row.late for priority, row in outcomes.items()},
        _mean(on_time_responses), p90, _mean(lateness), outcomes,
        _workload(incident_by_id, arrivals, commitments, shifts, initial_busy),
    )


def summarize(result: SimulationResult) -> Statistics:
    """Summarize committed work, using full skill coverage as incident arrival."""
    return summarize_timeline(
        tuple(view.incident for view in result.incidents),
        {view.incident.id: view.arrival_time for view in result.incidents if view.status == "completed"},
        result.assignments, shifts=result.shifts, initial_busy=result.initial_busy,
    )

@dataclass(frozen=True)
class RelocationWorkload:
    moves: int
    relocation_seconds: float
    relocation_distance: float
    incident_seconds: float
    total_occupied_seconds: float
    occupied_on_duty_seconds: float | None
    utilization_percent: float | None


def summarize_relocation(emergency, moves, roads):
    """Combine valid on-duty trips with the unchanged emergency workload."""
    durations = fsum(move.arrival_time - move.departure_time for move in moves)
    distances = {road.key: road.distance for road in roads}
    distance = fsum(distances[a, b] for move in moves for a, b in zip(move.path, move.path[1:]))
    duty = emergency.occupied_on_duty_seconds
    combined = None if duty is None else duty + durations
    scheduled = emergency.scheduled_seconds
    return RelocationWorkload(len(moves), durations, distance, emergency.occupied_seconds,
                              emergency.occupied_seconds + durations, combined,
                              100 * combined / scheduled if scheduled else None)
