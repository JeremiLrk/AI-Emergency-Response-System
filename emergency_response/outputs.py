"""Assignment section 5 outputs, projected from the existing final simulation.

No dispatch, routing or event scheduling is performed here. Independent replay
must agree with simulation records and statistics before any output is written.
"""
from collections import Counter
from dataclasses import asdict
import json
from os.path import relpath
from pathlib import Path

from .diagnostics import render_explanations
from .plan_validation import validate_plan
from .statistics import summarize


def make_plan(result):
    """Project committed assignments to the exact required JSON schema.

    Parameters: result is a final SimulationResult from simulate or simulate_teams.
    Preconditions: all committed travel/treatment has completed; no input mutation.
    Postconditions: fresh list containing only responder_id,incident_id,path,time.
        time is recorded departure, not release/arrival/completion or a new dispatch
        calculation. path is the complete node sequence, including a singleton for
        a responder already at the incident. Unhandled incidents have no row.
        Preserve commitment order: a zero-duration assignment can release a
        responder for a later assignment at the same timestamp. Reordering tied
        rows by incident or responder ID could make that valid plan fail replay.
    """
    return [{"responder_id":a.responder_id,"incident_id":a.incident_id,
             "path":list(a.route.nodes),"time":a.departure_time} for a in result.assignments]


def render_statistics(statistics, validation, *, configuration, incidents, explanations=(),
                      team_report=None):
    """Summarize coverage, deadlines and response time in plain language.

    Parameters: statistics comes from the final simulation. validation is the
        matching successful replay. configuration records the run settings.
        incidents contains every incident from the original scenario; explanations
        contains optional observed histories, separate from all existing metrics.
    Preconditions: the simulation and independent replay agree.
    Postconditions: returns report text with rounded display values, counts
        by priority and the original run settings for reproducing the plan.
    """
    totals = Counter(incident.priority for incident in incidents)
    critical_handled = statistics.handled_by_priority["Critical"]
    if totals["Critical"] == 0:
        all_critical = "No Critical incidents in this scenario"
    else:
        all_critical = "Yes" if critical_handled == totals["Critical"] else "No"

    mean = statistics.average_response_seconds
    average = "N/A (no incidents handled)" if mean is None else f"{mean:.1f} seconds"
    percent = statistics.deadlines_met_percent_all
    deadline_percentage = "N/A (no incidents)" if percent is None else f"{percent:.1f}%"
    late = statistics.handled - statistics.deadlines_met
    mode = "Strict deadlines" if validation.strict_deadlines else "Late arrivals allowed"
    lines = [
        f"Emergency response results | {configuration.get('scenario', 'Scenario')}",
        f"Mode: {mode}",
        "",
        "--------------------------------------------------------",
        "Overview",
        "--------------------------------------------------------",
        f"  Incidents handled: {statistics.handled} of {statistics.total_incidents}",
        f"  Incidents not handled: {statistics.unhandled}",
        f"  Responders used: {statistics.responders_used}",
        f"  Average response time: {average}",
        "",
        "--------------------------------------------------------",
        "Arrival deadlines",
        "--------------------------------------------------------",
        f"  Reached on time: {statistics.deadlines_met} of {statistics.total_incidents} ({deadline_percentage})",
        f"  Reached late: {late}",
        "  The on-time percentage includes every incident, even those not handled.",
        "",
        "--------------------------------------------------------",
        "Incidents handled by priority",
        "--------------------------------------------------------",
    ]
    for priority in ("Critical", "High", "Medium", "Low"):
        handled = statistics.handled_by_priority[priority]
        lines.append(f"  {priority}: {handled} of {totals[priority]} handled")

    unhandled = set(validation.unhandled_incident_ids)
    missed_critical = sorted(
        incident.id for incident in incidents
        if incident.priority == "Critical" and incident.id in unhandled
    )
    lines.extend([
        f"  All Critical incidents handled: {all_critical}",
        "  Critical incidents not handled: " + (", ".join(missed_critical) or "None"),
        "  All incidents not handled: " + (", ".join(sorted(unhandled)) or "None"),
        "",
        "--------------------------------------------------------",
        "How to read these numbers",
        "--------------------------------------------------------",
        "  Handled means treatment was completed.",
        "  The deadline is the latest time all required skills can be on scene."
        if configuration.get("team_plan") else
        "  The deadline is the latest time a responder can arrive and still be on time.",
        "  Average response time includes waiting and travel for handled incidents only.",
        "",
        "--------------------------------------------------------",
        "Plan check: Passed under the selected rules and estimated travel times.",
        "",
        "--------------------------------------------------------",
        "Run configuration:",
        "--------------------------------------------------------",
        f"  Scenario: {configuration.get('scenario', 'Unspecified')}",
        f"  Deadline rule: {mode}",
    ])

    # Keep all existing report content and metrics intact; append diagnostics below.
    allocator = configuration.get("allocator")
    if allocator is not None:
        names = {"csp": "CP-SAT (assign by priority)", "nearest": "Nearest responder", "script": "Scripted assignments"}
        lines.append(f"  Responder assignment: {names.get(allocator, allocator)}")

    if configuration["routing_policy"] == "bayesian":
        lines.append("  Road estimates: Bayesian (uses road reports and weather)")
        threshold = configuration["blocked_threshold"]
        lines.append(f"  Road blockage cutoff: {threshold * 100:g}% (roads at or above this are excluded)")
    else:
        lines.append("  Road estimates: Assume all roads are open")

    traffic = configuration.get("traffic_policy")
    if traffic == "hmm-bounded":
        lines.append("  Traffic preference: Use historical traffic to consider detours")
        extra = configuration.get("max_extra_fraction")
        reduction = configuration.get("min_exposure_reduction")
        if extra is not None:
            lines.append(f"  Maximum extra travel time: {extra * 100:g}%")
        if reduction is not None:
            lines.append(f"  Minimum reduction in traffic exposure: {reduction * 100:g}%")
    elif traffic == "hmm-tie":
        lines.append("  Traffic preference: Prefer lower exposure when travel times tie")
    elif traffic == "bayesian-only":
        lines.append("  Traffic preference: Choose the shortest estimated route")

    time_limit = configuration.get("solver_time_limit_seconds")
    if time_limit is not None and allocator == "csp":
        lines.append(f"  Solver time limit per decision: {time_limit:g} seconds")
    work_limit = configuration.get("deterministic_work_limit")
    if work_limit is not None and allocator == "csp":
        lines.append(f"  Solver deterministic work allowance per decision: {work_limit:g}")
    if unhandled and not configuration.get("team_plan"):
        if explanations:
            lines.extend(render_explanations(explanations))
        else:
            lines.extend(["", "Unhandled decision details: unavailable for this result."])
    if configuration.get("team_plan"):
        lines.extend(_team_statistics_lines(statistics, team_report))
    return "\n".join(lines) + "\n"


def _team_statistics_lines(statistics, report):
    def seconds(value):
        return "N/A" if value is None else f"{value:.2f} s"

    w = statistics.workload
    overtime = "N/A" if w.overtime_seconds is None else f"{w.overtime_seconds:.2f}"
    utilization = "N/A" if w.utilization_percent is None else f"{w.utilization_percent:.2f}%"
    lines = [
        "", "Team outcomes by priority",
        "Priority | Released | On time | Late | Unhandled | On-time rate | Mean response (completed)",
    ]
    for level in ("Critical", "High", "Medium", "Low"):
        row = statistics.priority_outcomes[level]
        rate = "N/A" if row.on_time_percent is None else f"{row.on_time_percent:.1f}%"
        lines.append(f"{level} | {row.released} | {row.on_time} | {row.late} | "
                     f"{row.unhandled} | {rate} | {seconds(row.mean_response_seconds)}")
    lines.extend([
        "",
        f"Mean response (all completed): {seconds(statistics.average_response_seconds)}",
        f"Mean response (on-time completed): {seconds(statistics.on_time_average_response_seconds)}",
        f"P90 response (all completed): {seconds(statistics.p90_response_seconds)}",
        f"Mean lateness (late completed): {seconds(statistics.mean_lateness_seconds)}",
        "",
        "Responder workload (responder-seconds)",
        f"  Assigned occupation: {w.occupied_seconds:.2f}",
        f"  Occupation on late incidents: {w.late_incident_seconds:.2f}",
        f"  Occupation on assignments dispatched after the deadline: {w.overdue_departure_seconds:.2f}",
        f"  Assigned overtime: {overtime}",
        f"  Scheduled-duty utilization: {utilization}",
    ])
    if w.scheduled_seconds is not None:
        lines.append(f"  On-duty occupied / scheduled: {w.occupied_on_duty_seconds:.2f} / {w.scheduled_seconds:.2f}")
        lines.append(f"  Initially busy on-duty time included only in utilization: {w.initial_busy_on_duty_seconds:.2f}")
    if report is None:
        return lines
    choices, timing = report.selections, report.runtime
    lines.extend([
        "", "Dispatch-time team choices",
        f"  Singleton: {choices.singleton}",
        f"  Multi-member, no feasible solo candidate: {choices.multi_without_solo}",
        f"  Multi-member, feasible solo candidate existed: {choices.multi_with_solo}",
        f"  Of those, with an on-time solo candidate: {choices.multi_with_on_time_solo}",
        f"  Of those, at least one solo candidate was assigned elsewhere: {choices.multi_with_solo_used_elsewhere}",
        "", "Runtime (wall seconds)",
        f"  Simulation loop: {timing.simulation_seconds:.3f}",
        f"  Candidate generation: {timing.candidate_seconds:.3f} across {timing.candidate_batches} batches",
        f"  Pending batches skipped without dispatchable responders: {timing.skipped_no_dispatchable}",
        f"  Model construction: {timing.model_build_seconds:.3f}",
        f"  Solver phases: {timing.solver_seconds:.3f}",
        f"  Allocation calls: {timing.allocation_calls}; proven: {timing.proven_allocations}; "
        f"interrupted with incumbent: {timing.interrupted_with_incumbent}; "
        f"interrupted without incumbent: {timing.interrupted_without_incumbent}",
    ])
    if report.unhandled:
        lines.extend(["", "Unhandled incidents: closure and observed decision evidence",
                      "Observations describe the sampled decisions; they do not prove a unique cause."])
        labels = {
            "skills_absent": "required skill absent from roster",
            "skills_without_shifts": "required skill held only by responders without shifts",
            "off_duty": "insufficient skills on duty",
            "busy": "insufficient free on-duty skills",
            "no_route": "insufficient skills reachable",
            "no_on_time_team": "full coverage predicted after deadline",
        }
        for item in report.unhandled:
            observed = [labels[barrier] for barrier in item.barriers]
            if item.feasible_team_seen:
                observed.append("feasible team seen but not assigned")
            if item.all_options_conflicted_at_a_decision:
                observed.append("all options shared a selected responder at a decision")
            if item.unproven_solve_with_options:
                observed.append("a solve with options did not prove optimality")
            lines.append(f"  {item.incident_id} | {item.closure_reason} | "
                         + ("; ".join(observed) if observed else "no decision evidence"))
    return lines


def make_relocations(result):
    return {"version": 1, "moves": [{
        "responder_id": move.responder_id, "origin": move.path[0], "destination": move.path[-1],
        "departure_time": move.departure_time, "path": list(move.path), "arrival_time": move.arrival_time,
    } for move in result.relocations]}


def write_outputs(scenario, result, output_directory, *, routing_policy="baseline",
                  blocked_threshold=None, configuration=None, team_plan=False, relocation_settings=None):
    """Validate and export one existing final run without recomputing its decisions.

    Parameters:
        scenario: Original validated inputs, used only by independent replay.
        result: Final immutable SimulationResult, sole source of exported decisions.
        output_directory: Destination for plan.json, statistics.txt and config.json.
        routing_policy/blocked_threshold: Original run's travel estimation policy;
            passed explicitly to independent validation, not encoded in plan schema.
        configuration: Optional JSON-compatible extra run settings (allocator,
            traffic policy/fractions, solver limit); recorded in statistics.txt.
        team_plan: Replay assignment rows as whole inclusion-minimal teams.
    Preconditions: all assignments completed; original scenario/configuration match
        execution. Source inputs and output files must not change concurrently.
    Postconditions: validates schema/operational constraints, reconstructed durations,
        arrival/completion and independent statistics BEFORE writing. Returns output
        paths and validation. Writes the plan, statistics and configuration, replacing
        same-name previous outputs. Input data, dispatch decisions and the Git index
        are untouched. File I/O errors propagate; the writes are not a transaction.
    Raises: ValueError for invalid/inconsistent results, including fabricated timing;
        OSError for inaccessible output. No invalid plan is deliberately published.
    """
    plan = make_plan(result)
    sidecar = make_relocations(result) if relocation_settings is not None else None
    if sidecar is None and getattr(result, "relocations", ()):
        raise ValueError("Relocation commitments require explicit export settings")
    validation = validate_plan(scenario,plan,routing_policy=routing_policy,
        blocked_threshold=blocked_threshold,strict_deadlines=result.strict_deadlines,
        team_plan=team_plan, relocation_settings=relocation_settings, relocations=sidecar)
    if not validation.valid:
        details = "; ".join(f"row {e.row}: {e.code}: {e.message}" for e in validation.errors)
        raise ValueError("Export rejected by independent validation: "+details)
    for reconstructed in validation.assignments:
        recorded = result.assignments[reconstructed.row]
        if (reconstructed.travel_seconds != recorded.route.seconds or
                reconstructed.arrival_time != recorded.arrival_time or
                reconstructed.completion_time != recorded.completion_time):
            raise ValueError("Export timing disagrees with independent original-data replay")
    completed = {view.incident.id: view for view in result.incidents if view.status == "completed"}
    if set(completed) != {team.incident_id for team in validation.teams}:
        raise ValueError("Export completed incidents disagree with independent original-data replay")
    for team in validation.teams:
        view = completed[team.incident_id]
        members = view.responder_ids or (view.responder_id,)
        expected_deadline = "met" if team.on_time else "missed"
        if (team.responder_ids != members or team.arrival_time != view.arrival_time
                or team.completion_time != view.completion_time or view.deadline_result != expected_deadline):
            raise ValueError("Export team timing or membership disagrees with independent original-data replay")
    statistics = summarize(result)
    if validation.statistics != statistics:
        raise ValueError("Export statistics disagree with independent original-data replay")
    settings = dict(configuration or {})
    settings.setdefault("scenario", scenario.directory.name)
    destination = Path(output_directory).resolve()
    try:
        scenario_reference = Path(relpath(scenario.directory, destination)).as_posix()
    except ValueError:  # Windows cannot express a relative path across drives.
        scenario_reference = scenario.directory.as_posix()
    settings.update(assignment_part=2 if team_plan else 1, scenario_directory=scenario_reference,
                    team_plan=team_plan, routing_policy=routing_policy,
                    blocked_threshold=blocked_threshold, strict_deadlines=result.strict_deadlines)
    plan_text = json.dumps(plan,indent=2,allow_nan=False)+"\n"
    if relocation_settings is not None:
        from .statistics import summarize_relocation
        workload = summarize_relocation(statistics.workload, result.relocations, scenario.roads)
        if validation.relocation_workload != workload:
            raise ValueError("Relocation workload disagrees with independent replay")
        settings["relocation"] = asdict(relocation_settings)
    config_text = json.dumps(settings, indent=2, allow_nan=False) + "\n"
    statistics_text = render_statistics(
        statistics, validation, configuration=settings, incidents=scenario.incidents,
        explanations=result.unhandled_explanations, team_report=result.team_report,
    )
    if relocation_settings is not None:
        statistics_text += "\nRelocation workload\n" + json.dumps(asdict(workload), indent=2, allow_nan=False) + "\n"
    destination.mkdir(parents=True,exist_ok=True)
    if sidecar is not None:
        (destination / "relocations.json").write_text(json.dumps(sidecar, indent=2, allow_nan=False) + "\n",
                                                      encoding="utf-8")
    plan_path, statistics_path, config_path = (destination / name for name in
                                               ("plan.json", "statistics.txt", "config.json"))
    plan_path.write_text(plan_text,encoding="utf-8")
    statistics_path.write_text(statistics_text,encoding="utf-8")
    config_path.write_text(config_text, encoding="utf-8")
    return {"plan":str(plan_path.resolve()),"statistics":str(statistics_path.resolve()),
            "config": str(config_path),
            "validation":asdict(validation)}
