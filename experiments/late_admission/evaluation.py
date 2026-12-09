"""Frozen comparisons using the application allocator, simulator and plan exporter."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import cache
import json
from math import ceil, fsum
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev
from tempfile import mkdtemp
from time import perf_counter

from .catalog import PRIORITIES, REWARDS, ROOT, experiment_name
from .common import digest, read_json, save_csv, save_json, signature
from emergency_response.allocation import CspTeamAllocator
from emergency_response.learning.late_admission.allocator import ACTIONS, LateAdmissionAllocator, simulate_late_admission
from emergency_response.learning.late_admission.learner import LearningEpisode
from emergency_response.outputs import write_outputs
from emergency_response.project_paths import portable_path
from emergency_response.plan_validation import ReplayedAssignment
from emergency_response.simulation import simulate_teams
from emergency_response.statistics import summarize, summarize_timeline
from .fits import OPTIONAL_WORK, fit_metadata, score
from emergency_response.learning.late_admission.training import Day, ROUTING, SOLVER, load_checkpoint

FIXED = ("csp_strict", "csp_allow_late", *ACTIONS)
HOURS = 3600


@dataclass(frozen=True)
class Policy:
    name: str
    model: Path | None = None

    @property
    def original(self):
        return self.name in FIXED[:2]


@cache
def implementation_signature():
    core = ROOT / "emergency_response"
    paths = [*sorted(core.glob("*.py")), *sorted((core / "learning/late_admission").glob("*.py")), Path(__file__)]
    return signature({portable_path(path): digest(path.read_bytes()) for path in paths})


def optional_decision(snapshot, options, features, action, learner):
    pending = {view.incident.id: view.incident for view in snapshot.incidents if view.status == "pending"}
    extra = options[action][len(options["preserve"]):]
    used = {member.responder_id for team in options[action] for member in team.members}
    remaining = Counter(skill for responder in snapshot.responders if responder.can_dispatch and responder.id not in used
                        for skill in responder.capabilities)
    return {
        "simulation_seconds": snapshot.time, "selected_action": action, "alternatives": "|".join(options),
        **{f"q_{alternative}": learner.value(vector) for alternative, vector in features.items()},
        **{f"pending_{p.lower()}": sum(i.priority == p for i in pending.values()) for p in PRIORITIES},
        **{f"overdue_{p.lower()}": sum(i.priority == p and i.deadline < snapshot.time for i in pending.values())
           for p in PRIORITIES},
        "available_responders": sum(r.status == "available" for r in snapshot.responders),
        "dispatchable_responders": sum(r.can_dispatch for r in snapshot.responders),
        "on_duty_responders": sum(r.on_duty for r in snapshot.responders),
        "additional_incidents": "|".join(team.incident_id for team in extra),
        "additional_priorities": "|".join(pending[team.incident_id].priority for team in extra),
        "additional_required_capabilities": "|".join(
            ";".join(sorted(pending[team.incident_id].required_capabilities)) for team in extra),
        "projected_additional_occupation_responder_seconds": fsum(
            len(team.members) * team.occupation_time for team in extra),
        "remaining_dispatchable_skill_providers": json.dumps(remaining, sort_keys=True),
    }


def evaluate_policy(day, policy, output, loaded):
    """Run one frozen policy once and use independent replay for exported metrics."""
    start = perf_counter()
    actions, decisions = None, []
    strict = policy.name == "csp_strict"
    routing = {key: ROUTING[key] for key in ("routing_policy", "blocked_threshold")}
    episode = None
    if policy.original:
        allocator = CspTeamAllocator(deterministic_work_limit=SOLVER["deterministic_work_limit"],
                                     memo=day._allocation_memo)
        result = simulate_teams(day.scenario, day.graph, allocator, strict_deadlines=strict,
                                route_planner=day._router(), reporting="report")
    else:
        chooser = None
        if loaded is not None:
            _, learner, rewards = loaded
            captured = []

            def trace(features, action):
                captured[:] = [(features, action)]

            episode = LearningEpisode(learner, day.scenario.shifts, rewards, None, training=False, trace=trace)

            def chooser(snapshot, options):
                action = episode.choose(snapshot, options)
                if action != "preserve":
                    features, _ = captured[0]
                    decisions.append(optional_decision(snapshot, options, features, action, learner))
                return action

        allocator = LateAdmissionAllocator(
            "preserve" if chooser else policy.name, deterministic_work_limit=SOLVER["deterministic_work_limit"],
            optional_work_limit=OPTIONAL_WORK, chooser=chooser, memo=day._allocation_memo,
        )
        result = simulate_late_admission(day.scenario, day.graph, allocator, route_planner=day._router(),
                                         reporting="report", episode_observer=episode)
        actions = {action: sum(record.selected_action == action for record in allocator.late_admission_decisions)
                   for action in ACTIONS}
        if episode is not None:
            expected = loaded[2].score(summarize(result))
            if not episode.done or abs(episode.rewards.total - expected) > 1e-8:
                raise ValueError("Frozen episode and outcome rewards disagree")

    config = {**ROUTING, **SOLVER, "optional_work_limit": None if policy.original else OPTIONAL_WORK,
              "allocator": policy.name, "frozen_model": str(policy.model) if policy.model else None}
    replay = write_outputs(day.scenario, result, output, team_plan=True, configuration=config,
                           **routing)["validation"]
    incidents = {incident.id: incident for incident in day.scenario.incidents}
    arrivals = {team["incident_id"]: team["arrival_time"] for team in replay["teams"]}
    samples = []
    for team in replay["teams"]:
        incident = incidents[team["incident_id"]]
        samples.append({"incident_id": incident.id, "priority": incident.priority,
                        "response_seconds": team["arrival_time"] - incident.timestamp,
                        "on_time": team["on_time"],
                        "lateness_seconds": max(0., team["arrival_time"] - incident.deadline)})
    if decisions:
        by_incident = defaultdict(list)
        for row in replay["assignments"]:
            by_incident[row["incident_id"]].append(ReplayedAssignment(**row))
        for decision in decisions:
            ids = decision["additional_incidents"].split("|")
            workload = summarize_timeline(
                [incidents[key] for key in ids], {key: arrivals[key] for key in ids},
                [assignment for key in ids for assignment in by_incident[key]],
                shifts=day.scenario.shifts, initial_busy=(),
            ).workload
            decision["actual_additional_overtime_responder_seconds"] = workload.overtime_seconds
    return {"statistics": replay["statistics"], "runtime": asdict(result.team_report.runtime),
            "wall_seconds": perf_counter() - start, "actions": actions,
            "optional_decisions": decisions, "performance_samples": samples}


def raw_entry(spec, day, policy, output, *, preserve=None):
    loaded = load_checkpoint(policy.model) if policy.model else None
    model = loaded[0] if loaded is not None else None
    if model is not None and model["optional_work_limit"] != OPTIONAL_WORK:
        raise ValueError(f"{policy.model} uses a different optional work limit")
    alias = bool(model is not None and model["best_round"] == 0 and not any(model["weights"]))
    key = signature([spec.input_signature, spec.seed, spec.split, spec.index, spec.scale, policy.name,
                     model, ROUTING, SOLVER, OPTIONAL_WORK, implementation_signature()])
    raw = output / "result.json"
    if output.exists():
        record = read_json(raw)
        checksum = record.pop("result_digest")
        files_match = all(digest((output / name).read_bytes()) == checksum
                          for name, checksum in record["export_hashes"].items())
        if (signature(record) != checksum or record["signature"] != key or not files_match
                or (alias and record.get("reused_from") != preserve["signature"])):
            raise ValueError(f"Incompatible evaluation output at {output}. Use --reproduce or preserve it elsewhere.")
        print(f"Reusing  {spec.path.name}  {policy.name}", flush=True)
        return record

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{policy.name}-", dir=output.parent))
    print(f"Evaluating  seed {spec.seed}  day {spec.index + 1}  scale {spec.scale}  {policy.name}", flush=True)
    if alias:
        # All available actions score zero. Frozen ties take the first action, preserve.
        record = {**preserve, "reused_from": preserve["signature"],
                  "export_hashes": {}, "wall_seconds": None, "runtime": None}
    else:
        record = evaluate_policy(day, policy, staging, loaded)
        record["export_hashes"] = {name: digest((staging / name).read_bytes())
                                   for name in ("config.json", "plan.json", "statistics.txt")}
    record.update(signature=key, policy=policy.name, model=model, model_path=portable_path(policy.model) if policy.model else None,
                  scenario=spec.path.name, generator_seed=spec.seed, evaluation_split=spec.split,
                  demand_scale=spec.scale, day_index=spec.index, input_signature=spec.input_signature)
    save_json(staging / "result.json", {**record, "result_digest": signature(record)})
    staging.rename(output)
    return record


def evaluate_day(spec, policies, output):
    day = Day.load(spec.path)
    result = []
    for policy in policies:
        location = output / "raw" / f"seed-{spec.seed}" / f"scale-{spec.scale:g}" / spec.path.name / policy.name
        preserve = next((entry for entry in result if entry["policy"] == "preserve"), None)
        result.append(raw_entry(spec, day, policy, location, preserve=preserve))
    return result


def compare(days, policies, output, workers):
    if workers == 1:
        return [r for day in days for r in evaluate_day(day, policies, output)]
    by_day, failures = {}, []
    with ProcessPoolExecutor(max_workers=min(len(days), workers), mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(evaluate_day, day, policies, output): index for index, day in enumerate(days)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                by_day[index] = future.result()
            except Exception as error:
                message = f"{days[index].path}: {error}"
                print(message, flush=True)
                failures.append(message)
    if failures:
        raise RuntimeError(f"{len(failures)} scenario worker(s) failed. Completed policy exports were retained.")
    return [entry for index in range(len(days)) for entry in by_day[index]]


def summarize_records(records):
    samples = [sample for record in records for sample in record["performance_samples"]]
    response = sorted(sample["response_seconds"] for sample in samples)
    timely = [sample["response_seconds"] for sample in samples if sample["on_time"]]
    late = [sample["lateness_seconds"] for sample in samples if not sample["on_time"]]
    stats = [r["statistics"] for r in records]
    priority = {p: {k: sum(row["priority_outcomes"][p][k] for row in stats)
                    for k in ("released", "on_time", "late", "unhandled")} for p in PRIORITIES}
    total = sum(row["total_incidents"] for row in stats)

    def complete_sum(values):
        return fsum(values) if all(value is not None for value in values) else None

    workload = {key: complete_sum([row["workload"][key] for row in stats])
                for key in ("occupied_seconds", "overtime_seconds", "late_incident_seconds", "scheduled_seconds",
                            "occupied_on_duty_seconds")}
    template = records[0]
    model = template["model"]
    reward_name = (next((name for name, table in REWARDS.items() if table == model["rewards"]), "custom")
                   if model else None)
    return {
        "policy": template["policy"], "configuration": template["policy"],
        "evaluation_split": template["evaluation_split"],
        "generator_seed": template["generator_seed"] if len({r["generator_seed"] for r in records}) == 1 else None,
        "demand_scale": template["demand_scale"], "scenario_count": len(records),
        **(fit_metadata(model) if model else {}),
        "round_zero_reference": model["best_round"] == 0 if model else None,
        "model_file": template["model_path"], **ROUTING, **SOLVER, "solver_workers": 1, "solver_seed": 0,
        "response_scale": 1000, "deadline_policy": "strict" if template["policy"] == "csp_strict" else "allow_late",
        "allocation_architecture": "original_csp" if template["policy"] in FIXED[:2] else "anchored",
        "reward_configuration": reward_name,
        "optional_work_limit": None if template["policy"] in FIXED[:2] else OPTIONAL_WORK,
        "total_incidents": total, "handled": len(response), "on_time": len(timely), "late": len(late),
        "unhandled": total - len(response), "on_time_percent_all": 100 * len(timely) / total if total else None,
        "average_response_seconds": mean(response) if response else None,
        "on_time_average_response_seconds": mean(timely) if timely else None,
        "p90_response_seconds": response[ceil(.9 * len(response)) - 1] if response else None,
        "mean_lateness_seconds": mean(late) if late else None,
        **{f"{p.lower()}_{k}": value for p, metrics in priority.items() for k, value in metrics.items()},
        "original_reward": score(priority, REWARDS["original"]),
        "critical36_reward": score(priority, REWARDS["critical36"]),
        "configured_reward": score(priority, model["rewards"]) if model else None,
        **{key.removesuffix("_seconds") + "_responder_hours": value / HOURS if value is not None else None
           for key, value in workload.items()},
        "utilization_percent": (100 * workload["occupied_on_duty_seconds"] / workload["scheduled_seconds"]
                                if workload["scheduled_seconds"] and workload["occupied_on_duty_seconds"] is not None
                                else None),
        **{f"action_{action}": (sum(r["actions"][action] for r in records)
                               if all(r["actions"] is not None for r in records) else None) for action in ACTIONS},
        "summed_policy_wall_seconds": complete_sum([r["wall_seconds"] for r in records]),
        "reused_preserve_reference": bool(template.get("reused_from")),
    }


def group_rows(records, *keys):
    groups = defaultdict(list)
    for record in records:
        groups[tuple(record[key] for key in keys)].append(record)
    return [summarize_records(group) for group in groups.values()]


def paired_rows(rows):
    by_day = defaultdict(dict)
    for row in rows:
        day = row["generator_seed"], row["day_index"], row["demand_scale"]
        if row["policy"] in by_day[day]:
            raise ValueError(f"Duplicate policy on paired day {day}")
        by_day[day][row["policy"]] = row
    pairs = []
    for (seed, index, scale), policies in by_day.items():
        for policy, learned in policies.items():
            if policy in FIXED:
                continue
            for reference in FIXED:
                fixed = policies[reference]
                pairs.append({
                    "generator_seed": seed, "day_index": index, "scenario": learned["scenario"],
                    "demand_scale": scale, "evaluation_split": learned["evaluation_split"],
                    "policy": policy, "reference": reference,
                    **{metric + "_delta": learned[metric] - fixed[metric]
                       for metric in ("critical_on_time", "original_reward", "critical36_reward", "handled",
                                      "on_time", "late", "unhandled", "overtime_responder_hours")},
                })
    return pairs


def variation(pairs):
    groups = defaultdict(list)
    for row in pairs:
        groups[(row["policy"], row["reference"], None, row["demand_scale"])].append(row)
        groups[(row["policy"], row["reference"], row["generator_seed"], row["demand_scale"])].append(row)
    result = []
    for (policy, reference, seed, scale), rows in groups.items():
        for metric in (key for key in rows[0] if key.endswith("_delta")):
            values = [row[metric] for row in rows]
            direction = (1 if metric in ("critical_on_time_delta", "original_reward_delta",
                                         "critical36_reward_delta", "handled_delta", "on_time_delta")
                         else -1 if metric == "unhandled_delta" else None)
            result.append({"policy": policy, "reference": reference, "generator_seed": seed, "demand_scale": scale,
                           "metric": metric, "days": len(values), "mean_delta": mean(values),
                           "sample_stddev": stdev(values) if len(values) > 1 else None,
                           "minimum": min(values), "maximum": max(values),
                           "increased": sum(v > 0 for v in values), "decreased": sum(v < 0 for v in values),
                           "improved": sum(v * direction > 0 for v in values) if direction else None,
                           "matched": sum(v == 0 for v in values),
                           "worsened": sum(v * direction < 0 for v in values) if direction else None})
    return result


def evaluation_report(number, records, output, *, summary=None):
    prefix = f"experiment{number}"

    def write(name, rows, columns=()):
        path = summary if summary is not None and name == experiment_name(number) else output / f"{name}.csv"
        save_csv(path,
                 [{"experiment": experiment_name(number), **row} for row in rows], ("experiment", *columns))

    daily = [{**summarize_records([r]), "scenario": r["scenario"], "day_index": r["day_index"],
              "input_signature": r["input_signature"]} for r in records]
    aggregate = group_rows(records, "demand_scale", "policy")
    per_seed = group_rows(records, "demand_scale", "generator_seed", "policy")
    for rows in (daily, aggregate, per_seed):
        def key(row):
            return row["generator_seed"], row["demand_scale"], row.get("day_index")

        anchors = {key(row): row["critical_on_time"] for row in rows if row["policy"] == "preserve"}
        for row in rows:
            delta = row["critical_on_time"] - anchors[key(row)]
            row["critical_on_time_delta_vs_preserve"] = delta
            row["meets_preserve_critical_floor_on_this_split"] = delta >= 0
    write(experiment_name(number), aggregate)
    write(f"{prefix}_per_day", daily)
    if number == 7:
        write(f"{prefix}_per_seed", per_seed)
    categories = [("aggregate", aggregate), ("per_seed", per_seed), ("per_day", daily)]
    keys = ("policy", "generator_seed", "demand_scale", "scenario", "day_index", "evaluation_split")
    write(f"{prefix}_priority", [
        {"group": group, **{k: row.get(k) for k in keys}, "priority": p,
         **{k: row[f"{p.lower()}_{k}"] for k in ("released", "on_time", "late", "unhandled")}}
        for group, rows in categories for row in rows for p in PRIORITIES])
    write(f"{prefix}_workload", [
        {"group": group, **{k: row.get(k) for k in keys},
         **{k: v for k, v in row.items() if k.endswith("_responder_hours") or k == "utilization_percent"}}
        for group, rows in categories for row in rows])
    decisions = [{"policy": r["policy"], "scenario": r["scenario"], "generator_seed": r["generator_seed"],
                  "day_index": r["day_index"], "demand_scale": r["demand_scale"], **d}
                 for r in records for d in r["optional_decisions"]]
    write(f"{prefix}_optional_decisions", decisions, ("policy", "scenario", "simulation_seconds", "selected_action"))
    pairs = paired_rows(daily)
    write(f"{prefix}_paired_differences", pairs)
    write(f"{prefix}_variability", variation(pairs))
    save_json(output / "evaluation.json", records)
    for row in aggregate:
        print(f'{row["policy"]:16} scale {row["demand_scale"]:g}  handled {row["handled"]:5}  '
              f'Critical on time {row["critical_on_time"]:4}  original reward {row["original_reward"]:9.2f}  '
              f'overtime {row["overtime_responder_hours"]:.2f} responder-hours', flush=True)
