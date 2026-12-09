"""Approval-gated paired development comparison of spatial relocation heuristics."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from math import fsum
from multiprocessing import get_context
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np

from emergency_response.allocation import CspTeamAllocator
from emergency_response.learning.relocation.coverage import Coverage, fit_demand
from emergency_response.learning.relocation.learner import Rewards
from emergency_response.learning.relocation.policy import heuristic
from emergency_response.learning.relocation.training import ROAD_CONFIG, SOLVER, Day, aggregate
from emergency_response.outputs import make_plan, make_relocations
from emergency_response.plan_validation import validate_plan
from emergency_response.project_paths import PART2_GENERATED, portable_path
from emergency_response.relocation import STAY, RelocationSession, RelocationSettings, TravelTimes, district
from emergency_response.simulation import simulate_teams
from emergency_response.statistics import summarize, summarize_relocation
from experiments.late_admission.common import ensure_dataset, read_json, save_csv, save_json

from .geometry import representations
from .prediction import history_model, normalized, recent_counts
from .workflow import NAME as ANALYSIS, OUTPUT

NAME = "experiment8_spatial_heuristic"
POLICIES = ("strict", "original", "uniform_grid_3x3", "recent_district")
SEEDS = (1993, 2081)
THRESHOLD = 0.02


def demand_weights(incidents, now, region, history):
    uniform = [1 / len(region.staging)] * len(region.staging)
    weights = []
    incident_list = tuple(incidents)
    for category, seconds in (("critical", 3600), ("all", 1800)):
        counts = recent_counts(incident_list, now, seconds, region.assignment, category)
        prior = history[category]
        recent = normalized(np.array([counts[area] for area in region.staging]), uniform)
        weights.append([(a + b) / 2 for a, b in zip(prior, recent, strict=True)])
    return weights


class SpatialCoverage(Coverage):
    """Reuse the original single-site coverage calculation and weight its results."""

    def __init__(self, demand, times, settings, shifts, region, history):
        super().__init__(demand, times, settings, shifts)
        self.region, self.history = region, history
        self.sites = [Coverage(demand, times, replace(settings, staging=(site,)), shifts)
                      for site in region.staging.values()]

    def options(self, snapshot, actions, ongoing):
        scores = [site.options(snapshot, actions, ongoing) for site in self.sites]
        weights = demand_weights((view.incident for view in snapshot.incidents), snapshot.time,
                                 self.region, self.history) if self.history is not None else None
        return {action: tuple(
            fsum(site[action][i] * weights[i][j] for j, site in enumerate(scores))
            if weights is not None else fsum(site[action][i] for site in scores) / len(scores)
            for i in range(2)) for action in actions}


def evaluation(path, history_paths, capability_paths, policy, *, simulator=simulate_teams):
    start = perf_counter()
    cities = {}
    day = Day.load(path, cities=cities)
    training = [Day.load(path, cities=cities).scenario.incidents for path in history_paths]
    demand = fit_demand(("training", Day.load(path, cities=cities).scenario.incidents)
                        for path in capability_paths)
    settings, rewards, times = RelocationSettings(), Rewards(), TravelTimes(day.graph)
    shifts = day.scenario.shifts
    session = None
    origin_reductions = [0, 0]
    if policy != "strict":
        districts, grid, *_ = representations(day.scenario.nodes, times, settings.staging)
        if policy == "original":
            coverage = Coverage(demand, times, settings, shifts)
        else:
            region = districts if policy == "recent_district" else grid
            history = None
            if policy == "recent_district":
                categories = ("critical", "all")
                pooled, _, _ = history_model(training, region, categories)
                history = dict(zip(categories, pooled, strict=True))
            coverage = SpatialCoverage(demand, times, settings, shifts, region, history)
        nodes = {node.id: node for node in day.scenario.nodes}
        origin_sites = [Coverage(demand, times, replace(settings, staging=(site,)), shifts)
                        for site in settings.staging]

        def choose(snapshot, actions, ongoing):
            action = heuristic(snapshot, actions, ongoing, coverage, THRESHOLD)
            if action is not STAY:
                mover = next(r for r in snapshot.responders if r.id == action[0])
                origin = origin_sites[district(nodes[mover.location])]
                before_after = origin.options(snapshot, {STAY: None, action: actions[action]}, ongoing)
                for i in range(2):
                    origin_reductions[i] += before_after[action][i] < before_after[STAY][i] - 1e-12
            return action

        session = RelocationSession(settings, choose, times=times)
    solver = CspTeamAllocator(deterministic_work_limit=SOLVER["deterministic_work_limit"],
                              memo=day._allocation_memo)
    result = simulator(day.scenario, day.graph, solver, strict_deadlines=True,
                            route_planner=day._router(), reporting="summary", relocation=session)
    stats = summarize(result)
    moves = () if session is None else result.relocations
    workload = summarize_relocation(stats.workload, moves, day.scenario.roads)
    replay = validate_plan(day.scenario, make_plan(result), team_plan=True, **ROAD_CONFIG,
                           relocation_settings=settings if session else None,
                           relocations=make_relocations(result) if session else None)
    if not replay.valid or replay.statistics != stats or (session and replay.relocation_workload != workload):
        raise ValueError(f"Independent replay disagreed for {policy} on {path}")
    critical = stats.priority_outcomes["Critical"]
    return {
        "scenario": portable_path(path), "policy": policy, "released": stats.total_incidents,
        "handled": stats.handled, "critical_on_time": critical.on_time,
        "critical_handled": critical.on_time + critical.late, "on_time": stats.completed_on_time,
        "late": stats.completed_late, "unhandled": stats.unhandled,
        "mean_response_seconds": stats.average_response_seconds,
        "mean_critical_response_seconds": critical.mean_response_seconds,
        "overtime_seconds": stats.workload.overtime_seconds, "scheduled_seconds": stats.workload.scheduled_seconds,
        "reward": rewards.total(stats, workload.relocation_seconds), **asdict(workload),
        "origin_critical_decrease": origin_reductions[0], "origin_overall_decrease": origin_reductions[1],
        "decisions": dict(session.counts) if session else {}, "rejected": dict(session.rejected) if session else {},
        "decision_seconds": session.decision_seconds if session else 0,
        "wall_seconds": perf_counter() - start,
    }


def evaluate_day(task):
    seed, index, path, history_paths, capability_paths = task
    return [{"generator_seed": seed, "day_index": index, **evaluation(path, history_paths, capability_paths, policy)}
            for policy in POLICIES]


def gate():
    details = OUTPUT / "details" / ANALYSIS
    manifest = read_json(details / "analysis-manifest.json")
    with (details / "matched-comparison.csv").open(newline="", encoding="utf-8") as stream:
        gains = {r["category"]: float(r["gain_over_best_static_pp"]) for r in csv.DictReader(stream)
                 if r["cohort"] == "confirmation" and r["representation"] == "district"}
    with (details / "district-five-minute-lead.csv").open(newline="", encoding="utf-8") as stream:
        lead = list(csv.DictReader(stream))
    for category in ("all", "critical"):
        scores = {r["method"]: float(r["capture_percent"]) for r in lead if r["category"] == category}
        if gains.get(category, 0) <= 0 or scores["half_history_half_recent"] <= max(
                20, *(scores[m] for m in ("uniform_regions", "historical", "historical_clock"))):
            raise ValueError("Experiment 7 did not confirm useful district demand after a travel delay")
    return manifest


def prepare_days(manifest, logs):
    history, capability_history = [], []
    for row in manifest["cohorts"]["history"]:
        seed = row["seed"]
        specs = ensure_dataset(PART2_GENERATED / "Relocation" / f"seed-{seed}-training",
                               seed, {"training": 4}, 1.0, logs)
        spec = next(spec for spec in specs if spec.index == row["day"])
        if spec.input_signature != row["fingerprint"] or spec.split != "training":
            raise ValueError("Experiment 7 historical inputs have changed")
        history.append(spec.path)
        if seed in (311, 521):
            capability_history.append(spec.path)
    known = {row["fingerprint"] for rows in manifest["cohorts"].values() for row in rows}
    tasks, days = [], []
    for seed in SEEDS:
        for spec in ensure_dataset(PART2_GENERATED / "Relocation" / f"seed-{seed}-validation",
                                   seed, {"validation": 4}, 1.0, logs):
            if spec.input_signature in known:
                raise ValueError(f"Overlapping development scenario {spec.path}")
            known.add(spec.input_signature)
            days.append({"path": portable_path(spec.path), "fingerprint": spec.input_signature})
            tasks.append((seed, spec.index, spec.path, history, capability_history))
    return tasks, days, capability_history


def write_reports(details, summary, rows, days, manifest, capability_history):
    summaries = []
    for policy in POLICIES:
        group = [r for r in rows if r["policy"] == policy]
        row = {"policy": policy, "days": len(group), **aggregate(group)}
        for key in ("origin_critical_decrease", "origin_overall_decrease"):
            row[key] = sum(r[key] for r in group)
        handled = sum(r["critical_handled"] for r in group)
        row["mean_critical_response_seconds"] = fsum(
            r["mean_critical_response_seconds"] * r["critical_handled"] for r in group if r["critical_handled"]
        ) / handled if handled else None
        summaries.append(row)
    save_json(details / "per-day.json", rows)
    save_csv(details / "per-day.csv", [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in rows])
    paired = []
    metrics = ("critical_on_time", "on_time", "unhandled", "reward", "relocation_seconds",
               "overtime_seconds", "mean_response_seconds", "mean_critical_response_seconds")
    for group_start in range(0, len(rows), len(POLICIES)):
        group = rows[group_start:group_start + len(POLICIES)]
        for row in group[1:]:
            for baseline in group[:2]:
                if row["policy"] == baseline["policy"]:
                    continue
                paired.append({**{key: row[key] for key in ("generator_seed", "day_index", "policy")},
                               "baseline": baseline["policy"], **{
                                   f"delta_{metric}": row[metric] - baseline[metric]
                                   if row[metric] is not None and baseline[metric] is not None else None
                                   for metric in metrics}})
    save_csv(details / "paired-differences.csv", paired)
    save_json(details / "run.json", {"development_days": days, "history": manifest["cohorts"]["history"],
                                    "capability_history": [portable_path(path) for path in capability_history],
                                    "settings": asdict(RelocationSettings()), "reward": asdict(Rewards()),
                                    "routing": ROAD_CONFIG, "solver": SOLVER, "threshold": THRESHOLD})
    save_csv(summary, summaries)


def run(root, workers):
    manifest = gate()
    details = root / "details" / NAME
    summary = root / "summaries" / f"{NAME}.csv"
    if summary.exists() or (details / "run.json").exists():
        raise ValueError(f"Saved results already exist at {summary}. Use --reproduce.")
    tasks, days, capability_history = prepare_days(manifest, details / "logs")
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=get_context("spawn")) as pool:
        for group in pool.map(evaluate_day, tasks):
            rows.extend(group)
            print(f"Validated all four policies on seed {group[0]['generator_seed']} day {group[0]['day_index']}")
    write_reports(details, summary, rows, days, manifest, capability_history)
    print(f"Main CSV: {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", choices=["8"])
    parser.add_argument("--approve-comparison", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    if not args.approve_comparison or args.workers < 1:
        parser.error("Review Experiment 7 and use --approve-comparison with at least one worker.")
    try:
        root = OUTPUT
        if args.reproduce:
            parent = OUTPUT / "reproductions"
            parent.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix="experiment8-", dir=parent))
        run(root, args.workers)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
