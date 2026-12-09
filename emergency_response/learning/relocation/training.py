"""Run, train or freeze relocation using the strict emergency simulator."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
import json
from math import fsum, isclose
from multiprocessing import get_context
from pathlib import Path
from random import Random
from time import perf_counter

from ...allocation import CspTeamAllocator
from ...outputs import make_plan, make_relocations, write_outputs
from ...plan_validation import load_plan, validate_plan
from ...project_paths import portable_path
from ...relocation import RelocationSession, RelocationSettings, STAY, TravelTimes
from ...simulation import simulate_teams
from ...statistics import summarize, summarize_relocation
from ..late_admission.training import Day, ROUTING, SOLVER, load_splits, write_json
from .coverage import Coverage, HistoricalDemand, THRESHOLDS
from .learner import LearningDay, LinearQ, Rewards
from .policy import FEATURE_VERSION, feature_names, heuristic

ROAD_CONFIG = {key: ROUTING[key] for key in ("routing_policy", "blocked_threshold")}
_CITIES = {}
_TRAVEL = {}


@dataclass(frozen=True)
class Pilot:
    seed: int = 31
    rounds: int = 2
    alpha: float = 0.003
    gamma: float = 1.0
    epsilon_start: float = 0.30
    epsilon_end: float = 0.10
    exploration: str = "ordinary"
    feature_version: int = FEATURE_VERSION


class AuditedCoverage(Coverage):
    """Count properties of frozen choices using the same scored options."""

    def __init__(self, demand, times, settings, shifts):
        super().__init__(demand, times, settings, shifts)
        self.counts = Counter()

    def options(self, snapshot, actions, ongoing):
        self.scores = super().options(snapshot, actions, ongoing)
        return self.scores

    def track(self, choose, snapshot, actions, ongoing):
        action = choose(snapshot, actions, ongoing)
        if action is not STAY:
            critical, overall = self.scores[action]
            stay_critical, stay_overall = self.scores[STAY]
            self.counts["longest_trip"] += actions[action].route.seconds == max(
                move.route.seconds for move in actions.values() if move is not None)
            # A recomputed weighted fraction can differ only by float rounding.
            self.counts["critical_coverage_decreased"] += critical < stay_critical - 1e-12
            self.counts["overall_coverage_decreased"] += overall < stay_overall - 1e-12
        return action


def run_day(day, name, demand, settings, rewards, *, model=None, training=False,
            epsilon=0.0, rng=None, threshold=0.02, output=None, exploration="ordinary",
            audit_moves=False, saved_plan=None):
    """Use one independent day and validate it, including unsaved training plans."""
    started = perf_counter()
    if name not in ("strict", "static", "heuristic", "learned", "stay"):
        raise ValueError(f"Unknown relocation policy: {name}")
    observer = session = audited = None
    if name != "strict":
        if day.graph not in _TRAVEL:
            _TRAVEL[day.graph] = TravelTimes(day.graph)
        times = _TRAVEL[day.graph]
        coverage_type = AuditedCoverage if audit_moves and name in ("heuristic", "learned") else Coverage
        coverage = coverage_type(demand, times, settings, day.scenario.shifts)
        chooser = lambda snapshot, actions, ongoing: STAY
        if name == "heuristic":
            chooser = partial(heuristic, coverage=coverage, threshold=threshold)
        elif name == "learned":
            observer = LearningDay(model, coverage, rewards, day.scenario.shifts,
                                   training=training, epsilon=epsilon, rng=rng, exploration=exploration)
            chooser = observer.choose
        elif name == "static":
            home = {r.id: min(settings.staging, key=lambda node: times.seconds(r.start_location, node))
                    for r in day.scenario.responders}

            def chooser(snapshot, actions, ongoing):
                returns = (a for a in actions if a is not STAY and home[a[0]] == a[1])
                return min(returns, key=lambda a: actions[a].route.seconds, default=STAY)
        if isinstance(coverage, AuditedCoverage):
            audited = coverage
            chooser = partial(coverage.track, chooser)
        session = RelocationSession(settings, chooser, times=times, observer=observer)
    allocator = CspTeamAllocator(deterministic_work_limit=SOLVER["deterministic_work_limit"],
                                 memo=day._allocation_memo)
    result = simulate_teams(day.scenario, day.graph, allocator, strict_deadlines=True,
                            route_planner=day._router(), reporting="summary", relocation=session)
    stats = summarize(result)
    moves = () if session is None else result.relocations
    workload = summarize_relocation(stats.workload, moves, day.scenario.roads)
    points = rewards.total(stats, workload.relocation_seconds)
    if observer is not None and not isclose(observer.total, points, abs_tol=1e-10):
        raise ValueError("Completion and relocation rewards disagree with replayable totals")
    if output is None:
        plan = make_plan(result)
        relocations = make_relocations(result) if session else None
        if saved_plan is not None and (plan != load_plan(saved_plan / "plan.json") or
                (session is not None and relocations != load_plan(saved_plan / "relocations.json"))):
            raise ValueError(f"Frozen replay differs from saved Experiment 3 plans: {saved_plan}")
        replay = validate_plan(day.scenario, plan, team_plan=True, **ROAD_CONFIG,
                               relocation_settings=settings if session else None, relocations=relocations)
        if (not replay.valid or replay.statistics != stats
                or (session and replay.relocation_workload != workload)):
            raise ValueError(f"Independent replay disagrees on {day.scenario.directory}")
    else:
        write_outputs(day.scenario, result, output, team_plan=True, **ROAD_CONFIG,
                      configuration={**ROUTING, **SOLVER, "allocator": "strict_csp",
                                     "relocation_policy": name, "relocation_reward": asdict(rewards),
                                     "heuristic_threshold": threshold},
                      relocation_settings=settings if session else None)
    return {
        "scenario": portable_path(day.scenario.directory), "policy": name,
        "reward": points, "normalized_reward": points / rewards.scale,
        "critical_on_time": stats.priority_outcomes["Critical"].on_time,
        "on_time": stats.completed_on_time, "late": stats.completed_late,
        "unhandled": stats.unhandled, "released": stats.total_incidents, "handled": stats.handled,
        "mean_response_seconds": stats.average_response_seconds,
        "p90_response_seconds": stats.p90_response_seconds,
        "on_time_mean_response_seconds": stats.on_time_average_response_seconds,
        "overtime_seconds": stats.workload.overtime_seconds or 0.0,
        "scheduled_seconds": stats.workload.scheduled_seconds,
        **asdict(workload), "unavailable_seconds": workload.relocation_seconds,
        "decisions": dict(session.counts) if session else {},
        "rejected": dict(session.rejected) if session else {},
        "decision_seconds": session.decision_seconds if session else 0.0,
        "learning": observer.diagnostics() if observer else {},
        **({"move_diagnostics": dict(audited.counts) if audited else {}} if audit_moves else {}),
        "runtime": asdict(result.team_report.runtime),
        "wall_seconds": perf_counter() - started,
        "priorities": {p: asdict(value) for p, value in stats.priority_outcomes.items()},
    }


def _frozen_day(task):
    path, policies, demand, settings, rewards, weights, version, threshold, output, audit_moves, saved = task
    day = Day.load(path, cities=_CITIES)
    learner = None if weights is None else LinearQ(weights=weights, feature_version=version)
    return [run_day(day, name, demand, settings, rewards, model=learner, threshold=threshold,
                    output=output / f"{index}-{name}" if output else None, audit_moves=audit_moves,
                    saved_plan=saved)
            for index, name in enumerate(policies)]


def frozen(paths, policies, demand, settings, rewards, *, weights=None, threshold=0.02, workers=1,
           output=None, audit_moves=False, saved_plans=None, feature_version=FEATURE_VERSION):
    """Evaluate immutable weights. Worker completion order cannot change report order."""
    if type(workers) is not int or workers < 1:
        raise ValueError("Use at least one frozen evaluation worker")
    if saved_plans is not None and (len(policies) != 1 or len(saved_plans) != len(paths) or output is not None):
        raise ValueError("Verify one frozen policy against one saved plan directory per day")
    tasks = [(path, policies, demand, settings, rewards, weights, feature_version, threshold,
              output / f"day-{i+1:02d}" if output else None, audit_moves,
              saved_plans[i] if saved_plans is not None else None) for i, path in enumerate(paths)]
    if not tasks:
        raise ValueError("Frozen evaluation needs at least one scenario")
    if workers == 1:
        return [row for task in tasks for row in _frozen_day(task)]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=get_context("spawn")) as pool:
        return [row for group in pool.map(_frozen_day, tasks) for row in group]


def aggregate(rows):
    if not rows:
        raise ValueError("Cannot aggregate an empty policy")
    total = ("released", "handled", "critical_on_time", "on_time", "late", "unhandled", "moves",
             "relocation_seconds", "relocation_distance", "incident_seconds", "total_occupied_seconds",
             "overtime_seconds", "decision_seconds", "wall_seconds", "reward")
    result = {key: fsum(row[key] for row in rows) for key in total}
    result["unavailable_seconds"] = result["relocation_seconds"]
    result["scheduled_seconds"] = (fsum(row["scheduled_seconds"] for row in rows)
                                   if all(row["scheduled_seconds"] is not None for row in rows) else None)
    result["utilization_percent"] = (100 * fsum(row["occupied_on_duty_seconds"] for row in rows)
                                     / result["scheduled_seconds"] if result["scheduled_seconds"] else None)
    result["mean_response_seconds"] = (fsum(row["mean_response_seconds"] * row["handled"]
                                            for row in rows if row["handled"]) / result["handled"]
                                       if result["handled"] else None)
    for key in ("decisions", "rejected"):
        for field in sorted(set().union(*(row[key] for row in rows))):
            result[f"{key}_{field}"] = sum(row[key].get(field, 0) for row in rows)
    return result


def rank(row):
    response = row["mean_response_seconds"]
    return (row["critical_on_time"], row["on_time"], -row["relocation_seconds"],
            -row["overtime_seconds"], -response if response is not None else -float("inf"))


def fit(training, validation, demand, settings, rewards, configuration, *, threshold, workers, output,
        reference=None, audit_moves=False, save_round=None):
    """Sequential online fitting and frozen per-round comparisons on separate days."""
    if (not training or not validation or set(training) & set(validation)
            or len(set(training)) != len(training) or len(set(validation)) != len(validation)
            or configuration.rounds < 1):
        raise ValueError("Need distinct training and validation cohorts and at least one training round")
    if not 0 <= configuration.epsilon_end <= configuration.epsilon_start <= 1:
        raise ValueError("Use 0 <= epsilon end <= epsilon start <= 1")
    output.mkdir(parents=True, exist_ok=True)
    threshold = float(threshold)
    learner = LinearQ(alpha=configuration.alpha, gamma=configuration.gamma,
                      feature_version=configuration.feature_version)
    order_rng, exploration_rng = Random(configuration.seed), Random(configuration.seed + 1)
    if reference is None:
        reference = frozen(validation, ("strict", "heuristic"), demand, settings, rewards, threshold=threshold,
                           workers=workers, output=output / "reference-plans", audit_moves=audit_moves)
    baselines = [{"policy": name, "training_round": 0, "eligible": True, **aggregate(
        [row for row in reference if row["policy"] == name])} for name in ("strict", "heuristic")]
    floor = max(row["critical_on_time"] for row in baselines)
    winner = max(baselines, key=rank)
    metadata = {
        "strategy": "relocation", "feature_version": learner.feature_version, "features": learner.feature_names,
        "feature_count": len(learner.feature_names),
        "coverage_thresholds": THRESHOLDS, "demand": demand.blocks, "settings": asdict(settings),
        "rewards": asdict(rewards), "training": asdict(configuration), "threshold": threshold,
        "routing": ROUTING, "solver": SOLVER, "training_inputs": [portable_path(p) for p in training],
        "validation_inputs": [portable_path(p) for p in validation], "critical_floor": floor,
        "training_day_order": [],
    }
    rounds, history = [], []
    days = [Day.load(path, cities=_CITIES) for path in training]
    number = len(days) * configuration.rounds
    for training_round in range(1, configuration.rounds + 1):
        order = days.copy()
        order_rng.shuffle(order)
        metadata["training_day_order"].append([portable_path(day.scenario.directory) for day in order])
        train_rows = []
        for i, day in enumerate(order):
            step = (training_round - 1) * len(days) + i
            epsilon = configuration.epsilon_start + (
                configuration.epsilon_end - configuration.epsilon_start) * step / max(1, number - 1)
            row = run_day(day, "learned", demand, settings, rewards, model=learner,
                          training=True, epsilon=epsilon, rng=exploration_rng, threshold=threshold,
                          exploration=configuration.exploration)
            train_rows.append({**row, "epsilon": epsilon})
            print(f"Training round {training_round} | {i+1}/{len(days)} | {row['scenario']}", flush=True)
        validated = frozen(validation, ("learned",), demand, settings, rewards, weights=learner.weights,
                           threshold=threshold, workers=workers, output=output / f"round-{training_round}-plans",
                           audit_moves=audit_moves, feature_version=learner.feature_version)
        row = {"policy": "learned", "training_round": training_round, **aggregate(validated)}
        row["eligible"] = row["critical_on_time"] >= floor
        row.update(training_reward=fsum(item["reward"] for item in train_rows),
                   mean_abs_td=(fsum(item["learning"]["mean_abs_td"] * item["learning"]["updates"]
                                    for item in train_rows) /
                                max(1, sum(item["learning"]["updates"] for item in train_rows))),
                   max_abs_td=max(item["learning"]["max_abs_td"] for item in train_rows),
                   weight_norm=train_rows[-1]["learning"]["weight_norm"],
                   **{key: sum(item["learning"].get(key, 0) for item in train_rows)
                      for key in ("forced_stay", "greedy_stay", "greedy_move", "explore_stay", "explore_move")})
        rounds.append((row, tuple(learner.weights)))
        history.append({"training_round": training_round, "training": train_rows, "validation": validated})
        if row["eligible"] and rank(row) > rank(winner):
            winner = row
        if save_round is not None:
            save_round(row, learner.weights, metadata)
    write_json(output / "history.json", {"reference": reference, "rounds": history})
    return baselines, rounds, winner, metadata


def load_checkpoint(path):
    model = json.loads(path.read_text(encoding="utf-8"))
    version = model.get("feature_version")
    names = feature_names(version)
    training = model.get("training", {})
    if (model.get("strategy") != "relocation"
            or tuple(model.get("features", ())) != names
            or model.get("feature_count", len(names) if version == FEATURE_VERSION else None) != len(names)
            or (version != FEATURE_VERSION and "gamma" not in training)
            or training.get("feature_version", version) != version or model["routing"] != ROUTING
            or model["solver"] != SOLVER or model["coverage_thresholds"] != THRESHOLDS):
        raise ValueError("Incompatible relocation checkpoint feature or runtime configuration")
    learner = LinearQ(weights=model["weights"], feature_version=version,
                      alpha=training.get("alpha", .003), gamma=training.get("gamma", 1.0))
    return (HistoricalDemand(model["demand"]), RelocationSettings(**model["settings"]),
            Rewards(**model["rewards"]), learner, model["threshold"])


def load_model(path):
    """Keep the original weights-only reader for historical callers."""
    demand, settings, rewards, learner, threshold = load_checkpoint(path)
    return demand, settings, rewards, learner.weights, threshold


def main():
    parser = argparse.ArgumentParser(description="Frozen relocation comparison on a validation manifest")
    parser.add_argument("command", choices=("evaluate",))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--days", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        demand, settings, rewards, learner, threshold = load_checkpoint(args.model)
        days = load_splits(args.days)["validation"]
        if not days:
            raise ValueError("Use a manifest containing validation days")
        args.output.mkdir(parents=True, exist_ok=False)
        rows = frozen(days, ("strict", "static", "heuristic", "learned"), demand, settings, rewards,
                      weights=learner.weights, feature_version=learner.feature_version, threshold=threshold,
                      workers=args.workers, output=args.output / "plans")
        totals = {name: aggregate([row for row in rows if row["policy"] == name])
                  for name in ("strict", "static", "heuristic", "learned")}
        write_json(args.output / "comparison.json", {"days": rows, "totals": totals})
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
