"""Train or evaluate the Part 2 linear dispatch policy on whole-day splits."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import csv
from dataclasses import asdict, dataclass, field, replace
import json
from math import hypot, isclose, isfinite
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from time import perf_counter

import ortools

from emergency_response.allocation import AllocationMemo
from emergency_response.bayesian import infer_scenario
from emergency_response.hmm import infer_traffic
from emergency_response.learning.late_admission.allocator import ACTIONS, LateAdmissionAllocator, simulate_late_admission
from emergency_response.learning.late_admission.learner import (FEATURE_NAMES, FEATURE_SCALES, FEATURE_VERSION, DispatchFeatures,
                                         LearningEpisode, LinearQ, RewardTable)
from emergency_response.loaders import load_scenario
from emergency_response.outputs import make_plan, write_outputs
from emergency_response.project_paths import portable_path
from emergency_response.plan_validation import validate_plan
from emergency_response.risk_routing import build_bayesian_graph
from emergency_response.statistics import summarize
from emergency_response.graph import Graph
from emergency_response.models import Scenario
from emergency_response.traffic_routing import TrafficRouter
from emergency_response.learning.late_admission.validation_cache import preserve_cache_file, read_preserve, write_preserve


ROUTING = {"routing_policy": "bayesian", "blocked_threshold": .2,
           "traffic_policy": "hmm-bounded", "max_extra_fraction": .05, "min_exposure_reduction": .10}
SOLVER = {"deterministic_work_limit": 1.0, "ortools_version": ortools.__version__}
SPLITS = ("training", "validation", "evaluation")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_splits(root):
    root = root.resolve()
    splits = {split: [] for split in SPLITS}
    seen = set()
    with (root / "splits.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if rows.fieldnames != ["scenario", "split"]:
            raise ValueError("Expected scenario,split in the generated split manifest")
        for row in rows:
            path = (root / row["scenario"]).resolve()
            split = row["split"]
            if split not in splits or path.parent != root or path in seen or not path.is_dir():
                raise ValueError(f"Invalid or duplicate scenario in the split manifest: {path}")
            seen.add(path)
            splits[split].append(path)
    return splits


def _copy_traffic(traffic):
    return {road: replace(belief, probabilities=belief.probabilities.copy()) for road, belief in traffic.items()}


@dataclass(frozen=True)
class Day:
    scenario: Scenario
    graph: Graph
    traffic: dict
    _routers: dict = field(default_factory=dict, repr=False, compare=False)
    _allocation_memo: AllocationMemo = field(default_factory=AllocationMemo, repr=False, compare=False)

    @classmethod
    def load(cls, path, *, cities=None):
        scenario = load_scenario(path, part2=True)
        if cities is None:
            cities = {}
        key = (scenario.nodes, scenario.roads, scenario.road_reports, tuple(scenario.traffic_history.items()),
               json.dumps(scenario.road_probabilities), json.dumps(scenario.traffic_probabilities),
               ROUTING["blocked_threshold"])
        if key in cities:
            city, graph, traffic, routers = cities[key]
            scenario = replace(
                scenario, nodes=city.nodes, roads=city.roads, road_reports=city.road_reports,
                responders=city.responders if scenario.responders == city.responders else scenario.responders,
                shifts=city.shifts if scenario.shifts == city.shifts else scenario.shifts,
            )
            return cls(scenario, graph, _copy_traffic(traffic), routers)
        graph = build_bayesian_graph(scenario, infer_scenario(scenario),
                                     blocked_threshold=ROUTING["blocked_threshold"])
        day = cls(scenario, graph.freeze(), infer_traffic(scenario))
        cities[key] = scenario, day.graph, _copy_traffic(day.traffic), day._routers
        return day

    def _router(self):
        extra, reduction = ROUTING["max_extra_fraction"], ROUTING["min_exposure_reduction"]
        # Numeric types matter to router validation (True compares equal to 1).
        key = (self.scenario.roads, type(extra), extra, type(reduction), reduction,
               tuple((road, json.dumps(belief.probabilities)) for road, belief in self.traffic.items()))
        if key not in self._routers:
            router = TrafficRouter(self.scenario.roads, self.traffic, policy="bounded",
                                   max_extra_fraction=extra, min_exposure_reduction=reduction)
            self._routers.clear()
            self._routers[key] = router
        return self._routers[key]


def run_day(day, policy, rewards, optional_work, *, learner=None, rng=None,
            training=False, epsilon=0.0, random_ties=False, trace=None, output=None, validated_plan=None):
    router = day._router()
    episode = None if learner is None else LearningEpisode(
        learner, day.scenario.shifts, rewards, rng, training=training, epsilon=epsilon,
        random_ties=random_ties, trace=trace)
    chooser = None if episode is None else episode.choose
    if chooser is None and policy == "preserve" and trace is not None:
        encoder = DispatchFeatures(day.scenario.shifts)

        def chooser(snapshot, options):
            trace(encoder.encode(snapshot, options), "preserve")
            return "preserve"

    allocator = LateAdmissionAllocator(
        policy if episode is None else "preserve",
        deterministic_work_limit=SOLVER["deterministic_work_limit"], optional_work_limit=optional_work,
        chooser=chooser, memo=day._allocation_memo,
    )
    result = simulate_late_admission(day.scenario, day.graph, allocator, route_planner=router,
                                    reporting="summary" if training else "report", episode_observer=episode)
    stats = summarize(result)
    score = rewards.score(stats)
    if episode is not None and (not episode.done or not isclose(episode.rewards.total, score, rel_tol=1e-12)):
        raise ValueError("Completion rewards disagree with simulation statistics")
    routing = {key: ROUTING[key] for key in ("routing_policy", "blocked_threshold")}
    if output is None:
        plan = make_plan(result)
        replay = validate_plan(day.scenario, plan, strict_deadlines=False, team_plan=True, **routing)
        if not replay.valid or replay.statistics != stats:
            raise ValueError("Independent plan replay disagrees with simulation")
        if validated_plan is not None:
            validated_plan(plan, stats)
    else:
        write_outputs(day.scenario, result, output, team_plan=True, **routing, configuration={
            **ROUTING, **SOLVER, "optional_work_limit": optional_work, "allocator": policy,
        })
    records = allocator.late_admission_decisions
    actions = episode.actions if training else Counter(d.selected_action for d in records)
    availability = episode.availability if training else Counter(d.distinct_actions for d in records)
    row = {
        "scenario": day.scenario.directory.name, "policy": policy, "reward": score,
        "on_time": stats.completed_on_time, "late": stats.completed_late, "unhandled": stats.unhandled,
        "priority": {key: asdict(value) for key, value in stats.priority_outcomes.items()},
        "workload": asdict(stats.workload), "actions": dict(actions), "availability": dict(availability),
        "runtime": asdict(result.team_report.runtime),
        "updates": episode.updates if episode else 0,
        "mean_absolute_td": (episode.absolute_td_sum / episode.updates
                             if episode is not None and episode.updates else 0.0),
        "max_absolute_td": episode.max_absolute_td if episode else 0.0,
    }
    if episode is not None:
        row.update(selection_modes={mode: dict(counts) for mode, counts in episode.selection_modes.items()},
                   terminal_td=episode.terminal_td, max_nonterminal_td=episode.max_nonterminal_td,
                   peak_td=episode.peak_td)
    return row


def totals(rows):
    return {
        "reward": sum(row["reward"] for row in rows),
        "critical_on_time": sum(row["priority"]["Critical"]["on_time"] for row in rows),
        "unhandled": sum(row["unhandled"] for row in rows),
    }


def checkpoint_key(rows, critical_floor):
    """Eligible checkpoints match preserve's timely Critical count on validation."""
    data = totals(rows)
    if data["critical_on_time"] < critical_floor:
        return None
    return reward_key(data)


def reward_key(data):
    return data["reward"], data["critical_on_time"], -data["unhandled"]


def load_checkpoint(path):
    model = json.loads(path.read_text(encoding="utf-8"))
    if (model["feature_version"] != FEATURE_VERSION or tuple(model["features"]) != FEATURE_NAMES
            or model["feature_scales"] != FEATURE_SCALES):
        raise ValueError("Saved feature layout does not match this implementation")
    if model["routing"] != ROUTING or model["solver"] != SOLVER:
        raise ValueError("Saved routing or solver settings do not match this environment")
    return model, LinearQ(alpha=model["alpha"], weights=model["weights"]), RewardTable(**model["rewards"])


def evaluate_days(days, learner, rewards, optional_work, *, output=None, policies=(*ACTIONS, "learned")):
    rows = []
    for policy in policies:
        for day in days:
            location = None if output is None else output / policy / day.scenario.directory.name
            rows.append(run_day(day, policy, rewards, optional_work, output=location,
                                learner=learner if policy == "learned" else None))
    return rows


def _replay_checkpoint(day, plan):
    return validate_plan(day.scenario, plan, routing_policy=ROUTING["routing_policy"],
                         blocked_threshold=ROUTING["blocked_threshold"], strict_deadlines=False, team_plan=True)


def _checkpoint_day(day, policy, learner, rewards, optional_work, trajectories, validation_cache):
    """Reuse a validated frozen trajectory after checking every ordered action."""
    if not day.graph.frozen:
        return run_day(day, policy, rewards, optional_work, learner=learner if policy == "learned" else None)
    key = id(day), day._router(), rewards, optional_work, tuple(ROUTING.items()), tuple(SOLVER.items())
    records = trajectories.setdefault(key, [])
    cache_path = None
    if policy == "preserve" and validation_cache is not None and not records:
        cache_path = preserve_cache_file(validation_cache, day.scenario, day.graph, day.traffic,
                                         ROUTING, SOLVER, rewards, optional_work)
        cached = read_preserve(cache_path, lambda plan: _replay_checkpoint(day, plan))
        if cached is not None:
            records.append(cached)
            return deepcopy(cached[0])
    for row, choices, (plan, statistics) in records:
        modes = defaultdict(Counter)
        for options, expected in choices:
            action, reason = (("preserve", "forced") if policy == "preserve"
                              else learner.select_with_reason(options, 0.0, None))
            if action != expected:
                break
            modes[reason][action] += 1
        else:
            replay = _replay_checkpoint(day, plan)
            if not replay.valid or replay.statistics != statistics:
                raise ValueError("Independent plan replay disagrees with the matched trajectory")
            matched = deepcopy(row)
            matched["policy"] = policy
            matched_fields = {"selection_modes": {key: dict(value) for key, value in modes.items()},
                              "terminal_td": None, "max_nonterminal_td": 0.0, "peak_td": None}
            if policy == "learned":
                matched.update(matched_fields)
            else:
                for field in matched_fields:
                    matched.pop(field, None)
            for key in matched["runtime"]:
                if key.endswith("_seconds"):
                    matched["runtime"][key] = 0.0
            return matched
    choices, plans = [], []
    row = run_day(day, policy, rewards, optional_work, learner=learner if policy == "learned" else None,
                  trace=lambda options, action: choices.append((options, action)),
                  validated_plan=lambda plan, stats: plans.append((plan, stats)))
    records.append((row, choices, plans[0]))
    if cache_path is not None:
        write_preserve(cache_path, row, choices, *plans[0])
    if len(records) > 2:
        records.pop(0)
    return row


def _init_validation_worker(days):
    global _worker_days, _worker_trajectories
    _worker_days = days
    _worker_trajectories = {}


def _evaluate_frozen_day(task):
    index, learner, rewards, optional_work, output, policies, reuse, validation_cache = task
    if reuse:
        return [_checkpoint_day(_worker_days[index], policies[0], learner, rewards, optional_work,
                                _worker_trajectories, validation_cache)]
    return evaluate_days((_worker_days[index],), learner, rewards, optional_work,
                         output=output, policies=policies)


def _available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


@contextmanager
def frozen_evaluator(days, workers, *, checkpoints=False, validation_cache=None):
    """Keep process-local caches warm across checkpoint evaluations."""
    if workers < 1:
        raise ValueError("Workers must be positive")

    def reuse_checkpoint(output, policies):
        return (checkpoints and output is None and len(policies) == 1
                and policies[0] in ("preserve", "learned"))

    count = min(workers, len(days), _available_cpus())
    if count <= 1:
        trajectories = {}

        def evaluate(same_days, learner, rewards, optional_work, *, output=None,
                     policies=(*ACTIONS, "learned")):
            if reuse_checkpoint(output, policies):
                return [_checkpoint_day(day, policies[0], learner, rewards, optional_work, trajectories,
                                        validation_cache)
                        for day in same_days]
            return evaluate_days(same_days, learner, rewards, optional_work, output=output, policies=policies)

        yield evaluate
        return
    with ExitStack() as stack:
        # A fixed shard per process keeps the same day's caches warm across rounds.
        # Send inputs only, even when the caller has already simulated these days.
        routers = {}
        inputs = [Day(day.scenario, day.graph, day.traffic, routers.setdefault(id(day.graph), {}))
                  for day in days]
        pools = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=get_context("spawn"), initializer=_init_validation_worker,
            initargs=(inputs[worker::count],))) for worker in range(count)]

        def evaluate(same_days, learner, rewards, optional_work, *, output=None,
                     policies=(*ACTIONS, "learned")):
            if same_days is not days:
                raise ValueError("Worker pool is bound to its original validation days")
            reuse = reuse_checkpoint(output, policies)
            futures = [pools[i % count].submit(_evaluate_frozen_day, (
                i // count, learner, rewards, optional_work, output, policies, reuse, validation_cache))
                for i in range(len(days))]
            by_day = [future.result() for future in futures]
            return [rows[policy_index] for policy_index in range(len(policies)) for rows in by_day]

        yield evaluate


def train(args, *, evaluate_validation=evaluate_days):
    splits = load_splits(args.days)
    if not splits["training"] or not splits["validation"]:
        raise ValueError("Training requires both training and validation days")
    if args.rounds < 1 or (args.training_days is not None and not 1 <= args.training_days <= len(splits["training"])):
        raise ValueError("Use positive rounds and an available number of training days")
    if getattr(args, "workers", 1) < 1:
        raise ValueError("Workers must be positive")
    if not 0 <= args.epsilon_end <= args.epsilon_start <= 1:
        raise ValueError("Exploration requires 0 <= epsilon-end <= epsilon-start <= 1")
    if not isfinite(args.optional_initial_q) or args.optional_initial_q < 0:
        raise ValueError("Initial optional action value must be finite and nonnegative")
    if args.optional_work is not None and (not isfinite(args.optional_work) or args.optional_work < 0):
        raise ValueError("Optional work must be finite and nonnegative")
    validation_cache = getattr(args, "validation_cache", None)
    if validation_cache is not None:
        validation_cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=False)
    rewards = RewardTable(**json.loads(args.rewards.read_text(encoding="utf-8"))) if args.rewards else RewardTable()
    weights = tuple(args.optional_initial_q if name in ("accept_one/bias", "accept/bias") else 0.0
                    for name in FEATURE_NAMES)
    learner = LinearQ(alpha=args.alpha, weights=weights)
    cities = {}
    training = [Day.load(path, cities=cities) for path in splits["training"][:args.training_days]]
    validation = [Day.load(path, cities=cities) for path in splits["validation"]]
    with frozen_evaluator(validation, getattr(args, "workers", 1), checkpoints=True,
                          validation_cache=validation_cache) as evaluator:
        if evaluate_validation is not evaluate_days:
            evaluator = evaluate_validation
        _fit(args, learner, rewards, training, validation, evaluator)


def _fit(args, learner, rewards, training, validation, evaluate_validation):
    order_rng, exploration_rng = Random(args.seed), Random(args.seed + 1)
    started = perf_counter()
    preserve = evaluate_validation(validation, learner, rewards, args.optional_work, policies=("preserve",))
    floor = totals(preserve)["critical_on_time"]
    best_key = checkpoint_key(preserve, floor)
    best_round, best_weights = 0, (0.0,) * len(FEATURE_NAMES)
    reward_best = None
    history = []
    episodes = len(training) * args.rounds
    for training_round in range(1, args.rounds + 1):
        order = training.copy()
        order_rng.shuffle(order)
        runs = []
        for day in order:
            index = (training_round - 1) * len(training) + len(runs)
            epsilon = args.epsilon_start - (args.epsilon_start - args.epsilon_end) * index / max(1, episodes - 1)
            row = run_day(day, "learned", rewards, args.optional_work, learner=learner,
                          rng=exploration_rng, training=True, epsilon=epsilon, random_ties=args.random_ties)
            runs.append({**row, "epsilon": epsilon, "weight_norm": hypot(*learner.weights)})
            if training_round == args.rounds:
                day._allocation_memo.clear()
        frozen = evaluate_validation(validation, learner, rewards, args.optional_work, policies=("learned",))
        key = checkpoint_key(frozen, floor)
        if key is not None and key > best_key:
            best_round, best_weights, best_key = training_round, learner.weights, key
        by_reward = reward_key(totals(frozen))
        if reward_best is None or by_reward > reward_best[0]:
            reward_best = by_reward, training_round, learner.weights
        history.append({"round": training_round, "train": runs, "validation": frozen,
                        "weights": learner.weights, "eligible": key is not None})
        print(json.dumps({"round": training_round, "training": totals(runs), "validation": totals(frozen),
                          "eligible": key is not None, "best_round": best_round}), flush=True)
    model = {
        "feature_version": FEATURE_VERSION, "features": FEATURE_NAMES, "feature_scales": FEATURE_SCALES,
        "weights": best_weights,
        "last_weights": learner.weights, "rewards": asdict(rewards), "alpha": args.alpha,
        "solver": SOLVER, "routing": ROUTING, "optional_work_limit": args.optional_work,
        "training_seed": args.seed, "exploration_seed": args.seed + 1, "generator_seed": args.generator_seed,
        "data": portable_path(args.days), "rounds": args.rounds, "best_round": best_round,
        "training_days": len(training), "epsilon_start": args.epsilon_start, "epsilon_end": args.epsilon_end,
        "random_training_ties": args.random_ties, "optional_initial_q": args.optional_initial_q,
        "checkpoint_rule": "Match preserve's validation on-time Critical count, then maximize reward, "
                           "then Critical count, then minimize unhandled, then keep the earliest.",
        "critical_floor": floor,
    }
    write_json(args.output / "model.json", model)
    _, reward_round, reward_weights = reward_best
    write_json(args.output / "reward_best_model.json", {
        **model, "weights": reward_weights, "best_round": reward_round,
        "checkpoint_rule": "Best trained checkpoint by reward, then Critical count, "
                           "then fewer unhandled, then earliest. No Critical floor.",
    })
    write_json(args.output / "training.json", {"preserve_validation": preserve, "history": history,
                                               "wall_seconds": perf_counter() - started})


def evaluate(args):
    splits = load_splits(args.days)
    if not splits[args.split]:
        raise ValueError(f"No {args.split} days are listed")
    if getattr(args, "workers", 1) < 1:
        raise ValueError("Workers must be positive")
    model, learner, rewards = load_checkpoint(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    cities = {}
    days = [Day.load(path, cities=cities) for path in splits[args.split]]
    with frozen_evaluator(days, getattr(args, "workers", 1)) as evaluator:
        rows = evaluator(days, learner, rewards, model["optional_work_limit"], output=args.output)
    report = {"split": args.split, "checkpoint_round": model.get("best_round", model.get("best_epoch")),
              "model": portable_path(args.model), "days": rows,
              "totals": {policy: totals([row for row in rows if row["policy"] == policy])
                         for policy in (*ACTIONS, "learned")}}
    write_json(args.output / "evaluation.json", report)
    print(json.dumps(report["totals"]), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("train")
    fitting.add_argument("--rounds", type=int, default=1)
    fitting.add_argument("--epochs", dest="rounds", type=int, help=argparse.SUPPRESS)
    fitting.add_argument("--training-days", type=int, help="Use the first N training days from the manifest")
    fitting.add_argument("--epsilon-start", type=float, default=.20)
    fitting.add_argument("--epsilon-end", type=float, default=.05)
    fitting.add_argument("--random-ties", action="store_true", help="Break exact greedy ties randomly in training")
    fitting.add_argument("--optional-initial-q", type=float, default=0.0,
                         help="Initial bias added only to the two optional actions")
    fitting.add_argument("--seed", type=int, default=31, help="Training RNG seed")
    fitting.add_argument("--generator-seed", type=int, help="Record the seed used to generate the manifest")
    fitting.add_argument("--alpha", type=float, default=.01)
    fitting.add_argument("--optional-work", type=float, help="Deterministic cap for the optional solve")
    fitting.add_argument("--rewards", type=Path, help="JSON with on_time and late arrays in priority order")
    fitting.add_argument("--validation-cache", type=Path,
                         help="Reuse exact independently replayed preserve baselines across experiments")
    replay = commands.add_parser("evaluate")
    replay.add_argument("--model", type=Path, required=True)
    replay.add_argument("--split", choices=("validation", "evaluation"), default="evaluation")
    for command in (fitting, replay):
        command.add_argument("--days", type=Path, required=True, help="Folder containing splits.csv")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--workers", type=int, default=1,
                             help="Parallel workers for frozen validation or evaluation days")
    args = parser.parse_args(argv)
    try:
        (train if args.command == "train" else evaluate)(args)
    except (ValueError, KeyError, OSError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
