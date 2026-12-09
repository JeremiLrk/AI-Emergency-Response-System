"""Benchmark complete development days and fingerprint deterministic behavior."""

import argparse
from collections import Counter
from contextlib import ExitStack
import cProfile
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from unittest.mock import patch


def fingerprint(value):
    def convert(item):
        if isinstance(item, (set, frozenset)):
            return sorted(item)
        raise TypeError(f"Unsupported evidence type: {type(item).__name__}")

    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, default=convert).encode()).hexdigest()


def benchmark(args):
    # Load the selected checkout, including when benchmarking an archived revision.
    sys.path.insert(0, str(args.repo.resolve()))
    if (args.repo / "train_dispatch.py").is_file():  # Pre-package benchmark checkout.
        import train_dispatch as dispatch
    else:
        from emergency_response.learning.late_admission import training as dispatch

    split = dispatch.load_splits(args.days)[args.split]
    selected = next((path for path in split if path.name == args.day), None)
    if selected is None:
        raise ValueError(f"{args.day} is absent from the {args.split} split")
    model, learner, rewards = dispatch.load_checkpoint(args.model)
    simulate = dispatch.simulate_late_admission
    validate = dispatch.validate_plan
    allocator_type = dispatch.LateAdmissionAllocator
    build_portfolio = allocator_type._build_prepared_portfolio
    solve_subset = allocator_type._solve_subset

    if args.report_to is not None:
        args.report_to.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    day = dispatch.Day.load(selected)
    print(json.dumps({"day_load_seconds": perf_counter() - started}), flush=True)
    for policy in args.policies:
        for iteration in range(1, args.repeat + 1):
            evidence = {}
            captured = []
            portfolio_time = Counter()
            training = args.training_seed is not None
            current = (dispatch.LinearQ(alpha=model["alpha"], weights=model["weights"])
                       if training else learner)

            def observe(scenario, graph, allocator, **options):
                result = simulate(scenario, graph, allocator, **options)
                captured.append(result)
                # Dataclass equality excludes report timing. Strip it explicitly for JSON.
                report = replace(result.team_report, runtime=None)
                evidence["simulation"] = asdict(replace(result, team_report=report))
                evidence["decisions"] = [asdict(decision) for decision in allocator.late_admission_decisions]
                return result

            def replay(*params, **options):
                result = validate(*params, **options)
                evidence["validation"] = asdict(result)
                return result

            def trace(features, action):
                evidence.setdefault("actions", []).append((features, action))

            def timed_portfolio(allocator, prepared):
                begin = perf_counter()
                result = build_portfolio(allocator, prepared)
                portfolio_time["total"] += perf_counter() - begin
                return result

            def timed_subset(allocator, prepared, indices, *, strict, **settings):
                begin = perf_counter()
                result = solve_subset(allocator, prepared, indices, strict=strict, **settings)
                portfolio_time["anchor" if strict else "late_extension"] += perf_counter() - begin
                return result

            started = perf_counter()
            with ExitStack() as stack:
                stack.enter_context(patch.object(dispatch, "simulate_late_admission", observe))
                stack.enter_context(patch.object(dispatch, "validate_plan", replay))
                if args.portfolio_timing:
                    stack.enter_context(patch.object(allocator_type, "_build_prepared_portfolio", timed_portfolio))
                    stack.enter_context(patch.object(allocator_type, "_solve_subset", timed_subset))
                row = dispatch.run_day(day, policy, rewards, model["optional_work_limit"],
                                       learner=current if policy == "learned" else None,
                                       trace=trace if policy == "learned" else None, training=training,
                                       epsilon=args.epsilon if training else 0.0,
                                       rng=Random(args.training_seed) if training else None)
            elapsed = perf_counter() - started
            runtime = row.pop("runtime")
            counts = {key: value for key, value in runtime.items() if not key.endswith("_seconds")}
            evidence["summary"] = {**row, "runtime": counts}
            if training:
                evidence["weights"] = current.weights
            report = {"day": args.day, "policy": policy, "iteration": iteration,
                      "seconds": elapsed, "runtime": runtime, "actions": row["actions"],
                      "fingerprints": {key: fingerprint(value) for key, value in evidence.items()}}
            if args.portfolio_timing:
                portfolio_time["outside_subset_solves"] = (
                    portfolio_time["total"] - portfolio_time["anchor"] - portfolio_time["late_extension"])
                report["portfolio_seconds"] = dict(portfolio_time)
            if args.report_to is not None:
                started = perf_counter()
                dispatch.write_outputs(day.scenario, captured[0], args.report_to / f"{policy}-{iteration}",
                                       team_plan=True, routing_policy=dispatch.ROUTING["routing_policy"],
                                       blocked_threshold=dispatch.ROUTING["blocked_threshold"])
                report["report_seconds"] = perf_counter() - started
            print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--days", type=Path, required=True)
    parser.add_argument("--day", required=True)
    parser.add_argument("--split", choices=("training", "validation"), default="validation")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", choices=("preserve", "accept_one", "accept", "learned"),
                        default=("preserve", "learned"))
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--training-seed", type=int, help="Enable sequential updates with this exploration seed")
    parser.add_argument("--epsilon", type=float, default=.5)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--portfolio-timing", action="store_true", help="Time anchor and late portfolio construction")
    parser.add_argument("--report-to", type=Path, help="Time plan export and reporting in a fresh directory")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.training_seed is not None and (args.split != "training" or args.policies != ["learned"]):
        parser.error("--training-seed requires --split training --policies learned")
    if args.profile:
        with cProfile.Profile() as profile:
            benchmark(args)
        profile.dump_stats(args.profile)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
