"""Orchestrate the Assignment 2 experiments. Bash entry points select the experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import partial
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

from catalog import (GENERATED, HISTORY, MAIN, MATRIX, NAMES, OUTPUT, REWARDS, ROOT, SEED_FITS,
                     experiment_name)
from common import digest, ensure_dataset, known_streams, main_days, overlap, read_json, save_csv, save_json

from layout import organize_results

STANDARD_DAYS = (42, 101, 202)
REPLACEMENTS = (303, 404, 505, 606, 707, 808)
FINAL_SCALE = 1.25


def cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def concurrency():
    available = cpus()
    slots = min(available, 4)
    memory = Path("/proc/meminfo")
    if memory.is_file():
        for line in memory.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                slots = min(slots, max(1, int(line.split()[1]) // (1536 * 1024)))
                break
    jobs = int(os.getenv("RL_EXPERIMENT_JOBS", min(2, slots)))
    workers = int(os.getenv("RL_VALIDATION_WORKERS", max(1, slots // max(1, jobs))))
    if jobs < 1 or workers < 1 or jobs * workers > available:
        raise ValueError(f"Use positive worker counts with jobs × workers at most {available}")
    return jobs, workers


def dry_plan(numbers, args, jobs, workers):
    print(f"Dry run | {jobs} independent fits × {workers} frozen workers | no files written")
    for number in numbers:
        print(experiment_name(number))
        if number in MATRIX:
            for fit in MATRIX[number]:
                historical = HISTORY / fit.run
                reusable = historical.exists() or (OUTPUT / "models" / fit.run).exists()
                action = "reproduce into new directory" if args.reproduce else (
                    "verify and reuse" if reusable else "train if missing")
                print(f"  {action}  {fit.run}  days={fit.days} rounds={fit.rounds} learner_seed={fit.seed}")
        elif number == 6:
            print("  Compare eight frozen policies on verified seed 137 validation days")
        elif number == 7:
            print("  Audit candidate validation streams for seeds 42, 101 and 202, then compare eight policies")
        else:
            print(f"  Freeze {args.model} before evaluating seed 73 at scales 1 and {FINAL_SCALE}")
        print(f"  Write {experiment_name(number)}.csv under its results directory")


def run_fits(number, days, counts, result, reproduction, logs, jobs, workers, cache, summaries_only):
    from fits import produce_fit, training_report

    fit = partial(produce_fit, days=days, counts=counts, reproduction=reproduction, logs=logs,
                  workers=workers, cache=cache, allow_training=not summaries_only)
    configurations = MATRIX[number]
    results, failures = {}, []
    with ThreadPoolExecutor(max_workers=min(jobs, len(configurations))) as pool:
        futures = {pool.submit(fit, config): index for index, config in enumerate(configurations)}
        for future in as_completed(futures):
            try:
                results[futures[future]] = future.result()
            except Exception as error:
                failures.append(str(error))
                print(error, file=sys.stderr, flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} fit(s) failed. Completed fits were retained.")
    return training_report(number, configurations, [results[i] for i in range(len(configurations))], result)


def generalization(logs, output):
    parent = GENERATED / "RL-Workflow-Generalization"
    known = known_streams((parent,))
    audit_path = parent / "stream-selection.json"
    previous = read_json(audit_path) if audit_path.is_file() else None
    used, audit, days = set(), [], []
    for position, requested in enumerate(STANDARD_DAYS):
        choices = [previous[position]["selected_seed"]] if previous is not None else (requested, *REPLACEMENTS)
        collisions = []
        for seed in choices:
            if seed in used:
                continue
            collision = overlap(seed, "validation", 8, 1.0, known)
            if collision:
                collisions.append({"seed": seed, "prior_use": collision})
                continue
            entry = {"requested_seed": requested, "selected_seed": seed, "split": "validation", "days": 8,
                     "rejected": previous[position]["rejected"] if previous is not None else collisions}
            audit.append(entry)
            used.add(seed)
            known[1].update((seed, "validation", index, 1.0) for index in range(8))
            break
        else:
            raise ValueError(f"No unused validation stream for requested seed {requested}: {collisions}")
    if previous is None:
        save_json(audit_path, audit)
    save_json(output / "stream-audit.json", audit)
    for entry in audit:
        seed = entry["selected_seed"]
        print(f'Validation stream  requested {entry["requested_seed"]}  selected {seed}', flush=True)
        days.extend(ensure_dataset(parent / f"seed-{seed}", seed, {"validation": 8}, 1.0, logs))
    return days


def final_days(model, output, logs):
    from fits import OPTIONAL_WORK
    from train_dispatch import load_checkpoint

    metadata, _, _ = load_checkpoint(model)
    if metadata["optional_work_limit"] != OPTIONAL_WORK:
        raise ValueError("The chosen final model must use the same optional work limit as the matched controls")
    parent = GENERATED / "RL-Workflow-Held-Out"
    known = known_streams((parent,))
    for scale in (1.0, FINAL_SCALE):
        collision = overlap(73, "evaluation", 8, scale, known)
        if collision:
            raise ValueError(f"Held-out stream has evidence of previous use: {collision}")
    selection = {"model": str(model), "sha256": digest(model.read_bytes()), "generator_seed": 73,
                 "evaluation_days": 8, "scales": [1.0, FINAL_SCALE]}
    lock = OUTPUT / experiment_name(8) / "details" / "model-selection.json"
    if lock.exists():
        if read_json(lock)["sha256"] != selection["sha256"]:
            raise ValueError(f"A different model was already frozen for this held-out cohort. See {lock}")
    else:
        save_json(lock, selection)
    save_json(output / "model-selection.json", selection)
    return [day for scale in (1.0, FINAL_SCALE) for day in
            ensure_dataset(parent / f"scale-{scale:g}", 73, {"evaluation": 8}, scale, logs)]


def run_evaluation(number, args, data, counts, output, logs, workers):
    from evaluation import FIXED, Policy, compare, evaluation_report
    from fits import fit_path, verified_fit

    details = output / "details"
    policies = [Policy(name) for name in FIXED]
    if number == 8:
        policies.append(Policy("learned_final", args.model))
        days = final_days(args.model, details, logs)
    else:
        for fit in SEED_FITS:
            path = fit_path(fit)
            verified_fit(path, fit, data, counts)
            policies.append(Policy(f"learned_s{fit.seed}", path / "model.json"))
        days = [day for day in data if day.split == "validation"] if number == 6 else generalization(logs, details)
    evaluation_report(number, compare(days, policies, details, workers), details)
    name = f"{experiment_name(number)}.csv"
    (details / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=[str(i) for i in NAMES] + ["all"])
    parser.add_argument("--reproduce", action="store_true", help="Write an isolated reproduction directory")
    parser.add_argument("--dry-run", action="store_true", help="Show the workflow without writing files")
    parser.add_argument("--summaries-only", action="store_true", help="Verify and report existing fits. Experiments 1–5 only.")
    parser.add_argument("--model", type=Path, help="Explicit final frozen model for experiment 8")
    args = parser.parse_args()
    numbers = list(range(1, 8)) if args.experiment == "all" else [int(args.experiment)]
    if (args.model is None) != (8 not in numbers):
        parser.error("Experiment 8 requires --model. Other experiments use their recorded models.")
    if args.model is not None:
        args.model = args.model.resolve()
    if args.summaries_only and (any(i > 5 for i in numbers) or args.reproduce):
        parser.error("--summaries-only is for existing historical fits in experiments 1–5")
    jobs, workers = concurrency()
    if args.dry_run:
        dry_plan(numbers, args, jobs, workers)
        return
    organize_results(OUTPUT)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    reproduction = None
    if args.reproduce:
        dest = OUTPUT / "reproductions"
        dest.mkdir(parents=True, exist_ok=True)
        reproduction = Path(mkdtemp(prefix=f'{args.experiment}-{stamp}-', dir=dest))
    output = reproduction or OUTPUT
    run_label = f"{args.experiment}-{stamp}-{os.getpid()}"
    group = output / experiment_name(numbers[0]) if len(numbers) == 1 else output
    logs = group / "details" / "logs" / run_label
    cache = Path(os.getenv("RL_VALIDATION_CACHE", GENERATED / "RL-Workflow-Preserve-Cache")).resolve()
    data, counts = None, None
    if 8 not in numbers:
        from fits import scenario_counts
        if args.summaries_only or not any(i in MATRIX for i in numbers):
            from common import inspect_dataset
            data = inspect_dataset(MAIN, 137, {"training": 96, "validation": 4}, 1.0) if MAIN.exists() else None
            if data is None and args.summaries_only:
                raise ValueError(f"Saved dataset required for summary verification at {MAIN}")
        if data is None:
            data = main_days(logs)
        counts = scenario_counts(data)
    training_rows = []
    for number in numbers:
        result = output / experiment_name(number)
        logs = result / "details" / "logs" / run_label
        print(f"\n{experiment_name(number)}  |  logs {logs}", flush=True)
        if number in MATRIX:
            for name, table in REWARDS.items():
                save_json(logs.parent / "reward-configs" / f"{name}.json", table)
            training_rows.extend(run_fits(number, data, counts, result, reproduction, logs, jobs, workers,
                                          cache, args.summaries_only))
        else:
            run_evaluation(number, args, data, counts, result, logs, workers)
        print(f"\nMAIN CSV  {result / (experiment_name(number) + '.csv')}\n", flush=True)
    if len(numbers) > 1:
        save_csv(output / "details" / "training_summary.csv", training_rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        sys.exit(f"Experiment workflow: {error}")
