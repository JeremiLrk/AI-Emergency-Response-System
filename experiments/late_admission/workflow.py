"""Orchestrate the Assignment 2 experiments. Bash entry points select the experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import partial
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

from emergency_response.project_paths import portable_path
from .archive import historical_report, verify_frozen_model
from .catalog import GENERATED, MATRIX, NAMES, OUTPUT, REWARDS, SEED_FITS, experiment_name
from .common import digest, ensure_dataset, known_streams, main_days, overlap, read_json, save_json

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


def dry_plan(number, args, jobs, workers):
    name = experiment_name(number)
    print(f"Dry run | {jobs} independent fits x {workers} frozen workers | no files written")
    print(name)
    if not args.reproduce and historical_report(number):
        print("  Verify the cohort and recorded fits, then reuse the checked-in report.")
    elif number in MATRIX:
        for fit in MATRIX[number]:
            reuse = not args.reproduce and (OUTPUT / "models" / fit.run).exists()
            action = "verify and reuse" if reuse else "train if missing"
            print(f"  {action}  {fit.run}  days={fit.days} rounds={fit.rounds} learner_seed={fit.seed}")
    elif number in (6, 7):
        print("  Verify the recorded models and compare eight frozen policies.")
    else:
        print(f"  Check prior use before evaluating seed {args.evaluation_seed} at scales 1 and {FINAL_SCALE}.")
        if args.evaluation_seed == 73:
            print("  Seed 73 at scale 1.0 was already evaluated. Supply a fresh --evaluation-seed.")
    location = OUTPUT / ("reproductions/<new run>" if args.reproduce else "") / "summaries" / f"{name}.csv"
    print(f"  Main CSV: {location}")


def run_fits(number, days, counts, result, reproduction, logs, jobs, workers, cache, summaries_only):
    from .fits import produce_fit, training_report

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
    recorded = OUTPUT / "details" / experiment_name(7) / "stream-audit.json"
    if recorded.is_file():
        # Reproductions use the exact validation streams behind the archived report.
        audit = read_json(recorded)
        if output / "stream-audit.json" != recorded:
            save_json(output / "stream-audit.json", audit)
        return [day for entry in audit for day in ensure_dataset(
            parent / f'seed-{entry["selected_seed"]}', entry["selected_seed"],
            {"validation": entry["days"]}, 1.0, logs)]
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


def final_days(model, output, logs, seed=73):
    from .fits import OPTIONAL_WORK
    from emergency_response.learning.late_admission.training import load_checkpoint

    metadata, _, _ = load_checkpoint(model)
    if metadata["optional_work_limit"] != OPTIONAL_WORK:
        raise ValueError("The chosen final model must use the same optional work limit as the matched controls")
    parent = GENERATED / ("RL-Workflow-Held-Out" if seed == 73 else f"RL-Workflow-Held-Out-{seed}")
    known = known_streams((parent,))
    for scale in (1.0, FINAL_SCALE):
        collision = overlap(seed, "evaluation", 8, scale, known)
        if collision:
            raise ValueError(f"Held-out stream has evidence of previous use: {collision}. Choose a fresh --evaluation-seed.")
    selection = {"model": portable_path(model), "sha256": digest(model.read_bytes()), "generator_seed": seed,
                 "evaluation_days": 8, "scales": [1.0, FINAL_SCALE]}
    lock = OUTPUT / "details" / experiment_name(8) / ("model-selection.json" if seed == 73 else f"model-selection-{seed}.json")
    if lock.exists():
        if read_json(lock)["sha256"] != selection["sha256"]:
            raise ValueError(f"A different model was already frozen for this held-out cohort. See {lock}")
    else:
        save_json(lock, selection)
    save_json(output / "model-selection.json", selection)
    return [day for scale in (1.0, FINAL_SCALE) for day in
            ensure_dataset(parent / f"scale-{scale:g}", seed, {"evaluation": 8}, scale, logs)]


def run_evaluation(number, args, data, counts, summary, details, logs, workers, cache):
    from .evaluation import FIXED, Policy, compare, evaluation_report
    from .fits import produce_fit

    policies = [Policy(name) for name in FIXED]
    if number == 8:
        policies.append(Policy("learned_final", args.model))
        days = final_days(args.model, details, logs, args.evaluation_seed)
    else:
        for fit in SEED_FITS:
            path, _ = produce_fit(fit, data, counts, None, logs, workers, cache, allow_training=True)
            policies.append(Policy(f"learned_s{fit.seed}", path / "model.json"))
        days = [day for day in data if day.split == "validation"] if number == 6 else generalization(logs, details)
    evaluation_report(number, compare(days, policies, details, workers), details, summary=summary)
    if number == 8:
        save_json(details / "evaluation-inputs.json", [
            {"path": portable_path(day.path), "seed": day.seed, "day": day.index, "split": day.split,
             "workload": day.scale, "fingerprint": day.input_signature} for day in days
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=int, choices=NAMES)
    parser.add_argument("--reproduce", action="store_true", help="Write an isolated reproduction directory")
    parser.add_argument("--dry-run", action="store_true", help="Show the workflow without writing files")
    parser.add_argument("--summaries-only", action="store_true",
                        help="Verify and report existing fits. Experiments 1-5 only.")
    parser.add_argument("--model", type=Path, help="Explicit final frozen model for experiment 8")
    parser.add_argument("--evaluation-seed", type=int, help="Fresh generator seed for experiment 8")
    args = parser.parse_args()
    number = args.experiment
    if args.evaluation_seed is not None and (number != 8 or args.evaluation_seed < 0):
        parser.error("--evaluation-seed requires experiment 8 and a nonnegative seed")
    if args.evaluation_seed is None:
        args.evaluation_seed = 73
    if (args.model is None) != (number != 8):
        parser.error("Experiment 8 requires --model. Other experiments use their recorded models.")
    if args.model is not None:
        args.model = args.model.resolve()
    if args.summaries_only and (number not in MATRIX or args.reproduce):
        parser.error("--summaries-only is for existing historical fits in experiments 1-5")
    jobs, workers = concurrency()
    if args.dry_run:
        dry_plan(number, args, jobs, workers)
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    reproduction = None
    if args.reproduce:
        dest = OUTPUT / "reproductions"
        dest.mkdir(parents=True, exist_ok=True)
        reproduction = Path(mkdtemp(prefix=f'{number}-{stamp}-', dir=dest))
    output = reproduction or OUTPUT
    name = experiment_name(number)
    summary = output / "summaries" / f"{name}.csv"
    details = output / "details" / name
    logs = details / "logs" / f"{stamp}-{os.getpid()}"
    cache = Path(os.getenv("RL_VALIDATION_CACHE", GENERATED / "RL-Workflow-Preserve-Cache")).resolve()

    archived = None if args.reproduce else historical_report(number)
    generated_report = (details / "report-source.json").is_file() or (details / "raw").is_dir()
    if not archived and summary.exists() and not generated_report:
        raise ValueError(f"Existing report could not be verified at {summary}. Use --reproduce to preserve it.")
    data, counts = None, None
    if number != 8:
        from .fits import scenario_counts
        data = main_days(logs)
        counts = scenario_counts(data)

    if archived:
        from .fits import produce_fit
        for fit in MATRIX.get(number, SEED_FITS):
            if not (OUTPUT / "models" / fit.run).exists() and not args.summaries_only:
                save_json(logs / "rewards" / f"{fit.reward}.json", REWARDS[fit.reward])
            path, (model, best, _) = produce_fit(fit, data, counts, None, logs, workers, cache,
                                                  allow_training=not args.summaries_only)
            verify_frozen_model(path, model, best)
        if number == 7:
            generalization(logs, details)
        print(f"Reused historical report  {summary}", flush=True)
    else:
        for name, table in REWARDS.items():
            save_json(logs / "rewards" / f"{name}.json", table)
        if number in MATRIX:
            run_fits(number, data, counts, summary, reproduction, logs, jobs, workers, cache, args.summaries_only)
            save_json(details / "report-source.json", {"summary": portable_path(summary)})
        else:
            run_evaluation(number, args, data, counts, summary, details, logs, workers, cache)
    print(f"MAIN CSV  {summary}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        sys.exit(f"Experiment workflow: {error}")
