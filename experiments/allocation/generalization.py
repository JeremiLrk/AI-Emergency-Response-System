"""Frozen allocation generalization, workload robustness and reserved evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
import re
from tempfile import mkdtemp
from time import perf_counter

from emergency_response.learning.allocation.learner import AllocationQ
from emergency_response.learning.late_admission.training import ROUTING
from emergency_response.learning.relocation.training import ROAD_CONFIG, SOLVER, Rewards
from emergency_response.project_paths import PART2_GENERATED, PART2_RESULTS, PROJECT_ROOT, portable_path
from experiments.late_admission.common import digest, ensure_dataset, read_json, save_json

from .final_study import ROOT as STUDY, read_config
from .study import OUTPUT, describe, fit, run_day

ROOT = OUTPUT/"generalization"
SEEDS = (3407, 3433, 3461, 3491)
WORKLOADS = (.75, 1., 1.25, 1.5)
HOLDOUT = 73
REFERENCES = ("strict", "scarce", "spatial")


def historical_seeds():
    """Inspect input manifests, checkpoint metadata and generated directory names."""
    seeds = set()
    for path in PART2_GENERATED.rglob("splits.csv"):
        seeds.update(int(s) for s in re.findall(r"(?:seed-|RL-Lab-)(\d+)", str(path)))
    patterns = ("*manifest.json", "*inputs.json", "selection.json", "frozen.json", "run.json", "model.json")
    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("seed", "generator_seed") and type(item) is int:
                    seeds.add(item)
                if key in ("generator_seeds", "confirmation_seeds") and isinstance(item, list):
                    seeds.update(i for i in item if type(i) is int)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    for pattern in patterns:
        for path in PART2_RESULTS.rglob(pattern):
            if ROOT not in path.parents:
                visit(read_json(path))
    return seeds | {HOLDOUT}


def history_hashes():
    tree = PROJECT_ROOT/"Part 2"/"Generator"
    return {portable_path(p): digest(p.read_bytes()) for p in sorted(tree.rglob("*"))
            if p.is_file() and p.suffix in (".py", ".json", ".csv")}


def freeze(root):
    source = read_json(STUDY/"details"/"frozen.json")
    name = source["best_learned"]
    checkpoint = STUDY/"models"/f"{name}.json"
    checksum = digest(checkpoint.read_bytes())
    if checksum != source["checkpoints"][name]:
        raise ValueError("Selected checkpoint differs from the original frozen study")
    model = read_json(checkpoint)
    fitting = source["fitting"]
    paths = tuple(PROJECT_ROOT/r["path"] for r in fitting)
    if model["fitting_paths"] != [r["path"] for r in fitting] or model["response_cap_seconds"] != 60:
        raise ValueError("Fitting paths or response cap differ")
    for seed in sorted({r["seed"] for r in fitting}):
        days = ensure_dataset(PART2_GENERATED/"Relocation"/f"seed-{seed}-training", seed,
                              {"training": 4}, 1., root/"logs")
        if describe(days) != [r for r in fitting if r["seed"] == seed]:
            raise ValueError("Fitting data differs from frozen manifest")
    configs = {policy: read_config(STUDY, policy) for policy in (*REFERENCES, name)}
    prior = root/"frozen.json"
    if not prior.exists() and set(SEEDS) & historical_seeds():
        raise ValueError("Proposed generalization seeds appear in the historical inventory")
    manifest = {"checkpoint": portable_path(checkpoint), "sha256": checksum, "model": model,
                "fitting": fitting, "policy": name, "configurations": configs, "routing": ROUTING,
                "validator_routing": ROAD_CONFIG, "solver": SOLVER, "reward": asdict(Rewards()),
                "generator_hashes": history_hashes(), "seeds": SEEDS, "workloads": WORKLOADS,
                "days_per_seed": {"1.0": 16, "other": 4}, "holdout": {"seed": HOLDOUT, "days": 8},
                "eligibility": "Critical, High and total timely counts at least strict. Overtime at most 105% of strict.",
                "diagnostic": "Compare candidate batches on the same RL state. Report subsequent outcomes as associations."}
    if prior.exists():
        if read_json(prior) != json.loads(json.dumps(manifest)):
            raise ValueError("Frozen protocol changed")
    else:
        save_json(prior, manifest)
    return manifest, paths, configs


def scenario_inputs(root, manifest):
    source = read_json(STUDY/"details"/"frozen.json")
    seen = {r["fingerprint"] for key in ("training_inputs", "selection_inputs", "confirmation") for r in source[key]}
    cohorts = {}
    for scale in WORKLOADS:
        group = []
        for seed in SEEDS:
            group.extend(ensure_dataset(PART2_GENERATED/"AllocationGeneralization"/f"load-{scale:.2f}"/f"seed-{seed}",
                                        seed, {"evaluation": 16 if scale == 1 else 4}, scale, root/"logs"/f"load-{scale:.2f}"))
        cohorts[scale, "generalization" if scale == 1. else "robustness"] = group
    # Reserved stream is accessed only after the protocol is persisted and checked.
    if not (root/"frozen.json").is_file() or manifest["holdout"]["seed"] != HOLDOUT:
        raise ValueError("Holdout protocol is missing")
    cohorts[1., "held-out"] = ensure_dataset(PART2_GENERATED/"Relocation"/"seed-73-evaluation", HOLDOUT,
                                             {"evaluation": 8}, 1., root/"logs")
    for group in cohorts.values():
        for day in group:
            if day.input_signature in seen:
                raise ValueError("Repeated scenario fingerprint")
            seen.add(day.input_signature)
    save_json(root/"inputs.json", [{"workload": scale, "cohort": cohort, "days": describe(group)}
                                  for (scale, cohort), group in cohorts.items()])
    return [(scale, cohort, day) for (scale, cohort), group in cohorts.items() for day in group]


class Decisions:
    def __init__(self, forecast):
        self.forecast = forecast
        self.rows = []

    def __call__(self, snapshot, chosen, options, scores, substitutions):
        entities = {r.id: r for r in snapshot.responders}
        incident = {v.incident.id: v.incident for v in snapshot.incidents}
        def packed(batch):
            return {team.incident_id: {"responders": [m.responder_id for m in team.members],
                                       "arrival": team.arrival_time, "completion": team.completion_time,
                                       "priority": incident[team.incident_id].priority} for team in batch}
        self.rows.append({"time": snapshot.time, "chosen": chosen, "available": len(scores.free),
                          "busy_fraction": sum(r.on_duty and not r.can_dispatch for r in entities.values())
                          / max(1, sum(r.on_duty for r in entities.values())),
                          "last_provider_skills": sum(n == 1 for n in scores.providers.values()),
                          "critical_demand_max_share": float(max(self.forecast(snapshot))),
                          "substitutions": substitutions, "options": {a: packed(b) for a,b in options.items()},
                          "capabilities": {r:sorted(entities[r].capabilities)
                                           for b in options.values() for t in b for r in (m.responder_id for m in t.members)}})


def evaluate_day(task):
    (scale, cohort, day), paths, configurations = task
    out = []
    for name, mode, weights, critical, cap in configurations.values():
        learner = AllocationQ(weights, shared=True) if weights is not None else None
        trace = Decisions(fit(paths)[1]) if learner else None
        row = run_day(day, paths, mode, learner=learner, critical=critical, cap=cap,
                      observe=trace if trace is not None else ((lambda *_: None) if name == "strict" else None))
        if learner is not None and learner.weights != tuple(weights):
            raise ValueError("Frozen weights changed")
        row.update(policy=name, workload=scale, cohort=cohort)
        if trace is not None:
            row["trace"] = trace.rows
        out.append(row)
    checks = {(r["fingerprint"], *(r[f"{p}_released"] for p in ("critical", "high", "medium", "low"))) for r in out}
    if len(checks) != 1 or not all(r["validated"] for r in out):
        raise ValueError("Paired inputs or plan validation differ")
    return out


def collect(root, workers):
    manifest, paths, configurations = freeze(root)
    cases = scenario_inputs(root, manifest)
    tasks = [(case, paths, configurations) for case in cases]
    start = perf_counter()
    first = evaluate_day(tasks[0])
    benchmark = perf_counter()-start
    print(f"Benchmark: {benchmark:.2f}s for one four-policy day; using {workers} workers", flush=True)
    rows = list(first)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for index, result in enumerate(pool.map(evaluate_day, tasks[1:]), 2):
            rows.extend(result)
            if index % 16 == 0:
                print(f"Independently validated {index}/{len(tasks)} scenario groups", flush=True)
    save_json(root/"runtime.json", {"benchmark_seconds": benchmark, "wall_seconds": perf_counter()-start,
                                    "workers": workers, "scenarios": len(tasks), "policies": len(rows)})
    with gzip.open(root/"trajectories.json.gz", "wt", encoding="utf-8") as file:
        json.dump(rows, file, separators=(",", ":"), allow_nan=False)
    if history_hashes() != manifest["generator_hashes"]:
        raise ValueError("Generator changed during evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", choices=["allocation-generalization"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--reports-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = ROOT
    if args.reproduce:
        folder = OUTPUT/"reproductions"
        folder.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="generalization-", dir=folder))
        save_json(root/"frozen.json", read_json(ROOT/"frozen.json"))
    if not args.reports_only:
        if (root/"trajectories.json.gz").exists():
            parser.error("Completed evaluation preserved. Pass --reproduce for a new run.")
        collect(root, args.workers)
    from .generalization_reports import reports
    reports(root)


if __name__ == "__main__":
    main()
