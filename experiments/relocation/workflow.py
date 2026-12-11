"""Single-command training-only analysis, heuristic comparison and gated RL pilot."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from math import isfinite
import os
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

from emergency_response.project_paths import PART2_GENERATED, PART2_RESULTS, PROJECT_ROOT, portable_path
from emergency_response.relocation import RelocationSettings, STAY, TravelTimes, district, staging_medoids
from experiments.late_admission.common import (
    digest, ensure_dataset, matches_text_receipt, read_json, save_csv, save_json, signature,
)

DATA = PART2_GENERATED / "Relocation"
OUTPUT = PART2_RESULTS / "relocation"
NAMES = {1: "experiment1_demand_analysis", 2: "experiment2_heuristic_comparison",
         3: "experiment3_rl_pilot", 4: "experiment4_balanced_exploration",
         5: "experiment5_discount_factor", 6: "experiment6_feature_representation"}
COHORTS = {
    "training": ((311, "training", 4), (521, "training", 4)),
    "development": ((617, "validation", 4),),
    "validation": ((719, "validation", 4), (823, "validation", 4)),
}


def datasets(groups, logs):
    # Compare stream identifiers, without reading any held-out incident rows.
    previous = {42, 73, 101, 137}
    audit = PART2_RESULTS / "late_admission/details/experiment7_generalization/stream-audit.json"
    if audit.is_file():
        previous.update(row["selected_seed"] for row in read_json(audit))
    for model in (PART2_RESULTS / "late_admission/models").glob("*/model.json"):
        seed = read_json(model).get("generator_seed")
        if seed is not None:
            previous.add(seed)
    assigned = [seed for group in COHORTS.values() for seed, _, _ in group]
    if len(assigned) != len(set(assigned)) or set(assigned) & previous:
        raise ValueError("Relocation cohort seeds must be distinct from each other and recorded experiments")
    result = {}
    seen = set()
    for group in groups:
        days = []
        for seed, split, count in COHORTS[group]:
            generated = ensure_dataset(DATA / f"seed-{seed}-{split}", seed, {split: count}, 1.0, logs)
            for day in generated:
                if day.input_signature in seen:
                    raise ValueError("A generated day is duplicated across relocation cohorts")
                seen.add(day.input_signature)
                days.append(day)
        result[group] = days
    return result


def code_fingerprints():
    core = PROJECT_ROOT / "emergency_response"
    files = [*core.glob("*.py"), *(core / "learning/relocation").glob("*.py"),
             core / "learning/late_admission/training.py",
             *Path(__file__).parent.glob("*.py"), PROJECT_ROOT / "requirements.txt"]
    sources = {portable_path(path): digest(path.read_bytes().replace(b"\r\n", b"\n")) for path in files}
    fingerprints = [signature(sources)]
    # Apply audited source transitions newest first for historical receipt reuse.
    for manifest in ("learner_documentation_compatibility.json", "submission_compatibility.json",
                     "experiment4_compatibility.json",
                     "experiment3_compatibility.json"):
        compatibility = read_json(Path(__file__).with_name(manifest))
        if not all(sources.get(path) == checksum for path, checksum in compatibility["after"].items()):
            break
        for path, checksum in compatibility["before"].items():
            if checksum is None:
                sources.pop(path)
            else:
                sources[path] = checksum
        fingerprints.append(signature(sources))
    return tuple(fingerprints)


def run_key(number, cohorts, settings, threshold, code):
    groups = {1: ("training",), 2: ("training", "development"), 3: tuple(COHORTS), 4: tuple(COHORTS)}[number]
    return signature({"code": code, "experiment": number, "settings": asdict(settings),
                      "threshold": threshold, "days": {g: [
                          (d.seed, d.index, d.split, d.input_signature) for d in cohorts[g]] for g in groups}})


def cached(root, number, key):
    name = NAMES[number]
    receipt = root / "details" / name / "run.json"
    if not receipt.is_file():
        return False
    saved = read_json(receipt)
    summary = f"summaries/{name}.csv"
    return (saved.get("key") == key and summary in saved.get("files", {})
            and all(matches_text_receipt(root / path, checksum)
                    for path, checksum in saved["files"].items()))


def demand_analysis(days, demand, settings, details):
    from emergency_response.learning.relocation.coverage import Coverage, block
    from emergency_response.simulation_models import DecisionSnapshot, ResponderView

    rows, day_counts = [], []
    for day in days:
        areas = {n.id: district(n) for n in day.scenario.nodes}
        counts = Counter((areas[i.location], block(i.timestamp), i.priority,
                          ";".join(sorted(i.required_capabilities))) for i in day.scenario.incidents)
        location_counts = Counter(areas[i.location] for i in day.scenario.incidents)
        day_counts.append(location_counts)
        for (area, interval, priority, skills), count in sorted(counts.items()):
            rows.append({"kind": "training_count", "scenario": portable_path(day.scenario.directory),
                         "district": area, "block": interval, "priority": priority, "skills": skills, "count": count})
    first = days[0]
    times = TravelTimes(first.graph)
    centers = staging_medoids(first.scenario.nodes, times)
    if centers != settings.staging:
        raise ValueError(f"Staging medoids changed: {centers}")
    for source, origin in enumerate(centers):
        for destination, node in enumerate(centers):
            duration = times.seconds(origin, node)
            rows.append({"kind": "district_travel", "district": source, "destination_district": destination,
                         "origin": origin, "destination": node, "seconds": duration if isfinite(duration) else None})
    scenario = first.scenario
    roster = tuple(ResponderView(r.id, r.capabilities, "available" if r.availability == "Available" else "initially_busy",
                                 r.start_location if r.availability == "Available" else None,
                                 r.initial_ready_at, None, scenario.shifts is None or any(
                                     s.responder_id == r.id and s.contains(0) for s in scenario.shifts))
                   for r in scenario.responders)
    coverage = Coverage(demand, times, settings, scenario.shifts)
    critical, overall = coverage.options(DecisionSnapshot(0, roster, (), (), True), {STAY: None}, ())[STAY]
    for area, site in enumerate(centers):
        local = Coverage(demand, times, replace(settings, staging=(site,)), scenario.shifts)
        c, a = local.options(DecisionSnapshot(0, roster, (), (), True), {STAY: None}, ())[STAY]
        rows.append({"kind": "starting_district_coverage", "district": area, "destination": site,
                     "critical_coverage": c, "overall_coverage": a})
    save_json(details / "demand-summary.json", {
        "training_days": len(days), "incidents": sum(sum(c.values()) for c in day_counts),
        "mean_daily_largest_district_share": mean(max(c.values()) / sum(c.values()) for c in day_counts),
        "daily_district_counts": [dict(c) for c in day_counts], "medoids": centers,
        "initial_critical_coverage": critical, "initial_overall_coverage": overall,
        "training_profiles": demand.blocks,
    })
    return rows


def execute(args, settings, root):
    number = args.number
    if number in (5, 6):
        from .controlled import run_controlled
        return run_controlled(args, settings, root)
    if number == 4:
        from .balanced import run_balanced
        return run_balanced(args, settings, root)
    name = NAMES[number]
    summary = root / "summaries" / f"{name}.csv"
    details = root / "details" / name
    logs = details / "logs"
    if number == 3 and not (OUTPUT / "details" / NAMES[2] / "run.json").is_file():
        raise ValueError("Run and review Experiment 2 before approving relocation training")
    groups = ("training",) if number == 1 else ("training", "development")
    cohorts = datasets(groups, logs)
    fingerprints = code_fingerprints()
    if number == 3:
        if not any(cached(OUTPUT, 2, run_key(2, cohorts, settings, args.threshold, code)) for code in fingerprints):
            raise ValueError("Experiment 2 results are missing or use different inputs/settings; review a matching run first")
        cohorts["validation"] = datasets(("validation",), logs)["validation"]
        prior = {d.input_signature for g in ("training", "development") for d in cohorts[g]}
        if any(d.input_signature in prior for d in cohorts["validation"]):
            raise ValueError("Validation day duplicates a training or development day")
    key = run_key(number, cohorts, settings, args.threshold, fingerprints[0])
    if any(cached(root, number, run_key(number, cohorts, settings, args.threshold, code)) for code in fingerprints):
        print(f"Reused compatible result: {summary}")
        return
    if (summary.exists() or (details / "plans").exists()
            or (number == 3 and ((root / "models").exists() or (details / "reference-plans").exists()))):
        raise ValueError("An incompatible or incomplete run exists. Keep it and use --reproduce.")

    from emergency_response.learning.relocation.coverage import fit_demand
    from emergency_response.learning.relocation.learner import Rewards
    from emergency_response.learning.relocation.training import Day, Pilot, aggregate, fit, frozen

    cities = {}
    days = [Day.load(d.path, cities=cities) for d in cohorts["training"]]
    demand = fit_demand((spec.split, day.scenario.incidents) for spec, day in zip(cohorts["training"], days, strict=True))
    rewards = Rewards()
    details.mkdir(parents=True, exist_ok=True)
    evidence = []
    if number == 1:
        rows = demand_analysis(days, demand, settings, details)
        evidence.append(details / "demand-summary.json")
    elif number == 2:
        names = ("strict", "static", "heuristic")
        reports = frozen([d.path for d in cohorts["development"]], names, demand, settings, rewards,
                         threshold=args.threshold, workers=args.workers, output=details / "plans")
        rows = [{"policy": name, **aggregate([r for r in reports if r["policy"] == name])} for name in names]
        evidence.append(details / "per-day.json")
        save_json(evidence[-1], reports)
    else:
        baselines, rounds, winner, metadata = fit(
            [d.path for d in cohorts["training"]], [d.path for d in cohorts["validation"]],
            demand, settings, rewards, Pilot(), threshold=args.threshold, workers=args.workers, output=details,
        )
        metadata["inputs"] = {group: [{"path": portable_path(d.path), "seed": d.seed, "day": d.index,
                                      "split": d.split, "fingerprint": d.input_signature} for d in ds]
                              for group, ds in cohorts.items()}
        picked = None
        for row, weights in rounds:
            path = root / "models" / f"round-{row['training_round']}.json"
            save_json(path, {**metadata, "weights": weights, "checkpoint": row})
            evidence.append(path)
            if row == winner:
                picked = portable_path(path)
        rows = baselines + [row for row, _ in rounds]
        for row in rows:
            row["selected"] = row == winner
        selection = details / "selection.json"
        save_json(selection, {"selected": winner, "model": picked, "critical_floor": metadata["critical_floor"]})
        evidence.extend((selection, details / "history.json"))
    save_csv(summary, rows)
    files = [summary, *evidence]
    save_json(details / "run.json", {"key": key, "files": {
        path.relative_to(root).as_posix(): digest(path.read_bytes()) for path in files}})
    print(f"Main CSV: {summary}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", nargs="?", type=int, choices=NAMES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reproduce", action="store_true", help="Write an isolated reproduction directory")
    parser.add_argument("--approve-training", action="store_true", help="Confirm review of Experiment 2")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--interval", type=int, default=600)
    parser.add_argument("--max-seconds", type=float, default=300)
    parser.add_argument("--cooldown", type=float, default=900)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--gamma", type=float, choices=(.95, .90, .50),
                        help="Explicit lower gamma from completed Experiment 5 (Experiment 6 only)")
    args = parser.parse_args()
    if args.number is None:
        parser.error("Choose relocation experiment 1–6")
    if (args.number == 6) != (args.gamma is not None):
        parser.error("Experiment 6 requires --gamma. Other experiments use their prescribed discounts.")
    try:
        settings = RelocationSettings(interval=args.interval, max_seconds=args.max_seconds, cooldown=args.cooldown)
        if not 1 <= args.workers <= (os.cpu_count() or 1) or not isfinite(args.threshold) or args.threshold < 0:
            raise ValueError("Use a nonnegative heuristic threshold and valid worker count")
        main_csv = OUTPUT / "summaries" / f"{NAMES[args.number]}.csv"
        if args.dry_run:
            print(f"Relocation {NAMES[args.number]} | no scenarios, simulations or files")
            print("Check environment and inputs, reuse a compatible result or write:", main_csv)
            if args.number == 3:
                print("Training requires matching Experiment 2 results and --approve-training.")
            elif args.number == 4:
                print("Requires compatible Experiment 3 artifacts. Changes only exploratory action sampling.")
            elif args.number == 5:
                print("Reuse Experiment 4 at gamma 1; fit version 1 at gamma 0.95, 0.90 and 0.50.")
            elif args.number == 6:
                print(f"Require completed Experiment 5; reuse version 1 at gamma 1 and {args.gamma:g}; "
                      "fit version 2 at the same two discounts.")
            return
        if args.number == 3 and not args.approve_training:
            raise ValueError("Review Experiment 2, then explicitly pass --approve-training")
        root = OUTPUT
        if args.reproduce:
            parent = OUTPUT / "reproductions"
            parent.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix=f"experiment{args.number}-", dir=parent))
        execute(args, settings, root)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
