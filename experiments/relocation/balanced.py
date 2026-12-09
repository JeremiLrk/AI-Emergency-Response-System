"""Matched comparison of ordinary and balanced relocation exploration."""
from dataclasses import asdict, replace
from math import fsum, hypot
from random import Random
import json

from emergency_response.learning.relocation.training import Pilot, aggregate, fit, frozen, load_model
from emergency_response.project_paths import portable_path
from experiments.late_admission.common import digest, read_json, save_csv, save_json, signature
from .workflow import COHORTS, NAMES, OUTPUT, cached, code_fingerprints, datasets, run_key

MOVE_METRICS = ("longest_trip", "critical_coverage_decreased", "overall_coverage_decreased")
LEARNING_COUNTS = ("explore_stay", "explore_move", "greedy_stay", "greedy_move", "forced_stay")
OUTCOME_METRICS = ("critical_on_time", "on_time", "unhandled", "handled", "mean_response_seconds", "reward",
                   "moves", "relocation_seconds", "relocation_distance", "overtime_seconds",
                   "total_occupied_seconds", "utilization_percent")


def audit_saved(paths, name, frozen_rows, saved, demand, settings, rewards, *, weights, threshold, workers):
    """Reuse the archived scores and verify a frozen replay for the three new move counts."""
    index = 1 if name == "heuristic" else 0
    plans = [saved / f"day-{j+1:02d}" / f"{index}-{name}" for j in range(len(paths))]
    exact = all((plan / "plan.json").is_file() and (plan / "relocations.json").is_file() for plan in plans)
    replayed = frozen(paths, (name,), demand, settings, rewards, weights=weights, threshold=threshold,
                      workers=workers, audit_moves=True, saved_plans=plans if exact else None)
    if any(any(old[key] != new[key] for key in (*OUTCOME_METRICS, "scenario", "decisions"))
           for old, new in zip(frozen_rows, replayed, strict=True)):
        raise ValueError(f"Frozen {name} replay does not match archived Experiment 3 metrics")
    return [{**old, "move_diagnostics": new["move_diagnostics"]}
            for old, new in zip(frozen_rows, replayed, strict=True)], exact


def comparison_row(policy, round_number, validation, *, training=(), weights=None, eligible=True):
    summary = aggregate(validation)
    row = {"policy": policy, "training_round": round_number, "eligible": eligible,
           **{key: summary[key] for key in OUTCOME_METRICS}}
    # Fixed policies have no training counters. Their frozen decisions are still comparable.
    row.update(frozen_genuine_decisions=summary.get("decisions_genuine", 0),
               frozen_greedy_moves=summary.get("decisions_moves", 0),
               frozen_voluntary_stays=summary.get("decisions_stays", 0) - summary.get("decisions_forced_stay", 0),
               frozen_forced_stays=summary.get("decisions_forced_stay", 0))
    row.update({f"frozen_{key}": sum(day.get("move_diagnostics", {}).get(key, 0) for day in validation)
                for key in MOVE_METRICS})
    if training:
        days = [day["learning"] for day in training]
        updates = sum(day["updates"] for day in days)
        row.update({f"training_{key}": sum(day.get(key, 0) for day in days) for key in LEARNING_COUNTS})
        row.update(training_mean_abs_td=fsum(day["mean_abs_td"] * day["updates"] for day in days) / max(1, updates),
                   training_max_abs_td=max(day["max_abs_td"] for day in days),
                   training_terminal_td_errors=json.dumps([day["terminal_td"] for day in days]),
                   weight_norm=hypot(*weights))
    return row


def verify_order(paths, history, pilot):
    """Check the exact day sequence and epsilon used by the recorded ordinary pilot."""
    rng = Random(pilot.seed)
    if len(history["rounds"]) != pilot.rounds:
        raise ValueError("Experiment 3 history has the wrong number of training rounds")
    total = len(paths) * pilot.rounds
    for index, block in enumerate(history["rounds"]):
        order = [portable_path(path) for path in paths]
        rng.shuffle(order)
        if block["training_round"] != index + 1 or [row["scenario"] for row in block["training"]] != order:
            raise ValueError("Training day order differs from Experiment 3")
        for day_index, row in enumerate(block["training"]):
            progress = index * len(paths) + day_index
            epsilon = pilot.epsilon_start + (pilot.epsilon_end - pilot.epsilon_start) * progress / max(1, total - 1)
            if row["epsilon"] != epsilon:
                raise ValueError("Training epsilon schedule differs from Experiment 3")


def run_balanced(args, requested_settings, root):
    name = NAMES[4]
    summary = root / "summaries" / f"{name}.csv"
    details = root / "details" / name
    archived = OUTPUT / "details" / NAMES[3]
    if not (archived / "run.json").is_file():
        raise ValueError("Experiment 4 needs the original completed Experiment 3 receipt and checkpoints")
    model_paths = [OUTPUT / "models" / f"round-{i}.json" for i in (1, 2)]
    originals = [read_json(path) for path in model_paths]
    loaded = [load_model(path) for path in model_paths]
    demand, settings, rewards, _, threshold = loaded[0]
    if requested_settings != settings or args.threshold != threshold:
        raise ValueError("Experiment 4 requires the same relocation settings and threshold as Experiment 3")
    pilot = Pilot()
    for i, (model, (d, s, r, _, t)) in enumerate(zip(originals, loaded, strict=True), start=1):
        if ((d, s, r, t) != (demand, settings, rewards, threshold)
                or Pilot(**model["training"]) != pilot or model["checkpoint"]["training_round"] != i):
            raise ValueError("Expected the two compatible ordinary Experiment 3 checkpoints")

    cohorts = datasets(tuple(COHORTS), details / "logs")
    training = [item.path for item in cohorts["training"]]
    validation = [item.path for item in cohorts["validation"]]
    fingerprints = code_fingerprints()
    if not any(cached(OUTPUT, 3, run_key(3, cohorts, settings, threshold, code)) for code in fingerprints):
        raise ValueError("Experiment 3 files, source version or scenario inputs do not match the saved receipt")
    inputs = {group: [{"path": portable_path(d.path), "seed": d.seed, "day": d.index,
                       "split": d.split, "fingerprint": d.input_signature} for d in cohort]
              for group, cohort in cohorts.items()}
    for model in originals:
        if model["inputs"] != inputs or model["training_inputs"] != [portable_path(p) for p in training] or (
                model["validation_inputs"] != [portable_path(p) for p in validation]):
            raise ValueError("Scenario paths or fingerprints differ from Experiment 3")

    receipt = read_json(archived / "run.json")
    key = signature((run_key(4, cohorts, settings, threshold, fingerprints[0]), receipt))
    if any(cached(root, 4, signature((run_key(4, cohorts, settings, threshold, code), receipt)))
           for code in fingerprints):
        print(f"Reused compatible result: {summary}")
        return
    checkpoints = [root / "models" / f"experiment4-balanced-round-{i}.json" for i in (1, 2)]
    weights_path = details / "weights.json"
    if summary.exists() or weights_path.exists() or any(p.exists() for p in checkpoints) or any(
        p.exists() for p in (details / "round-1-plans", details / "round-2-plans")
    ):
        raise ValueError("Experiment 4 already has partial or incompatible results. Keep them and use --reproduce.")

    history = read_json(archived / "history.json")
    verify_order(training, history, pilot)
    strict = [day for day in history["reference"] if day["policy"] == "strict"]
    heuristic = [day for day in history["reference"] if day["policy"] == "heuristic"]
    print("Reusing Experiment 3 outcomes and checking archived relocation decisions for the new diagnostics.", flush=True)
    heuristic, exact_heuristic = audit_saved(
        validation, "heuristic", heuristic, archived / "reference-plans", demand, settings, rewards,
        weights=None, threshold=threshold, workers=args.workers,
    )
    floor = max(aggregate(strict)["critical_on_time"], aggregate(heuristic)["critical_on_time"])
    if any(model["critical_floor"] != floor for model in originals):
        raise ValueError("The archived reference policies do not reproduce the Experiment 3 eligibility floor")
    baseline_diagnostics = {"strict": strict, "heuristic": heuristic, "ordinary": []}
    exact = {"heuristic": exact_heuristic}
    rows = [comparison_row("strict", 0, strict), comparison_row("heuristic", 0, heuristic)]
    weights_by_round = {"ordinary": {}, "balanced": {}}
    for model, block in zip(originals, history["rounds"], strict=True):
        number = block["training_round"]
        old, exact[f"ordinary_round_{number}"] = audit_saved(
            validation, "learned", block["validation"], archived / f"round-{number}-plans",
            demand, settings, rewards, weights=model["weights"], threshold=threshold, workers=args.workers,
        )
        baseline_diagnostics["ordinary"].append({"training_round": number, "validation": old})
        rows.append(comparison_row("ordinary_rl", number, old, training=block["training"],
                                   weights=model["weights"], eligible=model["checkpoint"]["eligible"]))
        weights_by_round["ordinary"][number] = dict(zip(model["features"], model["weights"], strict=True))

    def save_round(row, weights, metadata):
        number = row["training_round"]
        save_json(checkpoints[number - 1], {**metadata, "inputs": inputs, "weights": weights, "checkpoint": row})
        weights_by_round["balanced"][number] = dict(zip(metadata["features"], weights, strict=True))
        save_json(weights_path, weights_by_round)

    _, rounds, winner, _ = fit(
        training, validation, demand, settings, rewards, replace(pilot, exploration="balanced"),
        threshold=threshold, workers=args.workers, output=details, reference=strict + heuristic,
        audit_moves=True, save_round=save_round,
    )
    balanced_history_path = details / "history.json"
    updated = read_json(balanced_history_path)
    verify_order(training, updated, pilot)
    for (row, weights), block in zip(rounds, updated["rounds"], strict=True):
        rows.append(comparison_row("balanced_rl", row["training_round"], block["validation"],
                                   training=block["training"], weights=weights, eligible=row["eligible"]))
    baseline_path = details / "baseline-diagnostics.json"
    save_json(baseline_path, {**baseline_diagnostics, "verified_exact_saved_plans": exact})
    selection = details / "selection.json"
    winner_path = checkpoints[winner["training_round"] - 1] if winner["policy"] == "learned" else None
    save_json(selection, {"selected": winner, "model": portable_path(winner_path) if winner_path else None,
                          "critical_floor": floor})
    save_csv(summary, rows)
    files = [summary, weights_path, balanced_history_path, baseline_path, selection, *checkpoints]
    save_json(details / "run.json", {"key": key, "experiment3_key": receipt["key"], "files": {
        path.relative_to(root).as_posix(): digest(path.read_bytes()) for path in files}})
    print(f"Main CSV: {summary}")
