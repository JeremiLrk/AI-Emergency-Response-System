"""Incremental allocation learning and bounded experiments on distinct development days."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import median, mean
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from random import Random
from tempfile import mkdtemp
from time import perf_counter

from emergency_response.learning.allocation.learner import AllocationQ
from emergency_response.learning.allocation.deferral import DeferralQ, MIN_SLACK, MIN_OCCUPATION, WAIT
from emergency_response.learning.relocation.learner import Rewards
from emergency_response.learning.relocation.training import ROAD_CONFIG, SOLVER
from emergency_response.project_paths import portable_path
from experiments.late_admission.common import digest, read_json, save_csv, save_json

from .study import OUTPUT, TRAIN, ADDITIONAL, SELECTION, evaluate, inputs, describe, run_day, aggregate, dataset

ROOT = OUTPUT / "final-study"
TRAIN_SEEDS = (*TRAIN, *ADDITIONAL, 2503, 2521, 2531, 2539, 2543, 2549, 2551, 2557,
               2579, 2591, 2593, 2609, 2617, 2621, 2633, 2647)
SELECT_SEEDS = (*SELECTION, 2473, 2477)
CONFIRM_SEEDS = (2657, 2659, 2663, 2671)
MILESTONES = (12, 24, 48, 96)
FIXED = [(p, p, None, False, 60) for p in ("strict", "scarce", "spatial")]


def config(name, weights, mode="learned"):
    return name, mode, weights, False, 60


def training(root, days, paths, name, milestones, planned, *, variant="common", seed=31, mode="learned", record_workload=False):
    model, rng = (DeferralQ() if mode == "deferral" else AllocationQ(shared=True, workload_aware=mode == "workload-learned")), Random(seed)
    rows, configurations = [], []
    for index, day in enumerate(days, 1):
        epsilon = .30 - .20 * (index-1) / (planned-1)
        options = {} if variant == "common" else {"training_variant": variant}
        started = perf_counter()
        row = run_day(day, paths, mode, learner=model, epsilon=epsilon, rng=rng, **options)
        rows.append({**row, **({"workload": day.scale} if record_workload else {}), "episode": index, "epsilon": epsilon, "episode_seconds": perf_counter()-started})
        if index % 12 == 0:
            print(f"{name}: {index}/{len(days)}", flush=True)
        if index in milestones:
            label = f"learned-shared-{name}-{index}"
            save_json(root/"models"/f"{label}.json", {
                "weights": model.weights, "feature_names": model.feature_names, "feature_version": model.feature_version,
                "alpha": model.alpha, "gamma": model.gamma, "learner_seed": seed, "training_round": 1,
                "training_variant": variant, "mode": mode, "trained_days": describe(days[:index]),
                "training_reward": {"overtime_points_per_hour": 1 if variant == "overtime" else .5,
                                    "preservation_scale": .30 if variant == "preservation" else 0,
                                    "normalize_by": 12},
                **({"training_workloads": [d.scale for d in days[:index]]} if record_workload else {}),
                "deferral": {"wait": WAIT, "minimum_slack": MIN_SLACK, "minimum_occupation": MIN_OCCUPATION}
                if mode == "deferral" else None,
                "fitting_paths": [portable_path(p) for p in paths], "planned_days": planned,
                "epsilon": [0.30, 0.10], "last_epsilon": epsilon, "common_reward": asdict(Rewards()),
                "routing": ROAD_CONFIG, "solver": SOLVER, "response_cap_seconds": 60,
            })
            save_json(root/"details"/f"{name}-training.json", rows)
            configurations.append(config(label, model.weights, mode))
    return configurations


def verify_disjoint(*cohorts):
    signatures = [d.input_signature for cohort in cohorts for d in cohort]
    if len(set(signatures)) != len(signatures):
        raise ValueError("Duplicated development or training input")


def write_curve(root, evaluations):
    episodes = read_json(root/"details"/"common-training.json")
    rows = []
    for row in aggregate(evaluations):
        name = row["policy"]
        if name.startswith("learned-shared-common-"):
            n = int(name.rsplit("-", 1)[1])
            learning = [x["learning"] for x in episodes[:n]]
            updates = sum(d["updates"] for d in learning)
            row.update(training_days=n, training_updates=updates, epsilon_at_checkpoint=episodes[n-1]["epsilon"],
                       training_seconds=sum(x["episode_seconds"] for x in episodes[:n]),
                       mean_abs_td=sum(d["mean_abs_td"]*d["updates"] for d in learning)/max(1, updates),
                       max_abs_td=max(d["max_abs_td"] for d in learning))
            for action in ("strict", "scarce", "spatial"):
                counts, signed, _ = zip(*(d.get("td_by_action", {}).get(action, (0, 0., 0.)) for d in learning))
                row[f"{action}_updates"] = sum(counts)
                row[f"{action}_mean_signed_td"] = sum(signed)/sum(counts) if sum(counts) else None
                for reason in ("greedy", "explore"):
                    key = f"{reason}_{action}"
                    row[key] = sum(d.get(key, 0) for d in learning)
        rows.append(row)
    save_csv(root/"summaries"/"learning_curve.csv", rows)


def initial(root, workers):
    days = inputs(root, TRAIN_SEEDS, "training")
    selection = inputs(root, SELECT_SEEDS, "validation")
    verify_disjoint(days, selection)
    paths = tuple(d.path for d in days[:12])
    save_json(root/"details"/"inputs.json", {"training": describe(days), "selection": describe(selection),
                                           "fitting": describe(days[:12]), "confirmation_seeds": CONFIRM_SEEDS})
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        variants = training(root, days, paths, "common", MILESTONES, 96)
        reference_and_checkpoints = evaluate(pool, selection, paths, FIXED+variants)
    save_json(root/"details"/"curve-evaluations.json", reference_and_checkpoints)
    write_curve(root, reference_and_checkpoints)
    print("Completed the 96-day common-reward learning curve", flush=True)


def reward_trial(root, workers, variant):
    days = inputs(root, TRAIN_SEEDS[:12], "training")
    selection = inputs(root, SELECT_SEEDS, "validation")
    verify_disjoint(days, selection)
    paths = tuple(d.path for d in days[:12])
    options = training(root, days, paths, variant, (24, 48), 96, variant=variant)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = evaluate(pool, selection, paths, options)
    save_json(root/"details"/f"{variant}-evaluations.json", rows)
    print(f"{variant} selection: {[(r['policy'], r['critical_on_time'], r['on_time']) for r in aggregate(rows)]}",
          flush=True)


def probe(task):
    day, paths, paired = task
    baseline = run_day(day, paths, "deferral-probe")
    offers = baseline["deferral_offers"]
    outcome = {x["incident"]: x for x in baseline["outcomes"]}
    teams = {}
    for member in baseline["commitments"]:
        entry = teams.setdefault(member["incident"], [member["arrival"], member["completion"]-member["departure"]])
        entry[0] = max(entry[0], member["arrival"])
    flexible = {key: pair for key, pair in teams.items() if outcome[key]["priority"] in ("Medium", "Low")}
    with_slack = {key: pair for key, pair in flexible.items() if outcome[key]["deadline"]-pair[0] >= MIN_SLACK}
    for offer in offers:
        # Count opportunity before viewing the forced branch outcome.
        later = [x for x in outcome.values() if offer["time"] < x["release"] < offer["time"]+offer["occupation_seconds"]
                 and x["priority"] in ("Critical", "High") and set(x["skills"]).intersection(offer["rare"])]
        offer.update(urgent_followups=len(later), missed_followups=sum(x["status"] != "met" for x in later))
    branch_row = None
    if offers and paired:
        # The first eligible action on a predetermined training day is the sampled branch.
        point = offers[0]
        branch = run_day(day, paths, "deferral-probe", force=(point["time"], point["incident"]))
        if branch["deferred"] != 1:
            raise ValueError("Forced paired replay did not reproduce its targeted decision")
        start, end = point["time"], point["time"]+1800
        changed = {x["incident"]: x for x in branch["outcomes"]}
        transitions = [{"incident": k, "priority": v["priority"], "release": v["release"],
                        "before": v["status"], "after": changed[k]["status"]}
                       for k, v in outcome.items() if v["status"] != changed[k]["status"]]
        branch_row = {"target": point, "target_on_time": changed[point["incident"]]["status"] == "met",
                      "changes": transitions,
                      "release_window_changes": [x for x in transitions if start <= x["release"] <= end],
                      "normal_busy_at_window_end": sum(x["departure"] <= end < x["completion"]
                                                       for x in baseline["commitments"]),
                      "branch_busy_at_window_end": sum(x["departure"] <= end < x["completion"]
                                                       for x in branch["commitments"]),
                      **{"delta_"+key: branch[key]-baseline[key] for key in
                         ("critical_on_time", "high_on_time", "on_time", "reward", "overtime_seconds")},
                      "validated": baseline["validated"] and branch["validated"]}
    return {"scenario": baseline["scenario"], "offers": offers, "paired_branch": branch_row,
            "flexible_assignments": len(flexible), "flexible_with_slack": len(with_slack),
            "flexible_with_slack_and_occupation": sum(pair[1] >= MIN_OCCUPATION for pair in with_slack.values())}


def deferral_trial(root, workers):
    days = inputs(root, TRAIN_SEEDS[:12], "training")
    selection = inputs(root, SELECT_SEEDS, "validation")
    audit_days = inputs(root, (1993, 2081), "validation")
    verify_disjoint(days, selection, audit_days)
    paths = tuple(d.path for d in days[:12])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        audit_rows = list(pool.map(probe, [(d, paths, False) for d in audit_days]+
                                  [(d, paths, True) for d in days[:8]]))
        save_json(root/"details"/"deferral-audit-and-paired.json", audit_rows)
        count = sum(len(r["offers"]) for r in audit_rows[:8])
        print(f"Deferral audit: {count} offers on 8 development days", flush=True)
        reference = [("fixed-deferral", "fixed-deferral", None, False, 60)]
        fixed = evaluate(pool, selection, paths, reference)
        save_json(root/"details"/"deferral-fixed-evaluations.json", fixed)
        if count:
            options = training(root, days, paths, "deferral", (12, 24, 48), 48, mode="deferral")
            learned = evaluate(pool, selection, paths, options)
        else:
            learned = []
    save_json(root/"details"/"deferral-evaluations.json", fixed+learned)


def paired_rows(rows):
    references = {(r["fingerprint"], r["policy"]): r for r in rows
                  if r["policy"] in ("strict", "scarce", "spatial", "fixed-deferral")}
    for row in rows:
        policy = row["policy"]
        if policy == "strict":
            continue
        labels = ["strict"]
        if policy.startswith("learned"):
            labels.extend(["fixed-deferral"] if "-deferral-" in policy else ["scarce", "spatial"])
        for label in labels:
            base = references.get((row["fingerprint"], label))
            if base is not None:
                yield {"policy": policy, "baseline": label, "scenario": row["scenario"], **{
                    "delta_"+key: row[key]-base[key] for key in ("critical_on_time", "high_on_time", "on_time",
                        "incident_seconds", "overtime_seconds", "reward")}}


def summarize_stage(rows):
    data = {r["policy"]: r for r in aggregate(rows)}
    paired = list(paired_rows(rows))
    for label, summary in data.items():
        subset = [r for r in rows if r["policy"] == label]
        summary.update({key: sum(r.get(key, 0) for r in subset)
                        for key in ("deferred", "deferred_on_time", "deferred_unhandled", "intentional_wait_seconds")})
        for priority in ("critical", "high", "medium", "low"):
            field, count = priority+"_mean_response_seconds", priority+"_on_time"
            n = sum(r[count] for r in subset)
            summary[field] = sum(r[field]*r[count] for r in subset if r[count])/n if n else None
        differences = [r["delta_critical_on_time"] for r in paired if r["policy"] == label and r["baseline"] == "strict"]
        if differences:
            summary.update(critical_days_up=sum(n>0 for n in differences),
                           critical_days_tied=sum(n==0 for n in differences),
                           critical_days_down=sum(n<0 for n in differences),
                           mean_daily_critical_delta=mean(differences), median_daily_critical_delta=median(differences))
        base = data["strict"]
        summary["within_5_percent_overtime"] = summary["overtime_seconds"] <= 1.05*base["overtime_seconds"]
        summary["eligible"] = eligible(summary, base)
    return list(data.values())


def eligible(row, baseline):
    return (row["critical_on_time"] >= baseline["critical_on_time"]
            and row["high_on_time"] >= baseline["high_on_time"]
            and row["on_time"] >= baseline["on_time"] and row["overtime_seconds"] <= 1.05*baseline["overtime_seconds"])


def rank(row):
    return row["critical_on_time"], row["high_on_time"], row["on_time"], row["reward"], -row["overtime_seconds"]


def read_config(root, name):
    if name in {p[0] for p in FIXED}:
        return next(p for p in FIXED if p[0] == name)
    if name == "fixed-deferral":
        return name, name, None, False, 60
    model = read_json(root/"models"/f"{name}.json")
    mode = model.get("mode", "learned")
    learner = DeferralQ(model["weights"]) if mode == "deferral" else AllocationQ(model["weights"], shared=True, workload_aware=mode == "workload-learned")
    if (model["feature_version"] != learner.feature_version or tuple(model["feature_names"]) != learner.feature_names
            or model["routing"] != ROAD_CONFIG or model["solver"] != SOLVER
            or model["gamma"] != learner.gamma or model["alpha"] != learner.alpha):
        raise ValueError("Checkpoint metadata is incompatible")
    return config(name, learner.weights, mode)


def exports(root, stages):
    save_json(root/"details"/"per-day.json", stages)
    save_csv(root/"details"/"per-day.csv", [
        {"stage": stage, **{k: v for k, v in r.items() if not isinstance(v, (list, dict))}}
        for stage, rows in stages.items() for r in rows])
    save_csv(root/"details"/"paired.csv", [{"stage": stage, **r} for stage, rows in stages.items() for r in paired_rows(rows)])
    target = root/"summaries"/"final_allocation.csv"
    save_csv(target, [{"stage": stage, **r} for stage, rows in stages.items() for r in summarize_stage(rows)])
    print(f"Main CSV: {target}", flush=True)


def finish(root, workers):
    inputs_manifest = read_json(root/"details"/"inputs.json")
    fitting = inputs(root, TRAIN, "training")
    selection = inputs(root, SELECT_SEEDS, "validation")
    if describe(fitting) != inputs_manifest["fitting"] or describe(selection) != inputs_manifest["selection"]:
        raise ValueError("Study datasets changed")
    development = [r for name in ("curve", "overtime", "preservation", "deferral")
                   for r in read_json(root/"details"/f"{name}-evaluations.json")]
    summary = summarize_stage(development)
    by_name = {r["policy"]: r for r in summary}
    best_learned = max((r for r in summary if r["policy"].startswith("learned")),
                       key=lambda r: (r["eligible"], *rank(r)))["policy"]
    strongest_eligible = max((r for r in summary if r["eligible"]), key=rank)["policy"]
    best_allocator = max((r for r in summary if r["policy"].startswith("learned") and "-deferral-" not in r["policy"]),
                         key=lambda r: (r["eligible"], *rank(r)))["policy"]
    best_deferral = max((r for r in summary if r["policy"].startswith("learned") and "-deferral-" in r["policy"]),
                        key=lambda r: (r["eligible"], *rank(r)), default=None)
    chosen = ["strict", "scarce", "spatial", "fixed-deferral", best_allocator, strongest_eligible]
    if best_deferral:
        chosen.append(best_deferral["policy"])
    names = list(dict.fromkeys(chosen))
    paths = tuple(d.path for d in fitting)
    confirmation = inputs(root, CONFIRM_SEEDS, "validation")
    known = {r["fingerprint"] for key in ("training", "selection") for r in inputs_manifest[key]}
    new = {d.input_signature for d in confirmation}
    if known & new or len(new) != len(confirmation):
        raise ValueError("Confirmation scenario overlap")
    manifest = {"confirmation": describe(confirmation), "selection": by_name,
                "best_learned": best_learned, "selected_challenger": strongest_eligible, "policies": names,
                "training_inputs": inputs_manifest["training"], "selection_inputs": inputs_manifest["selection"],
                "rule": "At least strict Critical, High and total timeliness; overtime at most 105% of strict. "
                        "Rank eligible challengers by Critical, High, total, common reward, then overtime.",
                "checkpoints": {name: digest((root/"models"/f"{name}.json").read_bytes())
                                for name in names if name.startswith("learned")},
                "fitting": describe(fitting)}
    save_json(root/"details"/"frozen.json", manifest)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        confirmed = evaluate(pool, confirmation, paths, [read_config(root, name) for name in names])
    exports(root, {"selection": development, "confirmation": confirmed})
    final = {r["policy"]: r for r in summarize_stage(confirmed)}
    chosen_row = final[strongest_eligible]
    recommend = strongest_eligible if chosen_row["eligible"] and rank(chosen_row) > rank(final["strict"]) else "strict"
    save_json(root/"details"/"recommendation.json", {"recommended_policy": recommend,
              "preselected_learned": best_learned, "confirmation": final})
    print(f"Recommended policy: {recommend}. Preserved learned checkpoint: {best_learned}", flush=True)


def held_out(study_root, workers):
    manifest = read_json(study_root/"details"/"frozen.json")
    recommendation = read_json(study_root/"details"/"recommendation.json")
    folder = OUTPUT/"held-out-runs"
    folder.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="allocation-final-", dir=folder))
    fitting = inputs(root, TRAIN, "training")
    if describe(fitting) != manifest["fitting"]:
        raise ValueError("Frozen fitting inputs have changed")
    for name, fingerprint in manifest["checkpoints"].items():
        if digest((study_root/"models"/f"{name}.json").read_bytes()) != fingerprint:
            raise ValueError(f"Frozen checkpoint changed: {name}")
    names = list(dict.fromkeys(["strict", recommendation["recommended_policy"], manifest["best_learned"]]))
    if "-deferral-" in manifest["best_learned"]:
        names.append("fixed-deferral")
    else:
        names.extend(["scarce", "spatial"])
    configurations = [read_config(study_root, name) for name in dict.fromkeys(names)]
    days = dataset(73, "evaluation", 8, root)
    used = {r["fingerprint"] for key in ("training_inputs", "selection_inputs", "confirmation")
            for r in manifest[key]}
    if any(d.input_signature in used for d in days):
        raise ValueError("Held-out scenario overlap")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        rows = evaluate(pool, days, tuple(d.path for d in fitting), configurations)
    exports(root, {"held-out": rows})
    save_json(root/"details"/"held-out-inputs.json", {"study": portable_path(study_root), "days": describe(days)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", choices=["allocation-final"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--held-out", type=Path)
    parser.add_argument("--curve-only", action="store_true")
    parser.add_argument("--component", choices=["overtime", "preservation", "deferral", "finish"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.held_out:
        if args.reproduce or args.component or args.curve_only:
            parser.error("--held-out requires a completed frozen study and no development flags")
        held_out(args.held_out, args.workers)
        return
    root = ROOT
    if args.reproduce:
        folder = OUTPUT/"reproductions"
        folder.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="allocation-final-", dir=folder))
    if args.component:
        existing = root/"details"/("frozen.json" if args.component == "finish" else f"{args.component}-evaluations.json")
        if existing.exists():
            parser.error("Completed component preserved")
        if args.component == "finish":
            finish(root, args.workers)
        elif args.component == "deferral":
            deferral_trial(root, args.workers)
        else:
            reward_trial(root, args.workers, args.component)
        return
    if (root/"details"/"inputs.json").exists():
        parser.error("Existing final study preserved. Pass --reproduce.")
    initial(root, args.workers)
    if not args.curve_only:
        for variant in ("overtime", "preservation"):
            reward_trial(root, args.workers, variant)
        deferral_trial(root, args.workers)
        finish(root, args.workers)


if __name__ == "__main__":
    main()
