"""Validate saved fits, run missing configurations and extract experiment tables."""
from collections import Counter
import csv
from math import isclose, isfinite
from pathlib import Path
from random import Random
import sys

from catalog import HISTORY, MAIN, OUTPUT, PRIORITIES, REWARDS, ROOT, experiment_name
from common import log_command, read_json, save_csv, save_json, signature
from train_dispatch import ROUTING, SOLVER, checkpoint_key, load_checkpoint, reward_key, totals

OPTIONAL_WORK = .03


def score(priority, table):
    return sum(table[kind][i] * priority[p][kind]
               for i, p in enumerate(PRIORITIES) for kind in ("on_time", "late"))


def fit_metadata(model):
    round_ = model["best_round"]
    return {
        "learner_seed": model["training_seed"], "training_generator_seed": model["generator_seed"],
        "distinct_training_days": model["training_days"], "planned_training_rounds": model["rounds"],
        "checkpoint_round": round_, "training_episodes": round_ * model["training_days"],
        "alpha": model["alpha"], "epsilon_start": model["epsilon_start"], "epsilon_end": model["epsilon_end"],
        "optional_initial_q": model["optional_initial_q"], "random_training_ties": model["random_training_ties"],
        "training_critical_on_time_reward": model["rewards"]["on_time"][0],
        "training_reward_table": str(model["rewards"]),
    }


def scenario_counts(days):
    result = {}
    for day in days:
        with (day.path / "incidents.csv").open(newline="", encoding="utf-8-sig") as file:
            result[day.path.name] = Counter(row["priority"] for row in csv.DictReader(file))
    return result


def verified_fit(path, fit, days, counts):
    try:
        model, _, _ = load_checkpoint(path / "model.json")
        best, _, _ = load_checkpoint(path / "reward_best_model.json")
        data = read_json(path / "training.json")
        expected = {
            "training_seed": fit.seed, "exploration_seed": fit.seed + 1, "generator_seed": 137,
            "training_days": fit.days, "rounds": fit.rounds, "alpha": fit.alpha,
            "epsilon_start": fit.start, "epsilon_end": fit.end, "optional_initial_q": 0.0,
            "random_training_ties": False, "optional_work_limit": OPTIONAL_WORK, "rewards": REWARDS[fit.reward],
        }
        for field, value in expected.items():
            if model[field] != value or best[field] != value:
                raise ValueError(f"{field} differs from the recorded configuration")
        if Path(model["data"]).name != MAIN.name or best["data"] != model["data"]:
            raise ValueError("unexpected historical dataset identifier")
        identities = [day.input_signature for day in days]
        sidecar = path / "dataset-signature.json"
        if path.parent != HISTORY and not sidecar.is_file():
            raise ValueError("missing dataset signature for this new run")
        if sidecar.exists() and read_json(sidecar) != signature(identities):
            raise ValueError("dataset input fingerprint changed")
        training = [day.path.name for day in days if day.split == "training"][:fit.days]
        validation = [day.path.name for day in days if day.split == "validation"]

        def check_rows(rows, names, policy):
            actual = [row["scenario"] for row in rows]
            if actual != names:
                raise ValueError(f"unexpected {policy} day list")
            for row in rows:
                if row["policy"] != policy:
                    raise ValueError("wrong policy in training history")
                for priority in PRIORITIES:
                    group = row["priority"][priority]
                    if (group["released"] != counts[row["scenario"]][priority]
                            or group["released"] != sum(group[state] for state in ("on_time", "late", "unhandled"))):
                        raise ValueError("incident counts differ from the input or are inconsistent")
                for state in ("on_time", "late", "unhandled"):
                    if row[state] != sum(group[state] for group in row["priority"].values()):
                        raise ValueError("priority counts disagree with totals")
                if not isclose(row["reward"], score(row["priority"], expected["rewards"]), abs_tol=1e-8):
                    raise ValueError("reward disagrees with outcomes")

        baseline, history = data["preserve_validation"], data["history"]
        check_rows(baseline, validation, "preserve")
        floor = totals(baseline)["critical_on_time"]
        if model["critical_floor"] != floor or best["critical_floor"] != floor or len(history) != fit.rounds:
            raise ValueError("incomplete history or mismatched Critical floor")
        primary_key, selected = checkpoint_key(baseline, floor), 0
        reward_best = None
        order_rng = Random(fit.seed)
        for index, row in enumerate(history, 1):
            if row["round"] != index:
                raise ValueError("training rounds out of order")
            order = training.copy()
            order_rng.shuffle(order)
            check_rows(row["train"], order, "learned")
            check_rows(row["validation"], validation, "learned")
            for step, episode in enumerate(row["train"], (index - 1) * fit.days):
                epsilon = fit.start - (fit.start - fit.end) * step / max(1, fit.days * fit.rounds - 1)
                if not isclose(episode["epsilon"], epsilon, abs_tol=1e-12):
                    raise ValueError("training epsilon schedule differs")
            if len(row["weights"]) != len(model["weights"]) or not all(map(isfinite, row["weights"])):
                raise ValueError("invalid round weights")
            key = checkpoint_key(row["validation"], floor)
            if row["eligible"] != (key is not None):
                raise ValueError("eligibility differs from the trainer's rule")
            if key is not None and key > primary_key:
                primary_key, selected = key, index
            raw_key = reward_key(totals(row["validation"]))
            if reward_best is None or raw_key > reward_best[0]:
                reward_best = raw_key, index
        for checkpoint, expected_round in ((model, selected), (best, reward_best[1])):
            expected_weights = history[expected_round - 1]["weights"] if expected_round else [0.] * len(model["weights"])
            if (checkpoint["best_round"] != expected_round or checkpoint["weights"] != expected_weights
                    or checkpoint["last_weights"] != history[-1]["weights"]):
                raise ValueError("checkpoint is inconsistent with training history")
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        raise ValueError(f"Incomplete or incompatible fit at {path}: {error}. Preserve it and use --reproduce "
                         "for a separate copy, or move an incomplete workflow run aside before retrying.") from error
    return model, best, data


def fit_path(fit, reproduction=None):
    if reproduction is not None:
        return reproduction / "models" / fit.run
    historic = HISTORY / fit.run
    return historic if historic.exists() else OUTPUT / "models" / fit.run


def produce_fit(fit, days, counts, reproduction, logs, workers, cache, *, allow_training):
    path = fit_path(fit, reproduction)
    if path.exists():
        print(f"Checking saved fit  {path}", flush=True)
        return path, verified_fit(path, fit, days, counts)
    if not allow_training:
        raise ValueError(f"Required frozen model missing at {path}. Complete its training experiment first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    reward_file = logs.parent / "reward-configs" / f"{fit.reward}.json"
    command = [sys.executable, "-B", "train_dispatch.py", "train", "--days", str(MAIN),
               "--generator-seed", "137", "--seed", str(fit.seed), "--training-days", str(fit.days),
               "--rounds", str(fit.rounds), "--alpha", str(fit.alpha), "--epsilon-start", str(fit.start),
               "--epsilon-end", str(fit.end), "--optional-work", str(OPTIONAL_WORK), "--optional-initial-q", "0",
               "--rewards", str(reward_file), "--validation-cache", str(cache), "--workers", str(workers),
               "--output", str(path)]
    log_command(command, logs / f"{fit.run}.log")
    save_json(path / "dataset-signature.json", signature([day.input_signature for day in days]))
    return path, verified_fit(path, fit, days, counts)


def training_report(number, fits, results, output):
    rows = []
    for label, (fit, (path, (model, best, data))) in enumerate(zip(fits, results), 1):
        history, baseline = data["history"], data["preserve_validation"]
        variants = [("preserve", 0), *(("training_round", h["round"]) for h in history),
                    ("primary", model["best_round"]), ("reward_best", best["best_round"])]
        for kind, round_ in variants:
            selected = history[round_ - 1]["validation"] if round_ else baseline
            train = [row for h in history[:round_] for row in h["train"]]
            priority = {p: {k: sum(row["priority"][p][k] for row in selected)
                            for k in ("on_time", "late", "unhandled")} for p in PRIORITIES}
            base = totals(baseline)
            total = totals(selected)
            row = {
                "experiment": experiment_name(number), "configuration": chr(64 + label), "run": fit.run,
                "artifact": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                "policy": "learned" if round_ else "preserve", "checkpoint": kind, "generator_seed": 137,
                **fit_metadata({**model, "best_round": round_}), "reward_configuration": fit.reward,
                "eligible": total["critical_on_time"] >= model["critical_floor"], "evaluation_split": "validation",
                "critical_floor": model["critical_floor"], "critical_on_time_delta": total["critical_on_time"] - base["critical_on_time"],
                "configured_reward": total["reward"], "configured_reward_delta": total["reward"] - base["reward"],
                "original_reward": score(priority, REWARDS["original"]),
                "critical36_reward": score(priority, REWARDS["critical36"]),
                **{f"{p.lower()}_{k}": value for p, metrics in priority.items() for k, value in metrics.items()},
                **{k: sum(r[k] for r in selected) for k in ("on_time", "late", "unhandled")},
                **{f"action_{a}": sum(r["actions"].get(a, 0) for r in selected)
                   for a in ("preserve", "accept_one", "accept")},
                "updates": sum(r["updates"] for r in train),
                "max_absolute_td": max((r["max_absolute_td"] for r in train), default=None),
                "weight_norm": train[-1]["weight_norm"] if train else 0,
                "training_wall_seconds": data.get("wall_seconds"),
                **ROUTING, **SOLVER, "optional_work_limit": model["optional_work_limit"],
            }
            rows.append(row)
            if kind == "primary":
                print(f"{fit.run}  selected round {round_}  Critical on time {total['critical_on_time']}  "
                      f"common original reward {row['original_reward']}", flush=True)
    save_csv(output / f"{experiment_name(number)}.csv", rows)
    return rows
