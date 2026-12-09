"""Reproduce the paired 16-day initialization comparison on development data."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

from emergency_response.learning.late_admission.learner import FEATURE_NAMES, FEATURE_SCALES, FEATURE_VERSION, LinearQ, RewardTable
from emergency_response.learning.late_admission.training import Day, ROUTING, SOLVER, load_checkpoint, load_splits, reward_key, run_day, totals, write_json


ALPHA, EPSILON, OPTIONAL_WORK = .003, .35, .03
INITIAL_VALUES = {"zero": 0.0, "optimistic": 1.0}
STATE_PROBES = ("open_Critical", "overdue_Critical", "overdue_High", "overdue_Medium",
                "anchor_urgent_skill_delay")
BATCH_PROBES = ("extra_responder_seconds", "after_urgent_skill_delay")
PROBE_INDICES = {name: FEATURE_NAMES.index(f"preserve/{name}") for name in STATE_PROBES}
PROBE_INDICES.update({name: FEATURE_NAMES.index(name) for name in BATCH_PROBES})
REWARDS = RewardTable()


class Probe:
    """Measure live scores and clipping of active features at genuine choices."""

    def __init__(self, learner):
        self.learner = learner
        self.values = defaultdict(list)
        self.margins = defaultdict(list)
        self.saturation = defaultdict(Counter)

    def __call__(self, options, action):
        if len(options) == 1:
            return
        scores = {a: self.learner.value(phi) for a, phi in options.items()}
        for label, value in scores.items():
            self.values[label].append(value)
            if label != "preserve":
                self.margins[label].append(scores["preserve"] - value)
        for name in STATE_PROBES:
            self._record_feature(name, options["preserve"][PROBE_INDICES[name]])
        for label, features in options.items():
            if label != "preserve":
                for name in BATCH_PROBES:
                    self._record_feature(name, features[PROBE_INDICES[name]])

    def _record_feature(self, name, value):
        self.saturation[name]["n"] += 1
        self.saturation[name]["zero"] += value == 0
        self.saturation[name]["at_one"] += value == 1

    def report(self):
        def summarize(values):
            return {key: {"n": len(series), "min": min(series), "median": median(series), "max": max(series)}
                    for key, series in values.items()}

        return {"q": summarize(self.values), "preserve_margin": summarize(self.margins),
                "saturation": self.saturation}


def scenario_hash(day):
    digest = sha256()
    for path in sorted(day.iterdir()):
        if path.is_file():
            digest.update(path.name.encode() + b"\0" + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def settings():
    return {"feature_version": FEATURE_VERSION, "features": list(FEATURE_NAMES),
            "feature_scales": FEATURE_SCALES, "routing": ROUTING, "solver": SOLVER,
            "rewards": {key: list(values) for key, values in asdict(REWARDS).items()},
            "optional_work_limit": OPTIONAL_WORK, "alpha": ALPHA}


def trace_matches(trajectory, learner):
    return all(learner.select(options, 0, None) == action for options, action in trajectory)


def select_checkpoints(studied, preserve):
    """Keep the original floor and separate preference for trained reward."""
    def rank(row):
        model = row["model"]
        return (*reward_key(row["totals"]), -model["best_round"],
                model["initialization"] == "zero", -model["learner_seed"])

    eligible = [row for row in studied if row["totals"]["critical_on_time"] >= preserve["critical_on_time"]]
    best_trained = max(eligible, key=rank) if eligible else None
    by_reward = max(studied, key=rank)
    if best_trained is not None and reward_key(best_trained["totals"]) > reward_key(preserve):
        return best_trained, best_trained, by_reward
    return None, best_trained, by_reward


def reference(args):
    models = args.output / "reference"
    models.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    paths = load_splits(args.days)["validation"]
    if args.day:
        paths = [path for path in paths if path.name == args.day]
    if not paths:
        raise ValueError("No matching validation day")
    cities = {}
    for path in paths:
        day = Day.load(path, cities=cities)
        location = models / path.name
        location.mkdir()
        learner = LinearQ(alpha=ALPHA)
        trace = []
        rows = [run_day(day, "preserve", REWARDS, OPTIONAL_WORK, learner=learner,
                        output=location / "preserve", trace=lambda choices, action: trace.append((choices, action)))]
        for policy in ("accept_one", "accept"):
            rows.append(run_day(day, policy, REWARDS, OPTIONAL_WORK, output=location / policy))
        with gzip.open(args.cache / f"{path.name}.json.gz", "wt", encoding="utf-8") as file:
            json.dump({"hash": scenario_hash(path), "settings": settings(), "decisions": trace}, file)
        write_json(location / "results.json", rows)
        print(path.name, [totals([row]) for row in rows], flush=True)


def fit(args):
    started = perf_counter()
    paths = load_splits(args.days)["training"]
    fingerprints = {p.name: scenario_hash(p) for p in paths}
    if len(paths) != 16 or len(set(fingerprints.values())) != 16:
        raise ValueError("Use the development manifest with sixteen distinct training days")
    location = args.output / f"{args.initial}-{args.seed}"
    location.mkdir(parents=True, exist_ok=True)
    output = location / f"round-{args.round}.json"
    if output.exists():
        raise ValueError(f"{output} already exists")
    configuration = {**settings(), "learner_seed": args.seed, "generator_seed": 137,
                     "initialization": args.initial, "optional_initial_q": INITIAL_VALUES[args.initial],
                     "epsilon": EPSILON, "training_inputs": fingerprints}
    initial = tuple(INITIAL_VALUES[args.initial] if name in ("accept_one/bias", "accept/bias") else 0
                    for name in FEATURE_NAMES)
    if args.round > 1:
        prior = json.loads((location / f"round-{args.round - 1}.json").read_text(encoding="utf-8"))
        if prior["configuration"] != configuration:
            raise ValueError("Earlier training round used a different configuration")
        initial = prior["model"]["weights"]
    learner = LinearQ(alpha=ALPHA, weights=initial)
    seed = args.seed + 2 * (args.round - 1)
    rng = Random(seed + 1)
    Random(seed).shuffle(paths)
    rows = []
    cities = {}
    for path in paths:
        probe = Probe(learner)
        row = run_day(Day.load(path, cities=cities), "learned", REWARDS, OPTIONAL_WORK, learner=learner,
                      rng=rng, training=True, epsilon=EPSILON, trace=probe)
        rows.append({**row, "probe": probe.report(), "weight_norm": hypot(*learner.weights)})
        print(f"{args.initial}-{args.seed} round {args.round}: {len(rows)}/16 {path.name}", flush=True)
    model = {**configuration, "weights": learner.weights, "best_round": args.round}
    write_json(output, {"configuration": configuration, "model": model, "day_order_seed": seed,
                        "exploration_seed": seed + 1, "round": args.round, "training": rows,
                        "wall_seconds": perf_counter() - started})


def validate(args):
    paths = load_splits(args.days)["validation"]
    if not paths:
        raise ValueError("No validation split")
    fingerprints = {path: scenario_hash(path) for path in paths}
    configuration = settings()
    references = {}
    for path in paths:
        with gzip.open(args.cache / f"{path.name}.json.gz", "rt", encoding="utf-8") as file:
            reference = json.load(file)
        if reference["hash"] != fingerprints[path] or reference["settings"] != configuration:
            raise ValueError("Reference trajectory does not match the scenario or run settings")
        rows = json.loads((args.output / "reference" / path.name / "results.json").read_text(encoding="utf-8"))
        references[path] = (reference["decisions"], rows[0])
    cached = {path: [entry] for path, entry in references.items()}
    for path in paths:
        for saved in sorted(args.cache.glob(f"candidate-*-{path.name}.json.gz")):
            with gzip.open(saved, "rt", encoding="utf-8") as file:
                cached_fit = json.load(file)
            if cached_fit["hash"] != fingerprints[path] or cached_fit["settings"] != configuration:
                raise ValueError(f"Cached candidate does not match the scenario or run settings: {saved}")
            cached[path].append((cached_fit["decisions"], cached_fit["row"]))
    floor = totals([row for _, row in references.values()])["critical_on_time"]
    studied = []
    cities = {}
    loaded_days = {}
    for path in sorted(args.output.glob("*-*/round-*.json")):
        fitted = json.loads(path.read_text(encoding="utf-8"))
        model = fitted["model"]
        learner = LinearQ(alpha=ALPHA, weights=model["weights"])
        rows = []
        for day_path, catalog in cached.items():
            probe = Probe(learner)
            for trace, source in catalog:
                if trace_matches(trace, learner):
                    modes = defaultdict(Counter)
                    for options, action in trace:
                        probe(options, action)
                        _, reason = learner.select_with_reason(options, 0, None)
                        modes[reason][action] += 1
                    row = {**source, "policy": "learned", "selection_modes": modes,
                           "reused_validation_trajectory": True}
                    break
            else:
                trace = []

                def observe(options, action):
                    probe(options, action)
                    trace.append((options, action))

                location = args.output / "candidate-plans" / path.parent.name / path.stem / day_path.name
                if day_path not in loaded_days:
                    loaded_days[day_path] = Day.load(day_path, cities=cities)
                row = run_day(loaded_days[day_path], "learned", REWARDS, OPTIONAL_WORK, learner=learner,
                              output=location, trace=observe)
                catalog.append((trace, row))
                cache_path = args.cache / f"candidate-{path.parent.name}-{path.stem}-{day_path.name}.json.gz"
                with gzip.open(cache_path, "wt", encoding="utf-8") as file:
                    json.dump({"hash": fingerprints[day_path], "settings": configuration,
                               "decisions": trace, "row": row}, file)
            rows.append({**row, "probe": probe.report()})
        score = totals(rows)
        studied.append({"fit": path.relative_to(args.output).as_posix(), "model": model,
                        "validation": rows, "totals": score, "eligible": score["critical_on_time"] >= floor})
        print(studied[-1]["fit"], score, "optional", sum(
            r["actions"].get("accept_one", 0) + r["actions"].get("accept", 0) for r in rows), flush=True)
    if not studied:
        raise ValueError("No completed fits")
    preserve = totals([row for _, row in references.values()])
    primary, best_trained, by_reward = select_checkpoints(studied, preserve)
    if best_trained is not None:
        write_json(args.output / "best_eligible_trained.json", best_trained["model"])
    write_json(args.output / "reward_best_trained.json", by_reward["model"])
    primary_model = ({**settings(), "weights": [0.0] * len(FEATURE_NAMES), "generator_seed": 137,
                      "best_round": 0, "initialization": "zero", "optional_initial_q": 0.0}
                     if primary is None else primary["model"])
    write_json(args.output / "primary_model.json", primary_model)
    comparison = {"critical_floor": floor, "preserve": preserve,
                  "primary": primary["fit"] if primary else "preserve",
                  "best_eligible_trained": best_trained["fit"] if best_trained else None,
                  "best_trained_by_reward": by_reward["fit"], "fitted": studied}
    write_json(args.output / "comparison.json", comparison)
    completed = max(row["model"]["best_round"] for row in studied)
    write_json(args.output / f"comparison-after-round-{completed}.json", comparison)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reference").add_argument("--day")
    fitting = commands.add_parser("fit")
    fitting.add_argument("--initial", choices=INITIAL_VALUES, required=True)
    fitting.add_argument("--seed", type=int, required=True)
    fitting.add_argument("--round", type=int, choices=(1, 2), required=True)
    commands.add_parser("validate")
    args = parser.parse_args(argv)
    {"reference": reference, "fit": fit, "validate": validate}[args.command](args)


if __name__ == "__main__":
    main()
