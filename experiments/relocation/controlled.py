"""Controlled relocation comparisons using archived, matched reference policies."""
from dataclasses import asdict, replace

from emergency_response.learning.relocation.learner import LinearQ, Rewards
from emergency_response.learning.relocation.policy import ACTION_FEATURE_VERSION, FEATURE_VERSION, encode_features
from emergency_response.learning.relocation.training import Pilot, fit, load_checkpoint
from emergency_response.project_paths import portable_path
from experiments.late_admission.common import digest, matches_text_receipt, read_json, save_csv, save_json, signature
from .balanced import comparison_row, verify_order
from .workflow import COHORTS, NAMES, OUTPUT, cached, code_fingerprints, datasets, run_key

LOWER_GAMMAS = (.95, .90, .50)
BALANCED = Pilot(exploration="balanced")


def cohort_inputs(cohorts):
    return {group: [{"path": portable_path(day.path), "seed": day.seed, "day": day.index,
                     "split": day.split, "fingerprint": day.input_signature} for day in days]
            for group, days in cohorts.items()}


def archived_control(cohorts, settings, threshold, fingerprints):
    archive = OUTPUT / "details" / NAMES[4]
    prior_receipt = read_json(OUTPUT / "details" / NAMES[3] / "run.json")
    keys = [signature((run_key(4, cohorts, settings, threshold, code), prior_receipt))
            for code in fingerprints]
    if not any(cached(OUTPUT, 4, key) for key in keys):
        raise ValueError("Experiment 4 must be complete and match these settings, inputs and archived checksums")
    paths = [OUTPUT / "models" / f"experiment4-balanced-round-{n}.json" for n in (1, 2)]
    models = [read_json(path) for path in paths]
    loaded = [load_checkpoint(path) for path in paths]
    for number, (model, (demand, saved_settings, rewards, learner, saved_threshold)) in enumerate(
            zip(models, loaded, strict=True), 1):
        if (Pilot(**model["training"]) != BALANCED or learner.feature_version != FEATURE_VERSION
                or model["inputs"] != cohort_inputs(cohorts) or model["checkpoint"]["training_round"] != number
                or (saved_settings, rewards, saved_threshold) != (settings, Rewards(), threshold)
                or demand != loaded[0][0]):
            raise ValueError(f"Experiment 4 round {number} is incompatible")
    history = read_json(archive / "history.json")
    verify_order([day.path for day in cohorts["training"]], history, BALANCED)
    selected = read_json(archive / "selection.json")["selected"]["training_round"]
    models = [{**model, "selected_training_round": selected} for model in models]
    return loaded[0][0], history, models, paths, read_json(archive / "run.json")


def weight_diagnostics(model):
    """Illustrative comparisons on fixed vectors, with no simulator calls."""
    version = model["feature_version"]
    q = LinearQ(weights=model["weights"], feature_version=version)
    named = dict(zip(model["features"], q.weights, strict=True))
    groups = {"legacy": named}
    if version == ACTION_FEATURE_VERSION:
        groups = {
            "stay_state": {key: named[key] for key in q.feature_names[:5]},
            "move_state": {key: named[key] for key in q.feature_names[5:10]},
            "move_candidate": {key: named[key] for key in q.feature_names[10:]},
        }
    base = (1., .5, .4, .2, .6)
    typical = (.1, .05, .5)
    examples = [
        ("early", (1., .2, .4, .2, .6), typical), ("late", (1., .8, .4, .2, .6), typical),
        ("low_free", (1., .5, .2, .2, .6), typical), ("high_free", (1., .5, .8, .2, .6), typical),
        ("low_coverage", (1., .5, .4, .2, .3), typical), ("high_coverage", (1., .5, .4, .2, .8), typical),
        ("short", base, (.1, .05, .2)), ("long", base, (.1, .05, .9)),
        ("improves_coverage", base, typical), ("reduces_coverage", base, (-.1, -.05, .5)),
    ]
    ranks = []
    for label, state, changes in examples:
        stay = encode_features(state, False, (0., 0., 0.), version)
        move = encode_features(state, True, changes, version)
        ranks.append({"example": label, "stay_vector": stay, "move_vector": move,
                      "q_stay": q.value(stay), "q_move": q.value(move),
                      "move_minus_stay": q.value(move) - q.value(stay)})
    return {"feature_version": version, "gamma": model["training"].get("gamma", 1.0), "weights": groups,
            "illustrative_rankings": ranks}


def variant_tag(version, gamma):
    return f"v{version}-gamma-{gamma:.2f}"


def variant_paths(root, name, version, gamma):
    tag = variant_tag(version, gamma)
    details = root / "details" / name / tag
    models = [root / "models" / f"{name}-{tag}-round-{n}.json" for n in (1, 2)]
    return details, models


def checked_variant(root, name, config, keys):
    details, paths = variant_paths(root, name, config.feature_version, config.gamma)
    receipt = details / "run.json"
    if not receipt.is_file():
        return None
    data = read_json(receipt)
    required = {path.relative_to(root).as_posix() for path in
                (*paths, details / "history.json", details / "selection.json")}
    if data["key"] not in keys or not required <= data["files"].keys() or any(
        not matches_text_receipt(root / path, sha)
        for path, sha in data["files"].items()
    ):
        raise ValueError(f"Incompatible saved configuration at {details}. Use --reproduce for a fresh fit.")
    models = [read_json(path) for path in paths]
    for model, path in zip(models, paths, strict=True):
        load_checkpoint(path)
        if Pilot(**model["training"]) != config:
            raise ValueError(f"Wrong training settings at {path}")
    return read_json(details / "history.json"), models, paths


def fit_variant(root, name, config, key, cohorts, demand, settings, threshold, workers, reference):
    saved = checked_variant(root, name, config, (key,))
    if saved is not None:
        print(f"Reusing {variant_tag(config.feature_version, config.gamma)}", flush=True)
        return saved
    details, paths = variant_paths(root, name, config.feature_version, config.gamma)
    if details.exists() or any(path.exists() for path in paths):
        raise ValueError(f"Partial configuration at {details}. Keep it and use --reproduce.")
    print(f"Training {variant_tag(config.feature_version, config.gamma)}", flush=True)
    training = [item.path for item in cohorts["training"]]
    _, rounds, winner, metadata = fit(
        training, [d.path for d in cohorts["validation"]], demand, settings, Rewards(), config,
        threshold=threshold, workers=workers, output=details, audit_moves=True, reference=reference,
    )
    selected = winner["training_round"]
    metadata.update(inputs=cohort_inputs(cohorts), selected_training_round=selected, exploration_seed=config.seed + 1,
                    initial_weights=[0.] * metadata["feature_count"])
    models = []
    for path, (row, weights) in zip(paths, rounds, strict=True):
        model = {**metadata, "weights": weights, "checkpoint": row}
        save_json(path, model)
        models.append(model)
    selection = details / "selection.json"
    save_json(selection, {"selected": winner, "model": portable_path(paths[selected - 1]) if selected else None,
                          "critical_floor": metadata["critical_floor"]})
    history = details / "history.json"
    recorded = read_json(history)
    verify_order(training, recorded, config)
    files = [*paths, history, selection]
    save_json(details / "run.json", {"key": key, "files": {
        path.relative_to(root).as_posix(): digest(path.read_bytes()) for path in files}})
    return recorded, models, paths


def report_rows(label, result):
    history, models, paths = result
    for block, model, path in zip(history["rounds"], models, paths, strict=True):
        row = comparison_row("learned", block["training_round"], block["validation"],
                             training=block["training"], weights=model["weights"],
                             eligible=model["checkpoint"]["eligible"])
        yield {"configuration": label, **row, "feature_version": model["feature_version"],
               "feature_count": len(model["features"]), "gamma": model["training"].get("gamma", 1.0),
               "checkpoint": portable_path(path), "critical_floor": model["critical_floor"],
               "selected_training_round": model["selected_training_round"],
               "frozen_wall_seconds": sum(day["wall_seconds"] for day in block["validation"]),
               "training_wall_seconds": sum(day["wall_seconds"] for day in block["training"])}


def run_controlled(args, settings, root):
    number, threshold = args.number, args.threshold
    name = NAMES[number]
    details = root / "details" / name
    cohorts = datasets(tuple(COHORTS), details / "logs")
    fingerprints = code_fingerprints()
    demand, history, old_models, old_paths, receipt = archived_control(cohorts, settings, threshold, fingerprints)
    inputs = cohort_inputs(cohorts)
    base_keys = [signature((receipt, inputs, code)) for code in fingerprints]
    base_key = base_keys[0]
    reference = history["reference"]
    configurations = [("gamma_1" if number == 5 else "A", (history, old_models, old_paths))]
    requested = LOWER_GAMMAS if number == 5 else (1.0, args.gamma)
    version = FEATURE_VERSION if number == 5 else ACTION_FEATURE_VERSION
    key = signature((base_key, number, version, requested))
    if number == 6:
        source_keys = [signature((base, 5, FEATURE_VERSION, LOWER_GAMMAS)) for base in base_keys]
        if not any(cached(OUTPUT, 5, source_key) for source_key in source_keys):
            raise ValueError("Complete compatible Experiment 5 in the default results directory before Experiment 6")
        config = replace(BALANCED, gamma=args.gamma)
        lower = checked_variant(OUTPUT, NAMES[5], config,
                                [signature((base, asdict(config))) for base in base_keys])
        if lower is None:
            raise ValueError(f"Missing completed Experiment 5 checkpoint at gamma {args.gamma:g}")
        configurations.append(("C", lower))

    keys = [signature((base, number, version, requested)) for base in base_keys]
    if any(cached(root, number, candidate) for candidate in keys):
        print(f"Reused compatible result: {root / 'summaries' / (name + '.csv')}")
        return
    summary = root / "summaries" / f"{name}.csv"
    if summary.exists() or (details / "run.json").exists():
        raise ValueError(f"Existing incompatible summary at {summary}. Use --reproduce.")

    for gamma in requested:
        config = replace(BALANCED, gamma=gamma, feature_version=version)
        label = f"gamma_{gamma:.2f}" if number == 5 else ("B" if gamma == 1.0 else "D")
        result = fit_variant(root, name, config, signature((base_key, asdict(config))), cohorts,
                             demand, settings, threshold, args.workers, reference)
        configurations.append((label, result))
    if number == 6:
        configurations.sort(key=lambda pair: pair[0])

    rows = []
    for policy in ("strict", "heuristic"):
        baseline = [day for day in reference if day["policy"] == policy]
        rows.append({"configuration": policy, **comparison_row(policy, 0, baseline),
                     "frozen_wall_seconds": sum(day["wall_seconds"] for day in baseline)})
    diagnostics = {}
    files = [summary, details / "weights-and-rankings.json"]
    for label, result in configurations:
        rows.extend(report_rows(label, result))
        diagnostics[label] = {m["checkpoint"]["training_round"]: weight_diagnostics(m) for m in result[1]}
        if result[2][0].parent == root / "models" and result[2][0] not in old_paths and (
                result[2][0].name.startswith(name)):
            files.extend(result[2])
            directory, _ = variant_paths(root, name, result[1][0]["feature_version"],
                                         result[1][0]["training"]["gamma"])
            files.extend(directory / file for file in ("history.json", "selection.json", "run.json"))
    save_json(details / "weights-and-rankings.json", diagnostics)
    save_csv(summary, rows)
    save_json(details / "run.json", {"key": key, "files": {
        path.relative_to(root).as_posix(): digest(path.read_bytes()) for path in files}})
    print(f"Main CSV: {summary}")
