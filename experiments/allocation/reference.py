"""Run or exactly reproduce the retained Assignment 2 allocation checkpoint."""
import argparse
from pathlib import Path

from emergency_response.learning.allocation.learner import AllocationQ
from emergency_response.project_paths import PART2_GENERATED
from experiments.late_admission.common import (
    DaySpec, digest, ensure_recorded_datasets, read_json, save_json,
)
from .final_study import ROOT, read_config, training
from .study import run_day

NAME = "learned-shared-common-12"
SHA256 = "862fc72ede09b75bbc6c84c6aafa601c40b87ff9a2de4597d1396aabc9f796df"


def reference_inputs(logs):
    checkpoint = ROOT / "models" / f"{NAME}.json"
    if digest(checkpoint.read_bytes()) != SHA256:
        raise ValueError("The retained checkpoint does not match the published SHA-256")
    model = read_json(checkpoint)
    fitting = read_json(ROOT / "details" / "inputs.json")["fitting"]
    if (model["trained_days"] != fitting or model["fitting_paths"] != [row["path"] for row in fitting]
            or len(fitting) != 12):
        raise ValueError("The tracked fitting and checkpoint manifests disagree")
    return checkpoint, model, ensure_recorded_datasets(fitting, logs)


def reproduce(output, model, days):
    paths = tuple(d.path for d in days)
    training(output, days, paths, "common", (12,), model["planned_days"], seed=model["learner_seed"])
    path = output / "models" / f"{NAME}.json"
    trained = read_json(path)
    # The archived version predates extra mode and diagnostic fields.
    archive_schema = {key: value for key, value in trained.items() if key in model}
    rebuilt = output / f"{NAME}.json"
    save_json(rebuilt, archive_schema)
    if digest(rebuilt.read_bytes()) != SHA256:
        raise ValueError("Training completed but the rebuilt checkpoint differs from the retained archive")
    rows = read_json(output / "details" / "common-training.json")
    updates = sum(row["learning"]["updates"] for row in rows)
    if updates != 248:
        raise ValueError(f"Expected 248 TD updates, got {updates}")
    print(f"Exact checkpoint reproduced: {rebuilt}\nSHA-256 {SHA256} | {updates} TD updates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("evaluate", "reproduce"))
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.command == "evaluate") != (args.scenario is not None):
        parser.error("Provide --scenario only for evaluate.")
    try:
        # A separate output directory protects all archived evidence.
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        _, archived, days = reference_inputs(PART2_GENERATED / "AllocationReferenceLogs")
        if args.command == "reproduce":
            reproduce(output, archived, days)
            return
        _, mode, weights, critical, cap = read_config(ROOT, NAME)
        learner = AllocationQ(weights, shared=True)
        scenario = DaySpec(args.scenario.resolve(), None, None, None, None, None)
        row = run_day(scenario, tuple(d.path for d in days), mode, learner=learner,
                      critical=critical, cap=cap, plan_output=output / "plan.json")
        if not row["validated"] or learner.weights != tuple(weights):
            raise ValueError("Frozen plan validation or weight check failed")
        save_json(output / "metrics.json", {**row, "policy": NAME, "checkpoint_sha256": SHA256})
        print(f"Independently validated frozen plan: {output / 'plan.json'}")
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
