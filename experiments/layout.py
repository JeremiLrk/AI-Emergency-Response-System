"""Organize reports without executing or changing any policy decisions."""
import os
from pathlib import Path
import re

from catalog import experiment_name
from common import digest, read_json, save_json, signature


def move_new(source, destination):
    if destination.exists():
        raise ValueError(f"Cannot move {source}: {destination} already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.rename(destination)


def organize_results(root):
    """Move legacy detail files and keep exported plans independently replayable."""
    for number in range(1, 9):
        name = experiment_name(number)
        output = root / name
        if not output.is_dir():
            continue
        details = output / "details"
        files = [path for path in output.glob(f"experiment{number}_*.csv") if path.name != f"{name}.csv"]
        files.extend(output / item for item in ("evaluation.json", "stream-audit.json", "model-selection.json", "logs")
                     if (output / item).exists())
        raw = output / "raw"
        if raw.exists():
            files.append(raw)
        for path in files:
            if (details / path.name).exists():
                raise ValueError(f"Both legacy and detail copies exist for {path}")
        for path in files:
            move_new(path, details / path.name)
        if raw in files:
            relocate_plan_configs(raw, details / "raw", details / "evaluation.json")

    legacy_logs = root / "logs"
    if legacy_logs.is_dir():
        for path in sorted(legacy_logs.iterdir()):
            match = re.match(r"(?:entry-)?([1-8])[-.]", path.name)
            parent = root / experiment_name(int(match[1])) if match else root
            move_new(path, parent / "details" / "logs" / path.name)
        legacy_logs.rmdir()
    summary = root / "training_summary.csv"
    if summary.exists():
        move_new(summary, root / "details" / summary.name)


def relocate_plan_configs(old_raw, raw, aggregate):
    """Rebase relative scenario paths and their recorded checksums after a move."""
    updated = {}
    for config in raw.rglob("config.json"):
        document = read_json(config)
        scenario = Path(document["scenario_directory"])
        if scenario.is_absolute():
            continue
        before = old_raw / config.relative_to(raw)
        document["scenario_directory"] = os.path.relpath((before.parent / scenario).resolve(), config.parent)
        result = config.with_name("result.json")
        record = read_json(result) if result.is_file() else None
        save_json(config, document)
        if record is not None:
            record.pop("result_digest")
            record["export_hashes"]["config.json"] = digest(config.read_bytes())
            save_json(result, {**record, "result_digest": signature(record)})
            updated[record["signature"]] = record["export_hashes"]
    if aggregate.is_file() and updated:
        rows = read_json(aggregate)
        for row in rows:
            if row["signature"] in updated:
                row["export_hashes"] = updated[row["signature"]]
        save_json(aggregate, rows)
