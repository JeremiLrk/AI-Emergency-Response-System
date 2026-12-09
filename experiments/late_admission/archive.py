"""Verify the checked-in evidence before reusing a historical report."""
from functools import cache
from pathlib import Path

from .catalog import OUTPUT, ROOT, experiment_name
from .common import digest, read_json, signature


@cache
def inventory():
    return read_json(OUTPUT / "details/historical-reports.json")


def text_sha(path):
    return digest(path.read_bytes().replace(b"\r\n", b"\n"))


def matches(root, expected):
    return all((root / path).is_file() and text_sha(root / path) == checksum
               for path, checksum in expected.items())


@cache
def compatible_sources():
    original = inventory()["source"]
    if matches(ROOT, original):
        return True
    # The opt-in relocation revision was regression-tested with relocation disabled.
    replacement = Path(__file__).with_name("relocation_compatibility.json")
    if not replacement.is_file():
        return False
    relocated = {**original, **read_json(replacement)}
    if matches(ROOT, relocated):
        return True
    path = Path(__file__).with_name("submission_compatibility.json")
    if not path.is_file():
        return False
    transition = read_json(path)
    before, after = transition["before"], transition["after"]
    # Anchor the workflow-only change to the already-audited source, then check every file.
    return (before.keys() == after.keys()
            and all(relocated.get(path) == checksum for path, checksum in before.items())
            and matches(ROOT, {**relocated, **after}))


def recorded_fit(path):
    if path.parent != OUTPUT / "models":
        return False
    expected = inventory()["models"].get(path.name)
    return bool(expected and matches(path, expected["files"]))


def historical_report(number):
    name = experiment_name(number)
    report = inventory()["reports"].get(name)
    if report is None or not compatible_sources() or not matches(OUTPUT, report["files"]):
        return None
    return OUTPUT / "summaries" / f"{name}.csv"


def checkpoint_fingerprint(model):
    keys = ("feature_version", "features", "feature_scales", "weights", "last_weights",
            "best_round", "solver", "routing", "rewards", "optional_work_limit")
    return signature({key: model[key] for key in keys})


def verify_frozen_model(path, model, best):
    expected = inventory()["models"][path.name]["checkpoints"]
    if [checkpoint_fingerprint(model), checkpoint_fingerprint(best)] != expected:
        raise ValueError(f"Checkpoints at {path} differ from the historical report. Use --reproduce for a new comparison.")
