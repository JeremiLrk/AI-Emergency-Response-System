"""Filesystem, provenance and dataset helpers for the experiment entry points."""
import csv
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from catalog import GENERATED, MAIN, PART, ROOT

GENERATOR_DIR = PART / "Generator"
sys.path.insert(0, str(GENERATOR_DIR))
import incident_generator as generator

INPUT_FILES = (*generator.FIXED_FILES, "incidents.csv")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return sha256(data).hexdigest()


def signature(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def save_json(path, value):
    atomic_write(path, lambda stream: json.dump(value, stream, indent=2, allow_nan=False))


def save_csv(path, rows, empty_columns=()):
    columns = list(dict.fromkeys(key for row in rows for key in row)) or list(empty_columns)

    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write)
    print(f"CSV  {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}", flush=True)


def log_command(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", encoding="utf-8") as stream:
        with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError(f"Command failed ({process.returncode}). See {log}")


@dataclass(frozen=True)
class DaySpec:
    path: Path
    seed: int
    split: str
    index: int
    scale: float
    input_signature: str


@cache
def expected_incidents(seed, split, index, scale):
    return digest(generator.incidents_csv(generator.generate_incidents(seed, index, split, scale)).encode())


@cache
def city_hashes():
    return {name: digest((generator.CITY / name).read_bytes()) for name in generator.FIXED_FILES}


def incident_hash(path):
    # Normalize line endings for checkouts that use CRLF.
    return digest(path.read_text(encoding="utf-8-sig").encode())


def inspect_dataset(path, seed, counts, scale):
    expected = [(split, index) for split in generator.SPLITS for index in range(counts.get(split, 0))]
    with (path / "splits.csv").open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        if reader.fieldnames != ["scenario", "split"]:
            raise ValueError(f"Invalid manifest at {path}")
    if len(rows) != len(expected):
        raise ValueError(f"Wrong split size at {path}")
    days = []
    for number, (row, (split, index)) in enumerate(zip(rows, expected), 1):
        name = f"Scenario{number}"
        if row != {"scenario": name, "split": split}:
            raise ValueError(f"Unexpected manifest entry at {path}, row {number}")
        folder = path / name
        hashes = {file: digest((folder / file).read_bytes()) for file in generator.FIXED_FILES}
        hashes["incidents.csv"] = incident_hash(folder / "incidents.csv")
        if (any(hashes[file] != value for file, value in city_hashes().items()) or
                hashes["incidents.csv"] != expected_incidents(seed, split, index, scale)):
            raise ValueError(f"Scenario inputs differ from the expected stream at {folder}")
        days.append(DaySpec(folder, seed, split, index, scale, signature(hashes)))
    return days


def ensure_dataset(path, seed, counts, scale, logs):
    if not path.exists():
        command = [sys.executable, "-B", str(GENERATOR_DIR / "incident_generator.py"),
                   "--seed", str(seed), "--demand-scale", str(scale), "--output", str(path)]
        for split, count in counts.items():
            command += [f"--{split}", str(count)]
        log_command(command, logs / f"generate-{path.name}.log")
    return inspect_dataset(path, seed, counts, scale)


def main_days(logs):
    return ensure_dataset(MAIN, 137, {"training": 96, "validation": 4}, 1.0, logs)


def known_streams(exclude):
    """Check extant inputs, documented early trials and legacy evaluator output."""
    hashes = {}
    for file in ROOT.rglob("incidents.csv"):
        if not any(file.resolve().is_relative_to(root.resolve()) for root in exclude):
            hashes[incident_hash(file)] = str(file.relative_to(ROOT))
    streams = {(101, "training", i, 1.0) for i in (0, 1, 2)}
    streams.add((42, "training", 0, 1.0))
    for seed in (42, 101):
        for result in (PART / "results/rl-lab").glob(f"*/generalization-{seed}-*/evaluation.json"):
            streams.update((seed, "validation", i, 1.0) for i in range(8))
            print(f"Found legacy use  {result.relative_to(ROOT)}", flush=True)
    for result in (PART / "results").rglob("evaluation.json"):
        if any(result.resolve().is_relative_to(root.resolve()) for root in exclude):
            continue
        data = read_json(result)
        if isinstance(data, dict) and data.get("generator_seed") == 73 and data.get("split") == "evaluation":
            streams.update((73, "evaluation", i, 1.0) for i in range(8))
    for config in (PART / "results").rglob("config.json"):
        if "experiments" in config.relative_to(PART / "results").parts:
            continue
        generation = read_json(config).get("generation")
        if isinstance(generation, dict):
            seed, split, day = (generation.get(key) for key in ("seed", "split", "day"))
            if isinstance(seed, int) and split in generator.SPLITS and isinstance(day, int):
                streams.add((seed, split, day, generation.get("demand_scale", 1.0)))
    return hashes, streams


def overlap(seed, split, count, scale, known):
    hashes, streams = known
    for index in range(count):
        key = seed, split, index, scale
        if key in streams:
            return f"recorded stream {key}"
        found = hashes.get(expected_incidents(*key))
        if found:
            return found
    return None
