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
from uuid import uuid4

from .catalog import MAIN, OUTPUT, PART, ROOT

GENERATOR_DIR = PART / "Generator"
sys.path.insert(0, str(GENERATOR_DIR))
import incident_generator as generator

INPUT_FILES = (*generator.FIXED_FILES, "incidents.csv")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return sha256(data).hexdigest()


def matches_text_receipt(path, checksum):
    """Match original bytes or the same text with LF/CRLF checkout conversion."""
    if not path.is_file():
        return False
    data = path.read_bytes()
    if digest(data) == checksum:
        return True
    if path.suffix not in (".csv", ".json"):
        return False
    lf = data.replace(b"\r\n", b"\n")
    return checksum in (digest(lf), digest(lf.replace(b"\n", b"\r\n")))


def signature(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            write(stream)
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
        log = logs / f"generate-{path.name}.log"
        if log.exists():
            log = log.with_name(f"{log.stem}-{uuid4().hex}.log")
        log_command(command, log)
    return inspect_dataset(path, seed, counts, scale)


def ensure_recorded_datasets(rows, logs, *, scale_key="workload"):
    """Restore complete generated datasets and check every tracked path and fingerprint."""
    groups = {}
    for row in rows:
        path = ROOT / row["path"]
        if not path.resolve().is_relative_to((PART / "Generated").resolve()):
            raise ValueError(f"Recorded dataset is outside the generated directory: {path}")
        groups.setdefault(path.parent, []).append(row)
    restored = {}
    for folder, records in groups.items():
        specs = {(r["seed"], r.get(scale_key, 1.0)) for r in records}
        if len(specs) != 1:
            raise ValueError(f"Conflicting generator arguments for {folder}")
        (seed, scale), = specs
        counts = {split: sum(r["split"] == split for r in records) for split in {r["split"] for r in records}}
        days = ensure_dataset(folder, seed, counts, scale, logs / folder.parent.name)
        actual = {(d.path.relative_to(ROOT).as_posix(), d.split, d.index, d.input_signature) for d in days}
        expected = {(r["path"], r["split"], r["day"], r["fingerprint"]) for r in records}
        if actual != expected or len(expected) != len(records):
            raise ValueError(f"Generated data differs from the tracked manifest: {folder}")
        restored.update((d.path.relative_to(ROOT).as_posix(), d) for d in days)
    return [restored[r["path"]] for r in rows]


def main_days(logs):
    return ensure_dataset(MAIN, 137, {"training": 96, "validation": 4}, 1.0, logs)


def recorded_streams(value, scale=1.0):
    """Extract completed scenario identities from nested evaluation/input manifests."""
    if isinstance(value, dict):
        scale = value.get("workload", value.get("demand_scale", value.get("scale", scale)))
        seed = value.get("generator_seed", value.get("seed"))
        day = value.get("day", value.get("day_index"))
        split = value.get("split", value.get("evaluation_split"))
        if (type(seed) is int and type(day) is int and split in generator.SPLITS
                and type(scale) in (float, int)):
            yield seed, split, day, scale
        for child in value.values():
            if isinstance(child, (dict, list)):
                yield from recorded_streams(child, scale)
    elif isinstance(value, list):
        for item in value:
            yield from recorded_streams(item, scale)


def known_streams(exclude):
    """Check extant inputs, documented early trials and legacy evaluator output."""
    hashes = {}
    for file in ROOT.rglob("incidents.csv"):
        if not any(file.resolve().is_relative_to(root.resolve()) for root in exclude):
            hashes[incident_hash(file)] = str(file.relative_to(ROOT))
    streams = {(101, "training", i, 1.0) for i in (0, 1, 2)}
    streams.add((42, "training", 0, 1.0))
    for pattern in ("*inputs.json", "analysis-manifest.json", "frozen.json"):
        for manifest in (PART / "results").rglob(pattern):
            streams.update(recorded_streams(read_json(manifest)))
    for seed in (42, 101):
        for result in (OUTPUT / "models").glob(f"*/generalization-{seed}-*/evaluation.json"):
            streams.update((seed, "validation", i, 1.0) for i in range(8))
            print(f"Found legacy use  {result.relative_to(ROOT)}", flush=True)
    for result in (PART / "results").rglob("evaluation.json"):
        if any(result.resolve().is_relative_to(root.resolve()) for root in exclude):
            continue
        data = read_json(result)
        streams.update(recorded_streams(data))
        if isinstance(data, dict) and data.get("generator_seed") == 73 and data.get("split") == "evaluation":
            streams.update((73, "evaluation", i, 1.0) for i in range(8))
    for config in (PART / "results").rglob("config.json"):
        if config.is_relative_to(OUTPUT):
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
