"""Portable cache for independently validated fixed-policy trajectories."""

from dataclasses import asdict, replace
from functools import cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform

from emergency_response.project_paths import PROJECT_ROOT
from tempfile import NamedTemporaryFile


def _json(value):
    def convert(item):
        if isinstance(item, frozenset):
            return sorted(item)
        raise TypeError(f"Unsupported cache value: {type(item).__name__}")

    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"), default=convert).encode()


@cache
def _implementation_digest():
    package = Path(__file__).resolve().parent
    files = sorted((PROJECT_ROOT / "emergency_response").glob("*.py")) + sorted(package.glob("*.py"))
    return [(path.relative_to(PROJECT_ROOT).as_posix(), sha256(path.read_bytes()).hexdigest()) for path in files]


def preserve_cache_file(directory, scenario, graph, traffic, routing, solver, rewards, optional_work):
    """Fingerprint the actual loaded inputs and execution configuration."""
    inputs = asdict(replace(scenario, traffic_history={}))
    inputs["directory"] = scenario.directory.name
    inputs["traffic_history"] = [
        (road, [asdict(observation) for observation in history])
        for road, history in scenario.traffic_history.items()
    ]
    inputs["graph"] = [(node.id, [asdict(edge) for edge in graph.neighbors(node.id)])
                       for node in scenario.nodes]
    inputs["traffic"] = [(road, asdict(belief)) for road, belief in traffic.items()]
    signature = ["preserve", inputs, routing, solver, asdict(rewards), optional_work,
                 platform.python_version(), platform.machine(), _implementation_digest()]
    return directory / (sha256(_json(signature)).hexdigest() + ".json.gz")


def read_preserve(path, replay_plan):
    try:
        envelope = json.loads(gzip.decompress(path.read_bytes()))
        data = envelope["data"]
        if envelope["key"] != path.name or envelope["digest"] != sha256(_json(data)).hexdigest():
            return None
        plan = data["plan"]
        replay = replay_plan(plan)
        if replay.valid and _json(asdict(replay.statistics)) == _json(data["statistics"]):
            row = data["row"]
            row["availability"] = {int(count): value for count, value in row["availability"].items()}
            return row, data["choices"], (plan, replay.statistics)
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        return None
    return None


def write_preserve(path, row, choices, plan, statistics):
    # The cache contains no measured timings. Store the plan for fresh replay.
    row = {**row, "runtime": {key: 0.0 if key.endswith("_seconds") else value
                              for key, value in row["runtime"].items()}}
    data = {"row": row, "choices": choices, "plan": plan, "statistics": asdict(statistics)}
    envelope = {"key": path.name, "digest": sha256(_json(data)).hexdigest(), "data": data}
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(gzip.compress(_json(envelope)))
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
