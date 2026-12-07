"""Collect interactive settings for the same parser used by explicit CLI runs."""

from math import isfinite
from pathlib import Path
import subprocess
import sys

from .project_paths import PART1_SCENARIOS, PART2_GENERATED, PART2_GENERATOR


class MenuCancelled(Exception):
    """The user chose to leave the menu."""


def _choose(title, options, *, default=None):
    print(title)
    for key, label in options.items():
        print(f"  {key.upper()}. {label}")
    print("  0. Exit")
    prompt = f"Choose [{default.upper()}]: " if default else "Choose: "
    while True:
        answer = input(prompt).strip().lower() or default
        if answer == "0":
            raise MenuCancelled
        if answer in options:
            return answer
        print("Please enter one of the listed choices.")


def _number(label, default, parse=float, *, minimum=0, maximum=None):
    while True:
        answer = input(f"{label} [{default}]: ").strip()
        try:
            value = parse(answer) if answer else default
        except ValueError:
            value = None
        if (value is not None and (parse is int or isfinite(value))
                and (minimum is None or value >= minimum)
                and (maximum is None or value <= maximum)):
            return value
        print("Enter a number in the allowed range.")


def _generate_scenario():
    seed = _number("Generator seed", 42, int, minimum=None)
    day = _number("Training day index", 0, int)
    destination = PART2_GENERATED / f"training-seed{seed}-day{day}"
    if (destination / "incidents.csv").is_file() and (destination / "shifts.csv").is_file():
        print(f"Using existing day at {destination}")
        return destination, None
    result = subprocess.run(
        [sys.executable, "-B", str(PART2_GENERATOR), "--seed", str(seed),
         "--split", "training", "--day", str(day), "--output", str(destination)],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise ValueError(f"Scenario generation failed: {result.stderr.strip() or result.stdout.strip()}")
    print(result.stdout.strip())
    return destination, {"seed": seed, "split": "training", "day": day, "demand_scale": 1.0}


def _choose_part2_scenario():
    scenarios = sorted(path.parent.relative_to(PART2_GENERATED)
                       for path in PART2_GENERATED.rglob("incidents.csv")
                       if (path.parent / "shifts.csv").is_file())
    options = {str(i): path.as_posix() for i, path in enumerate(scenarios, 1)}
    options.update(g="Generate a training day", p="Enter a scenario directory")
    selected = _choose("Choose a Part 2 scenario", options, default="1" if scenarios else "g")
    if selected == "g":
        return _generate_scenario()
    if selected == "p":
        path = input("Scenario directory: ").strip().strip('"')
        if not path:
            raise MenuCancelled
        return Path(path), None
    return PART2_GENERATED / scenarios[int(selected) - 1], None


def _ai_options(part2, defaults):
    if defaults:
        return ["--routing-policy", "bayesian", "--block-threshold", ".2",
                "--traffic-policy", "hmm-bounded", "--max-extra-fraction", ".05",
                "--min-exposure-reduction", ".10"]
    roads = _choose("Road estimates", {"1": "Bayesian", "2": "All-open baseline"}, default="1")
    args = ["--routing-policy", "bayesian" if roads == "1" else "baseline"]
    if roads == "1":
        threshold = _number("Blockage cutoff (fraction 0–1)", .2, maximum=1)
        args += ["--block-threshold", str(threshold)]
        traffic = _choose("Traffic preference", {"1": "HMM with bounded detours",
                          "2": "HMM for equal-time routes", "3": "Shortest estimated route"}, default="1")
        args += ["--traffic-policy", {"1": "hmm-bounded", "2": "hmm-tie", "3": "bayesian-only"}[traffic]]
        if traffic == "1":
            extra = _number("Maximum extra travel (fraction 0–1)", .05, maximum=1)
            reduction = _number("Minimum exposure reduction (fraction 0–1)", .10, maximum=1)
            args += ["--max-extra-fraction", str(extra), "--min-exposure-reduction", str(reduction)]
    if part2:
        work = _number("Team CP-SAT deterministic work allowance", 1.0)
        args += ["--deterministic-work-limit", str(work)]
    else:
        allocator = _choose("Allocator", {"1": "CP-SAT", "2": "Nearest responder"}, default="1")
        if allocator == "1":
            budget = _number("CP-SAT time limit in seconds", 2.0)
            args += ["--solver-time-limit", str(budget)]
        else:
            args += ["--allocator", "nearest"]
    return args


def choose_run():
    """Return CLI arguments and optional provenance for a newly generated day."""
    part = _choose("Choose assignment", {"1": "Part 1", "2": "Part 2"})
    part2 = part == "2"
    if part2:
        scenario, generation = _choose_part2_scenario()
    else:
        selected = _choose("Choose a Part 1 scenario", {n: f"Scenario {n}" for n in ("1", "2", "3")})
        scenario, generation = PART1_SCENARIOS / f"Scenario{selected}", None
    deadline = _choose("Deadline mode", {"1": "Strict", "2": "Allow late"}, default="1")
    settings = _choose("AI settings", {"1": "Recommended settings", "2": "Customize"}, default="1")
    args = [str(scenario), *_ai_options(part2, settings == "1")]
    if part2:
        args.append("--part2")
    if deadline == "2":
        args.append("--allow-late")
    return args, generation
