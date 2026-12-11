"""Interactive Assignment 2 access to one simulation or the saved evidence."""

import re
import subprocess
import sys
from itertools import groupby
from pathlib import Path
from tempfile import mkdtemp

from emergency_response import cli_menu
from emergency_response.project_paths import PROJECT_ROOT
from .saved_results import POLICIES, allocation_summary, print_comparison, read_rows


DATASETS = {
    "Interactive": "Days generated in this menu",
    "AllocationGeneralization": "Frozen model evaluation by demand",
    "AllocationRobustness": "Allocation training and robustness confirmation",
    "Relocation": "Relocation studies and allocation fitting days",
    "RL-Lab-137": "Late-admission training and validation",
    "RL-Workflow-Generalization": "Late-admission evaluation",
}
MENU_POLICIES = ("strict", "scarce", "spatial", "learned-shared-common-12")


class Back(cli_menu.MenuCancelled):
    """Return to the previous menu."""


def select(title, options, *, default=None, back="Back"):
    print(f"\n{title}")
    for key, label in options.items():
        print(f"  {key}. {label}")
    print(f"  0. {back}")
    while True:
        answer = input(f"Choose [{default}]: " if default else "Choose: ").strip() or default
        if answer == "0":
            raise Back
        if answer in options:
            return answer
        print("Please enter one of the listed choices.")


def scenario_path(path):
    return (path / "incidents.csv").is_file() and (path / "shifts.csv").is_file()


def type_path():
    value = input("Scenario directory (blank to go back): ").strip().strip('"')
    if not value:
        raise Back
    path = Path(value).expanduser().resolve()
    if not scenario_path(path):
        raise ValueError(f"{path} must contain incidents.csv and shifts.csv")
    return path


SPLITS = ("training", "validation", "evaluation")


def named_split(path):
    """Infer the split from the path when no manifest entry is available."""
    return next((name for name in SPLITS if re.search(rf"\b{name}\b", path.as_posix())), None)


def describe(path, split=None):
    """Label an existing day or batch with its available generator information."""
    demand = re.search(r"load-([\d.]+)", path.as_posix())
    seed = re.search(r"seed-?(-?\d+)", path.as_posix())
    labels = [path.as_posix()]
    if seed:
        labels.append(f"seed {seed[1]}")
    if split:
        labels.append(split)
    if demand:
        labels.append(f"demand {demand[1]}")
    return " · ".join(labels)


def split_entries(directory):
    """Read each scenario's split and zero-based index within that split."""
    manifest = directory / "splits.csv"
    entries = {}
    counts = dict.fromkeys(SPLITS, 0)
    if manifest.is_file():
        for row in read_rows(manifest):
            split = row.get("split", "").strip().lower()
            name = row.get("scenario", "").strip()
            if name and split in counts:
                entries[name] = (split, counts[split])
                counts[split] += 1
    return entries


def existing_day():
    root = cli_menu.PART2_GENERATED
    groups = {}
    loose = []
    for path in sorted(p.parent.relative_to(root) for p in root.rglob("incidents.csv")
                       if scenario_path(p.parent)):
        if len(path.parts) == 1:
            loose.append(path)
        else:
            groups.setdefault(path.parts[0], []).append(path)
    if len(loose) == 1 and not groups:
        return root / loose[0]
    options = dict(groups)
    if loose:
        options["Single generated days"] = loose
    if not options:
        print("No generated days found. Generate a day or enter an existing scenario directory.")
        return type_path()
    paths = list(options)
    choice = select("Load from an existing dataset",
                    {**{str(i): f"{DATASETS.get(name, name)} ({len(options[name])} days)" for i, name in enumerate(paths, 1)},
                     "p": "Enter a scenario directory"})
    if choice == "p":
        return type_path()
    candidates = options[paths[int(choice) - 1]]
    manifests = {parent: split_entries(root / parent) for parent in {path.parent for path in candidates}}
    recorded = {path: manifests[path.parent].get(path.name) for path in candidates}
    splits = {path: recorded[path][0] if recorded[path] else named_split(path) for path in candidates}
    while True:
        term = input("Filter by seed, split, or demand (blank for all): ").strip().lower()
        if term in SPLITS:
            matches = [path for path in candidates if splits[path] == term]
        else:
            matches = [path for path in candidates if term in describe(path, splits[path]).lower()]
        batches = {}
        standalone = []
        for path in matches:
            if path.parent != Path(".") and re.fullmatch(r"Scenario[1-9]\d*", path.name):
                batches.setdefault(path.parent, set()).add(path)
            else:
                standalone.append(path)
        if matches:
            path = choose_day_or_batch(batches, standalone, splits)
            if path is None:
                continue
            if path in batches:
                index = cli_menu._number("Scenario number in this batch (Scenario1 = 1)", 1, int, minimum=1)
                day = path / f"Scenario{index}"
                if day not in batches[path]:
                    print(f"{day.name} is absent or does not match the filter.")
                    continue
                path = day
            print(f"Loading {describe(path, splits[path])}")
            if recorded[path]:
                print(f"Generator split {recorded[path][0]}, day index {recorded[path][1]} (zero-based)")
            return root / path
        print(f"{len(matches)} days match. Enter a more specific filter or enter a path directly.")
        if select("Find a day", {"1": "Change filter", "2": "Enter a scenario directory"}, default="1") == "2":
            return type_path()


def choose_day_or_batch(batches, standalone, splits):
    """Offer matching batches and pages of standalone days."""
    page_size = 15
    start = 0
    while True:
        entries = [*sorted(batches), *standalone[start:start + page_size]]
        labels = {}
        for i, path in enumerate(entries, 1):
            label = (f"{describe(path)} ({len(batches[path])} matching days)" if path in batches
                     else describe(path, splits[path]))
            labels[str(i)] = label
        if start:
            labels["b"] = "Previous standalone days"
        if start + page_size < len(standalone):
            labels["n"] = "More standalone days"
        labels["f"] = "Change filter"
        choice = select("Choose a generated day or batch", labels)
        if choice == "n":
            start += page_size
        elif choice == "b":
            start -= page_size
        elif choice == "f":
            return None
        else:
            return entries[int(choice) - 1]


def generate_day():
    split = select("Generator split", {"1": "Training", "2": "Validation", "3": "Evaluation"}, default="1")
    split = ("training", "validation", "evaluation")[int(split) - 1]
    seed = cli_menu._number("Generator seed", 42, int, minimum=None)
    day = cli_menu._number("Day index (zero-based)", 0, int)
    scale = cli_menu._number("Demand multiplier (0.25–2.0, 1.0 is normal)", 1.0, minimum=.25, maximum=2)
    root = cli_menu.PART2_GENERATED / "Interactive"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=f"seed-{seed}-{split}-day{day}-load-{scale}-", dir=root))
    try:
        subprocess.run(
            [sys.executable, "-B", str(cli_menu.PART2_GENERATOR), "--seed", str(seed),
             "--split", split, "--day", str(day), "--demand-scale", str(scale),
             "--output", str(directory)], check=True)
    except subprocess.CalledProcessError as error:
        raise ValueError("The incident generator failed. See the message above.") from error
    return directory


def saved():
    study = select("View saved results", {"1": "64-day normal-demand comparison",
                   "2": "Generalization across workloads and seed-73 archive",
                   "3": "Additional robustness confirmation"}, default="1")
    path, rows = allocation_summary("robustness" if study == "3" else "generalization")
    if study == "1":
        rows = [row for row in rows if row["cohort"] == "generalization" and float(row["workload"]) == 1]
    print("\nAbsolute counts of on-time incidents. Overtime is in responder-hours.")
    def cohort(row):
        return row["cohort"], float(row["workload"])

    for (name, scale), group in groupby(sorted(rows, key=cohort), key=cohort):
        group = list(group)
        print(f"\n{name} · demand {scale:g} · {int(float(group[0]['days']))} days"
              f" · {int(float(group[0]['released'])):,} incidents")
        print_comparison(group)
    print(f"\nSource: {path}\nOffline overview: {PROJECT_ROOT / 'docs/experiments/index.html'}")


def run_policies(path, names):
    from emergency_response.learning.allocation.learner import AllocationQ
    from experiments.late_admission.common import DaySpec, save_json
    from .final_study import ROOT, read_config
    from .reference import NAME, SHA256, reference_inputs
    from .study import run_day

    root = cli_menu.PART2_GENERATED / "InteractiveRuns"
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="comparison-", dir=root))
    paths = ()
    if names != ["strict"]:
        _, _, days = reference_inputs(root / "fitting-logs")
        paths = tuple(d.path for d in days)
    spec = DaySpec(path.resolve(), None, None, None, None, None)
    results = []
    for name in names:
        print(f"Running {POLICIES[name]} on {path.name}…", flush=True)
        _, mode, weights, critical, cap = read_config(ROOT, name)
        learner = AllocationQ(weights, shared=True) if weights is not None else None
        row = run_day(spec, paths, mode, learner=learner, critical=critical, cap=cap,
                      plan_output=output / f"{name}-plan.json")
        if learner is not None and learner.weights != tuple(weights):
            raise ValueError("Frozen weights changed during evaluation")
        results.append({**row, "policy": name, "checkpoint_sha256": SHA256 if name == NAME else None})
    save_json(output / "metrics.json", results)
    print_comparison(results)
    print(f"Independently validated plans and metrics: {output}")


def baseline_args(path, generation, part2):
    deadline = cli_menu._choose("Deadline mode", {"1": "Strict", "2": "Allow late"}, default="1")
    settings = cli_menu._choose("AI settings", {"1": "Recommended settings", "2": "Customize"}, default="1")
    args = [str(path), *cli_menu._ai_options(part2, settings == "1")]
    if part2:
        args.append("--part2")
    if deadline == "2":
        args.append("--allow-late")
    return args, generation


def choose_run():
    """Return baseline CLI arguments, or handle one Part 2 action in the menu."""
    while True:
        part = cli_menu._choose("Choose assignment", {"1": "Part 1", "2": "Part 2"})
        if part == "1":
            scenario = cli_menu._choose("Choose a Part 1 scenario", {n: f"Scenario {n}" for n in ("1", "2", "3")})
            return baseline_args(cli_menu.PART1_SCENARIOS / f"Scenario{scenario}", None, False)
        while True:
            try:
                action = select("Assignment 2", {
                    "g": "Quick simulation (generate or reuse a normal-demand training day)",
                    "1": "Load a day and run the baseline",
                    "2": "Generate a new day (seed, split, day and demand)",
                    "3": "Run or compare allocation methods on one day",
                    "4": "View saved experiment results",
                    "p": "Load a scenario directory with baseline settings",
                }, default="g", back="Return to assignment menu")
            except Back:
                break
            try:
                if action == "g":
                    path, provenance = cli_menu._generate_scenario()
                    return baseline_args(path, provenance, True)
                if action in ("1", "p"):
                    path = existing_day() if action == "1" else type_path()
                    return baseline_args(path, None, True)
                if action == "2":
                    generate_day()
                elif action == "3":
                    source = select("Scenario source", {"1": "Browse generated days", "2": "Enter a directory",
                                    "3": "Generate a new day"}, default="1")
                    path = {"1": existing_day, "2": type_path, "3": generate_day}[source]()
                    choice = select("Allocation method",
                                    {**{str(i): POLICIES[name] for i, name in enumerate(MENU_POLICIES, 1)},
                                     "5": "Compare all four methods on this day"}, default="5")
                    run_policies(path, list(MENU_POLICIES) if choice == "5" else [MENU_POLICIES[int(choice) - 1]])
                else:
                    saved()
            except Back:
                continue
            except (OSError, ValueError, RuntimeError) as error:
                print(f"Could not complete the request. {error}")
