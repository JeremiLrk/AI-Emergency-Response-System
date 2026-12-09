"""Experiment 7, an offline spatial forecast with two small frozen training-day audits."""
import argparse
import csv
import gzip
from pathlib import Path
from tempfile import mkdtemp

from emergency_response.learning.late_admission.training import Day
from emergency_response.project_paths import PART2_GENERATED, PART2_RESULTS, portable_path
from emergency_response.relocation import RelocationSettings, TravelTimes
from experiments.late_admission.common import digest, ensure_dataset, save_csv, save_json
from .audit import assess_day, checkpoint_audit
from .figures import figures
from .geometry import accessibility, representations
from .prediction import TICKS, categories, history_model, score_day, summarize

NAME = "experiment7_spatial_demand_analysis"
OUTPUT = PART2_RESULTS / "relocation"
POOLS = {
    "history": ((311, "training", 4), (521, "training", 4), (1301, "training", 4), (1423, "training", 4)),
    "selection": ((1511, "validation", 6), (1619, "validation", 6)),
    "confirmation": ((1741, "validation", 6), (1861, "validation", 6)),
}
AUDIT_MODEL = OUTPUT / "models/experiment6_feature_representation-v2-gamma-0.50-round-2.json"


def dataset_specs(logs):
    generated = PART2_GENERATED / "Relocation"
    result = {}
    seen = set()
    for cohort, pools in POOLS.items():
        result[cohort] = []
        for seed, split, count in pools:
            days = ensure_dataset(generated / f"seed-{seed}-{split}", seed, {split: count}, 1.0, logs)
            for day in days:
                if day.input_signature in seen:
                    raise ValueError(f"Duplicated spatial study day {day.path}")
                seen.add(day.input_signature)
                result[cohort].append(day)
    return result


def compare_confirmed(rows):
    # Predeclare the operational horizon and primary categories. Select a configuration
    # per representation on selection days, then report it unchanged on confirmation.
    selected = []
    for representation in sorted({r["representation"] for r in rows}):
        for category in ("all", "critical", "high_or_critical"):
            group = [r for r in rows if r["representation"] == representation
                     and r["category"] == category and r["future_minutes"] == 20]
            selection = [r for r in group if r["cohort"] == "selection"]
            dynamic = [r for r in selection if r["method"] in ("recent", "half_history_half_recent")]
            choice = max(dynamic, key=lambda row: row["capture_percent"])
            for cohort in ("selection", "confirmation"):
                match = next(r for r in group if r["cohort"] == cohort and r["method"] == choice["method"]
                             and r["observation_minutes"] == choice["observation_minutes"])
                baselines = {r["method"]: r["capture_percent"] for r in group if r["cohort"] == cohort
                             and r["method"] not in ("recent", "half_history_half_recent")}
                selected.append({**match, "best_static_capture_percent": max(baselines.values()),
                                 "uniform_road_node_capture_percent": 20.0,
                                 "gain_over_best_static_pp":
                                     match["capture_percent"] - max(20.0, *baselines.values())})
    return selected


def write_daily(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, *, skip_audit=False):
    details = root / "details" / NAME
    summary = root / "summaries" / f"{NAME}.csv"
    manifest = details / "analysis-manifest.json"
    if summary.exists() and manifest.exists():
        print(f"Using completed Experiment 7 results. Main CSV: {summary}")
        return
    if summary.exists() or manifest.exists() or details.exists():
        raise ValueError(f"Incomplete Experiment 7 outputs at {details}. Use --reproduce for a separate run.")
    specs = dataset_specs(details / "logs")
    cities = {}
    loaded = {cohort: [Day.load(spec.path, cities=cities) for spec in days] for cohort, days in specs.items()}
    first = loaded["confirmation"][0]
    times = TravelTimes(first.graph)
    regions = representations(first.scenario.nodes, times, RelocationSettings().staging)
    history = [day.scenario.incidents for day in loaded["history"]]
    labels = categories(history)
    geography, inventory, daily = [], [], []
    for region in regions:
        area_rows, geometry = accessibility(region, first.graph, times)
        geography.extend(area_rows)
        inventory.append(geometry)
        fitted = history_model(history, region, labels)
        for cohort in ("selection", "confirmation"):
            for day, spec in zip(loaded[cohort], specs[cohort], strict=True):
                daily.extend({"cohort": cohort, "seed": spec.seed, "day_index": spec.index, **row}
                             for row in score_day(day.scenario.incidents, region, labels, fitted))
        print(f"Scored {region.name} on 24 development days", flush=True)
    rows = list(summarize(daily))
    selected = compare_confirmed(rows)
    save_csv(details / "regions.csv", geography)
    save_csv(details / "accessibility.csv", inventory)
    save_csv(details / "matched-comparison.csv", selected)
    write_lead_check(details, regions[0], loaded, specs)
    write_daily(details / "per-day.csv.gz", daily)
    figures(details / "figures", first.scenario, regions, times)
    saved_audit = checkpoint_audit(OUTPUT)
    save_json(details / "checkpoints.json", saved_audit)
    if not skip_audit:
        if not AUDIT_MODEL.exists():
            raise ValueError("The archived Experiment 6 audit model is missing. Use --skip-audit for forecasts only.")
        for spec in (specs["history"][0], specs["history"][4]):
            ticks, supply = assess_day(spec, AUDIT_MODEL, regions)
            save_csv(details / f"audit-seed-{spec.seed}-ticks.csv", ticks)
            save_csv(details / f"audit-seed-{spec.seed}-supply.csv", supply)
            moves = [r for r in ticks if r["moved"]]
            print(f"Frozen audit seed {spec.seed}: {len(moves)} moves; "
                  f"{sum(r['reassigned_before_next_relocation'] for r in moves)} followed by assignment")
        audit_heuristic(specs["history"][0], regions, details)
    save_json(details / "analysis-manifest.json", {
        "cohorts": {name: [{"path": portable_path(spec.path), "fingerprint": spec.input_signature,
                           "seed": spec.seed, "day": spec.index, "split": spec.split} for spec in days]
                    for name, days in specs.items()},
        "category_labels": labels, "audit_model": portable_path(AUDIT_MODEL) if not skip_audit else None,
        "lead_seconds": 300, "audit_heuristic_seed": specs["history"][0].seed if not skip_audit else None,
        "audit_model_sha256": digest(AUDIT_MODEL.read_bytes()) if not skip_audit else None,
        "city": {"nodes": len(first.scenario.nodes), "roads": len(first.scenario.roads),
                 "usable_directed_arcs": sum(len(first.graph.neighbors(n.id)) for n in first.scenario.nodes),
                 "responders": len(first.scenario.responders)},
    })
    save_csv(summary, rows)
    print(f"Main CSV: {summary}", flush=True)
    for row in selected:
        if row["cohort"] == "confirmation" and row["category"] in ("all", "critical"):
            print(f"{row['representation']:10} {row['category']:8} {row['capture_percent']:.1f}% capture"
                  f"  ({row['gain_over_best_static_pp']:+.1f} pp vs strongest static)", flush=True)


def audit_heuristic(spec, regions, details):
    ticks, _ = assess_day(spec, AUDIT_MODEL, regions, use_heuristic=True)
    save_csv(details / f"audit-seed-{spec.seed}-heuristic-ticks.csv", ticks)


def write_lead_check(details, district, loaded, specs):
    """Recheck the preselected district settings after a five-minute travel delay."""
    labels = ("all", "critical", "high_or_critical")
    history = [day.scenario.incidents for day in loaded["history"]]
    fitted = history_model(history, district, labels)
    rows = []
    for day, spec in zip(loaded["confirmation"], specs["confirmation"], strict=True):
        rows.extend({"cohort": "confirmation", "seed": spec.seed, "day_index": spec.index, **row}
                    for row in score_day(day.scenario.incidents, district, labels, fitted, ticks=TICKS[:-1], lead=300)
                    if row["future_minutes"] == 20
                    and row["observation_minutes"] == (60 if row["category"] == "critical" else 30))
    save_csv(details / "district-five-minute-lead.csv", list(summarize(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", choices=["7"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--skip-audit", action="store_true", help="Run forecasts and archived checks, without frozen sims")
    args = parser.parse_args()
    if args.dry_run:
        print("16 historical training, 12 selection and 12 confirmation development days. No writes or simulations.")
        print(f"Main CSV: {OUTPUT / 'summaries' / (NAME + '.csv')}")
        return
    root = OUTPUT
    if args.reproduce:
        parent = OUTPUT / "reproductions"
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="experiment7-", dir=parent))
    try:
        run(root, skip_audit=args.skip_audit)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
