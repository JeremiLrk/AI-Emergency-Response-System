"""Summaries and paired diagnostics for the frozen robustness experiment."""
from collections import defaultdict
import gzip
import json
from statistics import mean, median
import subprocess

from emergency_response.learning.allocation.learner import AllocationQ
from emergency_response.project_paths import PROJECT_ROOT
from experiments.late_admission.common import DaySpec, digest, read_json, save_csv, save_json

from .generalization import Decisions, REFERENCES
from .study import aggregate, fit, run_day

PRIORITIES = ("critical", "high", "medium", "low")
METRICS = ("critical_on_time", "high_on_time", "on_time", "critical_rate", "high_rate", "total_rate",
           "reward", "overtime_seconds", "incident_seconds")
ACTIONS = ("strict", "scarce", "spatial")


def ratio(a, b):
    return 100*a/b if b else None


def rates(row):
    return {f"{p}_rate": ratio(row[f"{p}_on_time"], row[f"{p}_released"]) for p in PRIORITIES} | {
        "total_rate": ratio(row["on_time"], row["released"])}


def flatten(row):
    item = {key: value for key, value in row.items() if not isinstance(value, (dict, list))}
    trace = row.get("trace", ())
    item.update(rates(row), utilization_percent=ratio(row["utilized_seconds"], row["scheduled_seconds"]),
                **{f"chosen_{a}": row["decisions"].get(f"chosen_{a}", 0) for a in ACTIONS},
                **{f"genuine_{a}": sum(t["chosen"] == a for t in trace) for a in ACTIONS},
                genuine_decisions=len(trace), changed_batches=row["decisions"].get("changed", 0))
    return item


def summarize(rows, seed, cohort, workload):
    grouped = {r["policy"]: r for r in aggregate(rows)}
    for policy, item in grouped.items():
        subset = [r for r in rows if r["policy"] == policy]
        item.update({f"{p}_released": sum(r[f"{p}_released"] for r in subset) for p in PRIORITIES})
        traces = [t for r in subset for t in r.get("trace", ())]
        item.update(rates(item), seed=seed, cohort=cohort, workload=workload,
                    **{f"genuine_{a}": sum(t["chosen"] == a for t in traces) for a in ACTIONS},
                    **{f"chosen_{a}": sum(r["decisions"].get(f"chosen_{a}", 0) for r in subset) for a in ACTIONS})
        for p in PRIORITIES:
            field = f"{p}_mean_response_seconds"
            item[field] = (sum(r[field]*r[f"{p}_on_time"] for r in subset if r[f"{p}_on_time"])
                           / item[f"{p}_on_time"] if item[f"{p}_on_time"] else None)
    base = grouped["strict"]
    for row in grouped.values():
        row["eligible"] = (all(row[k] >= base[k] for k in ("critical_on_time", "high_on_time", "on_time"))
                           and row["overtime_seconds"] <= 1.05*base["overtime_seconds"])
        yield row


def paired(rows, model):
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ("cohort", "workload", "seed", "day", "fingerprint"))
        groups[key][row["policy"]] = flatten(row)
    for keys, group in groups.items():
        if set(group) != {model, *REFERENCES}:
            raise ValueError("Unpaired scenario")
        for reference in REFERENCES:
            learned, base = group[model], group[reference]
            yield {"cohort": keys[0], "workload": keys[1], "seed": keys[2], "day": keys[3],
                   "fingerprint": keys[4], "reference":reference,
                   **{f"{k}_delta": learned[k]-base[k] if None not in (learned[k], base[k]) else None
                      for k in METRICS},
                   **{f"{k}_base": base[k] for k in METRICS}}


def paired_aggregate(rows, seed, *, metrics=METRICS):
    for field in metrics:
        values = [r[f"{field}_delta"] for r in rows if r[f"{field}_delta"] is not None]
        if not values:
            continue
        sign = -1 if field in ("overtime_seconds", "incident_seconds") else 1
        up = sum(sign*v > 1e-8 for v in values)
        down = sum(sign*v < -1e-8 for v in values)
        base = sum(r[f"{field}_base"] for r in rows if r[f"{field}_delta"] is not None)
        yield {"cohort": rows[0]["cohort"], "workload": rows[0]["workload"], "seed": seed,
               "reference": rows[0]["reference"], "metric": field, "absolute_difference": sum(values),
               "relative_difference_percent": ratio(sum(values), base),
               "mean_daily_difference": mean(values), "median_daily_difference": median(values),
               "wins": up, "ties": len(values)-up-down, "losses": down,
               "rate_aggregation": "unweighted mean daily percentage-point change" if field.endswith("_rate") else None}


def contexts(rows):
    for field, cut in (("busy_fraction", .60), ("last_provider_skills", 3),
                       ("critical_demand_max_share", .40), ("substitutions", 3)):
        for high in (False, True):
            group = [t for r in rows for t in r["trace"] if (t[field] >= cut) == high]
            if group:
                yield {"feature": field, "threshold": cut, "stratum": "at_or_above" if high else "below",
                       "decisions": len(group), **{a:sum(t["chosen"] == a for t in group) for a in ACTIONS},
                       **{f"matches_{a}":sum(t["options"][t["chosen"]] == t["options"][a] for t in group)
                          for a in ACTIONS}}


def context_outcomes(rows, deltas):
    by_input = {r["fingerprint"]:r for r in deltas if r["reference"] == "strict"}
    for field in ("busy_fraction", "last_provider_skills", "critical_demand_max_share", "substitutions"):
        available = [(mean(t[field] for t in r["trace"]), by_input[r["fingerprint"]])
                     for r in rows if r.get("trace")]
        if not available:
            continue
        midpoint = median(v for v, _ in available)
        for label, group in (("lower half", [r for v,r in available if v < midpoint]),
                             ("upper half including ties", [r for v,r in available if v >= midpoint])):
            if not group:
                continue
            yield {"state_field":field, "day_mean_cutoff":midpoint, "stratum":label, "days":len(group),
                   **{f"mean_daily_{key}_delta": mean(r[f"{key}_delta"] for r in group)
                      for key in ("critical_on_time","high_on_time","on_time","reward")}}


def examples(root, rows, model):
    manifest = read_json(root/"frozen.json")
    weights = tuple(manifest["model"]["weights"])
    if digest((PROJECT_ROOT/manifest["checkpoint"]).read_bytes()) != manifest["sha256"]:
        raise ValueError("Frozen checkpoint changed")
    fit_paths = tuple(PROJECT_ROOT/r["path"] for r in manifest["fitting"])
    normal = [r for r in rows if r["cohort"] == "generalization" and r["policy"] == model]
    refs = {r["fingerprint"]:r for r in rows if r["policy"] == "strict"}
    comparison = lambda row: row["critical_on_time"] - refs[row["fingerprint"]]["critical_on_time"]
    samples = [("favorable day", max(normal, key=comparison)), ("unfavorable day", min(normal, key=comparison))]
    for label, row in samples:
        choices = [t for t in row["trace"] if t["chosen"] != "strict"]
        if not choices:
            continue
        spec = DaySpec(PROJECT_ROOT/row["scenario"], row["seed"], row["split"], row["day"], row["workload"], row["fingerprint"])
        actual = {r["id"]:r for r in row["trajectory_outcomes"]}
        strict_outcomes = {r["id"]:r for r in refs[row["fingerprint"]]["trajectory_outcomes"]}
        def followups(point):
            return [r for key, r in actual.items()
                    if point["time"] < r["release"] <= point["time"]+1800
                    and r["priority"] in ("Critical", "High") and r["timely"] != strict_outcomes[key]["timely"]]
        ordered = sorted(choices, key=lambda point: (-len(followups(point)), point["time"]))
        shortlist = []
        for point in (*ordered[:5], choices[0], choices[len(choices)//2], choices[-1]):
            if point not in shortlist:
                shortlist.append(point)
        for point in shortlist:
            observer = Decisions(fit(fit_paths)[1])
            hit = []
            def switch(snapshot, chosen, options, scores, substitutions):
                observer(snapshot, chosen, options, scores, substitutions)
                if snapshot.time == point["time"] and observer.rows[-1] == point and not hit:
                    hit.append(snapshot.time)
                    return "strict"
                return None
            learner = AllocationQ(weights, shared=True)
            branch = run_day(spec, fit_paths, "learned", learner=learner, observe=switch)
            if len(hit) != 1 or learner.weights != weights:
                raise ValueError("Diagnostic branch did not reproduce its frozen intervention")
            strict = point["options"]["strict"]
            chosen = point["options"][point["chosen"]]
            ids = [i for i in strict if strict[i] != chosen[i]]
            freed = {r for i in ids for r in strict[i]["responders"]} - {
                r for i in ids for r in chosen[i]["responders"]}
            branch_outcomes = {r["id"]:r for r in branch["trajectory_outcomes"]}
            changes = [{"frozen": r, "strict_team_intervention": branch_outcomes[k]}
                       for k, r in actual.items() if r["timely"] != branch_outcomes[k]["timely"]]
            yield {"day_label": label, "scenario":row["scenario"], "whole_day_critical_delta":comparison(row),
                   "decision_time":point["time"], "action":point["chosen"],
                   "strict_same_state": {i:strict[i] for i in ids}, "rl_same_state": {i:chosen[i] for i in ids},
                   "released_responders": {r:point["capabilities"][r] for r in sorted(freed)},
                   "strict_trajectory_team": {i: next(r["team"] for r in refs[row["fingerprint"]]["trajectory_outcomes"]
                                                     if r["id"] == i) for i in ids},
                   "observed_whole_policy_followups": [{"sequence_rl":r, "sequence_strict":strict_outcomes[r["id"]]}
                                                       for r in followups(point)],
                   "changed_timeliness_under_intervention":changes, "validated":branch["validated"]}


def figures(root, summary, deltas, model):
    destination = root/"figures"
    destination.mkdir(exist_ok=True)
    by_load = {r["workload"]:r for r in summary if r["seed"] == "all" and r["cohort"] != "held-out" and r["policy"] == model}
    def chart(name, title, xlabel, ylabel, series, *, discrete=False):
        definitions, plots = [], []
        for i, (label, points) in enumerate(series):
            definitions += [f"$s{i} << EOD", *(f"{x} {y}" for x,y in points), "EOD"]
            style = "points pointtype 7" if discrete else "linespoints pointtype 7 linewidth 2"
            plots.append(f'$s{i} using 1:2 with {style} title "{label}"')
        config = ['set terminal svg size 850,470 dynamic font "sans,11"', f'set output "{destination/name}"',
                  f'set title "{title}"', f'set xlabel "{xlabel}"', f'set ylabel "{ylabel}"', "set grid ytics",
                  "set key outside bottom horizontal", *definitions, "plot " + ", ".join(plots)]
        subprocess.run(["gnuplot"], input="\n".join(config)+"\n", text=True, check=True)
    labels = {"strict":"Strict CSP","scarce":"Fixed scarcity","spatial":"Fixed spatial scarcity"}
    for metric, file, title, ylabel in (
        ("critical_rate", "critical-by-workload.svg", "Critical timeliness by workload", "RL minus reference (percentage points)"),
        ("total_rate","total-by-workload.svg","Total timeliness by workload","RL minus reference (percentage points)"),
        ("reward","reward-by-workload.svg","Common reward by workload","Mean daily RL minus reference (points)")):
        values = []
        for ref in REFERENCES:
            subset = [r for r in deltas if r["cohort"] != "held-out" and r["reference"] == ref]
            points = []
            for scale, row in sorted(by_load.items()):
                if metric.endswith("_rate"):
                    base = next(r for r in summary if r["policy"] == ref and r["seed"] == "all"
                                and r["workload"] == scale and r["cohort"] != "held-out")
                    result = row[metric]-base[metric]
                else:
                    result = mean(r[f"{metric}_delta"] for r in subset if r["workload"] == scale)
                points.append((scale, result))
            values.append((labels[ref], points))
        chart(file, title,"Demand multiplier", ylabel, values)
    ordinary = [d for d in deltas if d["cohort"] == "generalization"]
    chart("paired-critical-days.svg", "Paired daily Critical outcomes at workload 1.00", "Scenario index",
          "RL minus reference (timely calls)", [(labels[ref], list(enumerate(
              [d["critical_on_time_delta"] for d in ordinary if d["reference"] == ref], 1))) for ref in REFERENCES],
          discrete=True)
    chart("actions-by-workload.svg","Frozen RL choices at genuine decisions","Demand multiplier","Selected action (%)",
          [(labels[a], [(k, 100*r[f"genuine_{a}"]/max(1,r["genuine_decisions"])) for k,r in sorted(by_load.items())])
           for a in ACTIONS])


def reports(root):
    with gzip.open(root/"trajectories.json.gz","rt", encoding="utf-8") as file:
        rows = json.load(file)
    model = read_json(root/"frozen.json")["policy"]
    groups = defaultdict(list)
    for row in rows:
        for seed in ("all", row["seed"]):
            groups[row["cohort"], row["workload"], seed].append(row)
    summary = [r for (cohort, scale, seed), selected in groups.items() for r in summarize(selected, seed, cohort, scale)]
    deltas = list(paired(rows, model))
    paired_sets = defaultdict(list)
    for row in deltas:
        for seed in ("all", row["seed"]):
            paired_sets[row["cohort"], row["workload"], seed, row["reference"]].append(row)
    save_csv(root/"summary.csv", summary)
    details = root/"details"
    save_csv(details/"per-day.csv", [flatten(r) for r in rows])
    save_csv(details/"paired-per-day.csv", deltas)
    paired_summary = [r for (_, _, seed, _), group in paired_sets.items() for r in paired_aggregate(group, seed)]
    # For rate rows, the aggregate difference uses pooled denominators and daily means remain explicit.
    by_key = {(r["cohort"], r["workload"], r["seed"], r["policy"]):r for r in summary}
    for r in paired_summary:
        if r["metric"].endswith("_rate"):
            key = tuple(r[k] for k in ("cohort", "workload", "seed"))
            base = by_key[*key, r["reference"]][r["metric"]]
            delta = by_key[*key, model][r["metric"]]-base
            r.update(absolute_difference=delta, relative_difference_percent=ratio(delta,base),
                     rate_aggregation="pooled percentage-point change; daily difference unweighted")
    save_csv(details/"paired-summary.csv", paired_summary)
    save_csv(details/"decision-context.csv", [
        {"cohort": c, "workload": w, **r} for (c,w,seed), selected in groups.items() if seed == "all"
        for r in contexts([x for x in selected if x["policy"] == model])])
    save_csv(details/"context-outcomes.csv", [
        {"cohort": c, "workload": w, **r} for (c,w,seed), selected in groups.items() if seed == "all"
        for r in context_outcomes(selected, [d for d in deltas if d["cohort"] == c and d["workload"] == w])])
    figures(root, summary, deltas, model)
    save_json(details/"paired-interventions.json", list(examples(root, rows, model)))
    print(f"Main CSV: {root/'summary.csv'}", flush=True)
