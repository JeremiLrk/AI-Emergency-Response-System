"""Reproducible, independently validated capability-allocation experiments."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from math import fsum, isclose
from multiprocessing import get_context
from pathlib import Path
from random import Random
from tempfile import mkdtemp
from time import perf_counter

from emergency_response.learning.allocation.deferral import DeferralAllocator, DeferralQ, simulate_deferrals
from emergency_response.learning.allocation.learner import AllocationQ, Episode
from emergency_response.learning.allocation.policy import (
    ACTIONS, PortfolioAllocator, scan_substitutions,
)
from emergency_response.learning.relocation.coverage import fit_demand, PRIORITIES
from emergency_response.learning.relocation.learner import Rewards
from emergency_response.learning.relocation.training import Day, ROAD_CONFIG, SOLVER
from emergency_response.outputs import make_plan
from emergency_response.plan_validation import validate_plan
from emergency_response.project_paths import PART2_GENERATED, PART2_RESULTS, PROJECT_ROOT, portable_path
from emergency_response.relocation import RelocationSettings, TravelTimes
from emergency_response.simulation import simulate_teams
from emergency_response.statistics import summarize
from experiments.late_admission.common import digest, ensure_dataset, read_json, save_csv, save_json
from experiments.relocation.spatial.bottlenecks import Trace
from experiments.relocation.spatial.geometry import representations
from experiments.relocation.spatial.heuristic_workflow import demand_weights
from experiments.relocation.spatial.prediction import history_model

OUTPUT = PART2_RESULTS / "allocation"
TRAIN = (311, 521, 1301)
ADDITIONAL = (1423, 2243, 2273, 2281, 2297)
SELECTION = (2333, 2357)
CONFIRMATION = (2381, 2411)
GUARD_CONFIRMATION = (2437, 2441)
LEARNER_SEED = 31
REPORT = "capability_allocation.csv"
CITIES = {}
CONTEXT = {}


def dataset(seed, split, count, root):
    return ensure_dataset(PART2_GENERATED / "Relocation" / f"seed-{seed}-{split}", seed,
                          {split: count}, 1.0, root / "details" / "logs")


def forecast_model(day, history):
    region = representations(day.scenario.nodes, TravelTimes(day.graph), RelocationSettings().staging)[0]
    labels = ("critical", "all")
    pooled, _, _ = history_model(history, region, labels)
    prior = dict(zip(labels, pooled, strict=True))
    return region, prior


def forecast(region, prior, snapshot):
    return demand_weights((view.incident for view in snapshot.incidents), snapshot.time, region, prior)[0]


def fit(paths):
    if paths not in CONTEXT:
        history = [Day.load(path, cities=CITIES).scenario.incidents for path in paths]
        first = Day.load(paths[0], cities=CITIES)
        CONTEXT[paths] = (fit_demand(("training", incidents) for incidents in history),
                          partial(forecast, *forecast_model(first, history)))
    return CONTEXT[paths]


def audit(trace):
    counts = Counter()
    by_id = {v.incident.id: v for v in trace.result.incidents}
    sites = RelocationSettings().staging
    for snapshot, solved, _ in trace.decisions:
        if not solved:
            continue
        candidates, allocation = solved
        counts["batches"] += 1
        counts["assigned_incidents"] += len(allocation.selected)
        team_counts = Counter(t.incident_id for t in candidates)
        free = {r.id: r for r in snapshot.responders if r.can_dispatch}
        providers = Counter(s for r in free.values() for s in r.capabilities)
        swaps = defaultdict(list)
        for alternate in scan_substitutions(allocation.selected, candidates):
            for old, new in zip(allocation.selected, alternate, strict=True):
                if old != new:
                    swaps[old.incident_id].append(new)
        for team in allocation.selected:
            counts["multiple_team_incidents"] += team_counts[team.incident_id] > 1
            counts["multi_responder_incidents"] += len(team.members) > 1
            incident = by_id[team.incident_id].incident
            required = incident.required_capabilities
            counts["redundant_responder_incidents"] += any(
                required <= set().union(*(m.skills for m in team.members if m != member))
                for member in team.members)
            if team.incident_id not in swaps:
                continue
            counts["swappable_incidents"] += 1
            selected = {m.responder_id for m in team.members}
            freed = []
            smaller = geography = False
            for other in swaps[team.incident_id]:
                used = {m.responder_id for m in other.members}
                spare = selected - used
                smaller |= len(other.members) < len(team.members)
                # Compare equal-capability responders on which staging sites they can reach.
                geography |= any(free[a].capabilities == free[b].capabilities and
                                 any((trace.times.seconds(free[a].location, site) <= 300)
                                     != (trace.times.seconds(free[b].location, site) <= 300)
                                     for site in sites)
                                 for a in spare for b in used - selected)
                rare = {s for rid in spare for s in free[rid].capabilities if providers[s] <= 2}
                if rare:
                    freed.append((other.response_time-team.response_time, rare))
            counts["smaller_team_alternative_incidents"] += smaller
            counts["identical_skills_different_access_incidents"] += geography
            if not freed:
                continue
            counts["scarce_swappable_incidents"] += 1
            counts["extra_response_seconds"] += min(t for t, _ in freed)
            counts["scarce_occupation_seconds"] += team.occupation_time
            rare = set().union(*(s for _, s in freed))
            later = [v for v in by_id.values() if snapshot.time < v.incident.timestamp < team.completion_time
                     and v.incident.priority in ("High", "Critical") and v.incident.required_capabilities & rare]
            counts["urgent_followups"] += bool(later)
            counts["missed_urgent_followups"] += any(v.deadline_result != "met" for v in later)
            recoverable_skill = any(
                v.deadline_result != "met" and any(
                    r.capabilities & rare & v.incident.required_capabilities and
                    trace.times.seconds(r.location, v.incident.location) <= v.incident.deadline-v.incident.timestamp
                    for r in (free[rid] for rid in selected))
                for v in later)
            counts["missed_followup_with_reachable_scarce_skill"] += recoverable_skill
    return dict(counts)


def run_day(spec, paths, policy, *, learner=None, epsilon=0., rng=None, critical=False, cap=60, probe=False, guard=False, training_variant="common", force=None, observe=None, plan_output=None):
    started = perf_counter()
    day = Day.load(spec.path, cities=CITIES)
    trace = Trace() if probe else None
    episode = None
    if policy == "strict":
        from emergency_response.allocation import CspTeamAllocator
        allocator = CspTeamAllocator(deterministic_work_limit=SOLVER["deterministic_work_limit"],
                                     memo=day._allocation_memo)
    else:
        if learner is not None:
            episode = Episode(learner, day.scenario.shifts, training=rng is not None,
                              epsilon=epsilon, rng=rng, critical=critical, variant=training_variant)
        demand, predictor = fit(paths)
        base = dict(demand=demand, forecast=predictor if policy != "scarce" else None,
                    graph=day.graph, episode=episode, shifts=day.scenario.shifts,
                    deterministic_work_limit=SOLVER["deterministic_work_limit"], memo=day._allocation_memo)
        if policy in ("deferral", "fixed-deferral", "deferral-probe"):
            allocator = DeferralAllocator(**base, nodes=day.scenario.nodes, fixed=policy == "fixed-deferral", force=force)
        else:
            allocator = PortfolioAllocator(**base, policy=policy, max_extra=cap, overtime_guard=guard, observe=observe)
    simulate = trace.simulate if trace else (simulate_deferrals if isinstance(allocator, DeferralAllocator) else simulate_teams)
    result = simulate(day.scenario, day.graph, allocator, strict_deadlines=True, route_planner=day._router(),
                      reporting="summary", relocation=None)
    if episode:
        episode.finish()
    stats = summarize(result)
    plan = make_plan(result)
    replay = validate_plan(day.scenario, plan, team_plan=True, **ROAD_CONFIG)
    if not replay.valid or replay.statistics != stats:
        raise ValueError(f"Independent replay differs for {policy} on {spec.path}")
    if episode and not isclose(episode.total - episode.bonus, episode.rewards.total(stats, 0), abs_tol=1e-8):
        raise ValueError("Training reward differed from independent replay")
    if plan_output is not None:
        save_json(plan_output, plan)
    outcomes = stats.priority_outcomes
    extra = {}
    if observe is not None:
        extra = {"trajectory_outcomes": [{
            "id": view.incident.id, "release": view.incident.timestamp, "priority": view.incident.priority,
            "skills": sorted(view.incident.required_capabilities), "timely": view.deadline_result == "met",
            "team": list(view.responder_ids),
        } for view in result.incidents]}
        if getattr(observe, "record_assignments", False):
            extra["trajectory_assignments"] = [
                {"id": a.incident_id, "responder": a.responder_id, "departure": a.departure_time,
                 "arrival": a.arrival_time, "completion": a.completion_time,
                 "origin": a.route.nodes[0], "destination": a.route.nodes[-1]} for a in result.assignments]
    if isinstance(allocator, DeferralAllocator):
        departures = {a.incident_id: a.departure_time for a in result.assignments}
        handled = {i.incident.id for i in result.incidents if i.deadline_result == "met"}
        deferred = allocator.deferrals
        extra = {"deferred": len(deferred), "deferred_on_time": len(handled & deferred.keys()),
                 "deferred_unhandled": len(deferred.keys() - handled),
                 "intentional_wait_seconds": fsum(min(120, departures.get(i, start+120)-start)
                                                  for i, start in deferred.items()),
                 "deferral_offers": allocator.offers,
                 **({"commitments": [{"incident": a.incident_id, "responder": a.responder_id,
                                      "departure": a.departure_time, "arrival": a.arrival_time,
                                      "completion": a.completion_time} for a in result.assignments],
                     "outcomes": [{"incident": i.incident.id, "priority": i.incident.priority,
                                   "release": i.incident.timestamp, "deadline": i.incident.deadline,
                                   "skills": sorted(i.incident.required_capabilities),
                                   "status": i.deadline_result} for i in result.incidents]}
                    if policy == "deferral-probe" else {})}

    return {**extra, "scenario": portable_path(spec.path), "fingerprint": spec.input_signature, "seed": spec.seed,
            "day": spec.index, "split": spec.split, "policy": policy, "released": stats.total_incidents,
            **{p.lower()+"_on_time": outcomes[p].on_time for p in PRIORITIES},
            **{p.lower()+"_released": outcomes[p].released for p in PRIORITIES},
            "on_time": stats.completed_on_time, "unhandled": stats.unhandled,
            "mean_response_seconds": stats.average_response_seconds,
            "mean_critical_seconds": outcomes["Critical"].mean_response_seconds,
            **{p.lower()+"_mean_response_seconds": outcomes[p].mean_response_seconds for p in PRIORITIES},
            "incident_seconds": stats.workload.occupied_seconds, "overtime_seconds": stats.workload.overtime_seconds,
            "scheduled_seconds": stats.workload.scheduled_seconds, "utilized_seconds": stats.workload.occupied_on_duty_seconds,
            "moves": 0, "relocation_seconds": 0, "reward": Rewards().total(stats, 0), "validated": True,
            "seconds": perf_counter()-started, "runtime": asdict(result.team_report.runtime),
            "decisions": dict(getattr(allocator, "counts", {})), "learning": episode.diagnostics() if episode else {},
            **({"audit": audit(trace)} if trace else {})}


def evaluate_task(task):
    day, paths, configurations = task
    out = []
    for name, mode, weights, critical, cap in configurations:
        learner = (DeferralQ(weights) if mode == "deferral" else
                   AllocationQ(weights, shared=name.startswith("learned-shared") or mode == "workload-learned",
                               workload_aware=mode == "workload-learned")) if weights is not None else None
        row = run_day(day, paths, mode, learner=learner, critical=critical, cap=cap, guard=name.endswith("-guarded"))
        if learner and learner.weights != tuple(weights):
            raise ValueError("Frozen weights changed")
        out.append({**row, "policy": name})
    return out


def evaluate(pool, days, paths, configurations):
    return [r for group in pool.map(evaluate_task, [(d, paths, configurations) for d in days]) for r in group]


FIELDS = ("released", "critical_on_time", "high_on_time", "medium_on_time", "low_on_time", "on_time",
          "unhandled", "incident_seconds", "overtime_seconds", "scheduled_seconds", "utilized_seconds",
          "moves", "relocation_seconds", "reward", "seconds")


def aggregate(rows):
    by_policy = defaultdict(list)
    for row in rows:
        by_policy[row["policy"]].append(row)
    for policy, group in by_policy.items():
        total = {field: fsum(r[field] for r in group) for field in FIELDS}
        def pooled(key, count):
            n = sum(r[count] for r in group)
            return fsum(r[key] * r[count] for r in group if r[count]) / n if n else None
        yield {"policy": policy, "days": len(group), **total,
               "mean_response_seconds": pooled("mean_response_seconds", "on_time"),
               "mean_critical_seconds": pooled("mean_critical_seconds", "critical_on_time"),
               "utilization_percent": 100 * total["utilized_seconds"] / total["scheduled_seconds"],
               "validated": all(r["validated"] for r in group),
               "solver_seconds": fsum(r["runtime"]["solver_seconds"] for r in group),
               "simulation_seconds": fsum(r["runtime"]["simulation_seconds"] for r in group),
               "genuine_decisions": sum(r["decisions"].get("genuine", 0) for r in group),
               "changed_batches": sum(r["decisions"].get("changed", 0) for r in group)}


def checkpoint(root, name, model, spec, paths, critical, cap, round_):
    target = root / "models" / f"{name}.json"
    save_json(target, {"feature_version": model.feature_version, "feature_names": model.feature_names, "weights": model.weights,
                       "alpha": model.alpha, "gamma": model.gamma, "learner_seed": LEARNER_SEED,
                       "epsilon": [.30, .10], "training_round": round_, "training_days": describe(spec),
                       "fitting_paths": [portable_path(p) for p in paths], "critical_training_reward": critical,
                       "training_reward": asdict(Rewards(on_time=(24, 4, 2, 1)) if critical else Rewards()),
                       "evaluation_reward": asdict(Rewards()), "response_cap_seconds": cap,
                       "routing": ROAD_CONFIG, "solver": SOLVER, "overtime_guard": name.endswith("-guarded")})
    return target


def train(root, name, days, paths, *, critical=False, cap=60, round_=1, shared=False):
    model, rng = AllocationQ(shared=shared), Random(LEARNER_SEED)
    diagnostics = []
    for i, spec in enumerate(days):
        epsilon = .30 - .20 * i / max(1, len(days)-1)
        diagnostics.append(run_day(spec, paths, "learned", learner=model, epsilon=epsilon,
                                   rng=rng, critical=critical, cap=cap, guard=name.endswith("-guarded")))
        if (i+1) % 4 == 0:
            print(f"{name}: {i+1}/{len(days)} training days", flush=True)
    save_json(root/"details"/f"{name}-training.json", diagnostics)
    target = checkpoint(root, name, model, days, paths, critical, cap, round_)
    return (name, "learned", model.weights, critical, cap), target


def describe(days):
    return [{"path": portable_path(d.path), "seed": d.seed, "day": d.index, "split": d.split,
             "fingerprint": d.input_signature} for d in days]


def inputs(root, seeds, split):
    return [day for seed in seeds for day in dataset(seed, split, 4, root)]


def print_rows(stage, rows):
    for row in aggregate(rows):
        print(stage, row["policy"], int(row["critical_on_time"]), int(row["on_time"]),
              round(row["reward"], 2), round(row["overtime_seconds"]/3600, 2),
              row["changed_batches"], flush=True)


def select(rows):
    stats = {r["policy"]: r for r in aggregate(rows)}
    baseline = stats["strict"]
    eligible = [r for r in stats.values() if r["critical_on_time"] >= baseline["critical_on_time"]
                and r["on_time"] >= baseline["on_time"] and r["overtime_seconds"] <= 1.05*baseline["overtime_seconds"]]
    return max(eligible, key=lambda r: (r["critical_on_time"], r["on_time"], r["reward"],
                                       -r["overtime_seconds"], r["policy"] == "strict"))["policy"]


def reports(root, stages):
    flattened, paired, main = [], [], []
    for stage, rows in stages.items():
        main.extend({"stage": stage, **r} for r in aggregate(rows))
        baseline = {(r["fingerprint"], r["policy"]): r for r in rows if r["policy"] in (*ACTIONS, "scarce-guarded", "spatial-guarded")}
        for row in rows:
            flattened.append({"stage": stage, **{k: v for k, v in row.items() if not isinstance(v, dict)}})
            comparators = ACTIONS if row["policy"].startswith("learned") else ("strict",)
            if row["policy"] == "learned-shared-guarded":
                comparators += ("scarce-guarded", "spatial-guarded")
            for reference in comparators:
                key = (row["fingerprint"], reference)
                if reference != row["policy"] and key in baseline:
                    paired.append({"stage": stage, "policy": row["policy"], "baseline": reference,
                                   "scenario": row["scenario"],
                                   **{"delta_"+f: row[f]-baseline[key][f] for f in
                                      ("critical_on_time", "on_time", "overtime_seconds", "reward")}})
    save_csv(root/"summaries"/REPORT, main)
    save_csv(root/"details"/"per-day.csv", flattened)
    save_csv(root/"details"/"paired.csv", paired)
    save_json(root/"details"/"evaluations.json", stages)
    print(f"Main CSV: {root/'summaries'/REPORT}", flush=True)


def audit_task(args):
    spec, paths = args
    return run_day(spec, paths, "strict", probe=True)


def study(root, workers):
    training = inputs(root, TRAIN, "training")
    selection = inputs(root, SELECTION, "validation")
    confirmation = inputs(root, CONFIRMATION, "validation")
    audit_days = inputs(root, (1993, 2081), "validation")
    pools = [training, selection, confirmation, audit_days]
    if len({s.input_signature for days in pools for s in days}) != sum(map(len, pools)):
        raise ValueError("Scenario overlap")
    paths = tuple(d.path for d in training)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        audit_path = root/"details"/"allocation-audit.json"
        if audit_path.exists():
            archived = read_json(audit_path)
            if [r["fingerprint"] for r in archived["per_day"]] != [d.input_signature for d in audit_days]:
                raise ValueError("Existing audit uses different inputs")
            totals = archived["totals"]
        else:
            audited = list(pool.map(audit_task, [(d, paths) for d in audit_days]))
            totals = Counter()
            for row in audited:
                totals.update(row["audit"])
            save_json(audit_path, {"totals": totals, "per_day": audited})
        print("Allocation audit:", dict(totals), flush=True)
        fixed = [(p, p, None, False, 60) for p in ACTIONS]
        references = evaluate(pool, selection, paths, fixed)
        print_rows("selection fixed", references)
        global_q, _ = train(root, "learned-common", training, paths)
        global_rows = evaluate(pool, selection, paths, [global_q])
        print_rows("selection pilot", global_rows)
        # One targeted iteration emphasizes costly urgent misses without changing evaluation rewards.
        urgent_q, _ = train(root, "learned-urgent", training, paths, critical=True)
        urgent_rows = evaluate(pool, selection, paths, [urgent_q])
        print_rows("selection urgent", urgent_rows)
        configurations = [*fixed, global_q, urgent_q]
        comparison = references + global_rows + urgent_rows
        shared_q, _ = train(root, "learned-shared", training, paths, shared=True)
        configurations.append(shared_q)
        shared_rows = evaluate(pool, selection, paths, [shared_q])
        print_rows("selection shared", shared_rows)
        comparison += shared_rows
        choice = select(comparison)
        # Grow distinct experience only if the learned family is eligible and wins selection.
        if choice.startswith("learned"):
            expanded = training + inputs(root, ADDITIONAL, "training")
            if len({s.input_signature for s in expanded+selection+confirmation+audit_days}) != len(expanded+selection+confirmation+audit_days):
                raise ValueError("Expanded training overlap")
            shared = choice == "learned-shared"
            name = "learned-shared-expanded" if shared else "learned-expanded"
            extended, _ = train(root, name, expanded, paths, critical=choice == "learned-urgent", shared=shared)
            configurations.append(extended)
            comparison += evaluate(pool, selection, paths, [extended])
            choice = select(comparison)
        freeze(root, choice, training=describe(training), selection=describe(selection),
               confirmation=describe(confirmation), fitting_days=describe(training))
        confirmed = evaluate(pool, confirmation, paths, configurations)
        print_rows("confirmation", confirmed)
    reports(root, {"selection": comparison, "confirmation": confirmed})
    apply_confirmation(root, choice, confirmed)
    print(f"Policy selected before confirmation: {choice}", flush=True)
    guard_iteration(root, workers)


def freeze(root, choice, **datasets):
    digest_value = digest((root/"models"/f"{choice}.json").read_bytes()) if choice.startswith("learned") else None
    save_json(root/"details"/"selection.json", {"policy": choice, **datasets,
              "criterion": "Critical and total no lower than strict; overtime <=105%; rank Critical, total, reward, overtime",
              "frozen_before_confirmation": True, "checkpoint_sha256": digest_value})


def apply_confirmation(root, choice, rows):
    """Retain the selected challenger only if it meets the same operational limits."""
    stats = {r["policy"]: r for r in aggregate(rows)}
    a, b = stats[choice], stats["strict"]
    passes = (a["critical_on_time"] >= b["critical_on_time"] and a["on_time"] >= b["on_time"]
              and a["overtime_seconds"] <= 1.05 * b["overtime_seconds"])
    save_json(root/"details"/"recommendation.json", {"challenger": choice, "passed_confirmation_limits": passes,
              "recommended_policy": choice if passes else "strict"})
    print(f"Policy retained after confirmation limits: {choice if passes else 'strict'}", flush=True)


def held_out(root, workers, study_root):
    selection = read_json(study_root/"details"/"selection.json")
    paths = tuple(PROJECT_ROOT / d["path"] for d in selection["fitting_days"])
    for spec in selection["fitting_days"]:
        match = next(d for d in dataset(spec["seed"], "training", 4, root) if d.index == spec["day"])
        if match.input_signature != spec["fingerprint"]:
            raise ValueError("Fitting inputs differ from frozen study")
    configs = {policy: (policy, policy, None, False, 60) for policy in ("strict",)}
    guard_manifest = study_root/"details"/"guard-selection.json"
    frozen = [(selection["policy"], selection.get("checkpoint_sha256"))]
    if guard_manifest.exists():
        guard_selection = read_json(guard_manifest)
        frozen.append((guard_selection["choice"], guard_selection.get("checkpoint_sha256")))
    for choice, checksum in frozen:
        if choice.startswith("learned"):
            path = study_root/"models"/f"{choice}.json"
            if digest(path.read_bytes()) != checksum:
                raise ValueError("Selected model has changed")
            model = read_json(path)
            load_checkpoint(model, choice)
            if model["fitting_paths"] != [d["path"] for d in selection["fitting_days"]]:
                raise ValueError("Selected checkpoint expects different fitting paths")
            for policy in (("scarce-guarded", "spatial-guarded") if choice.endswith("-guarded")
                           else ("scarce", "spatial")):
                configs[policy] = (policy, policy.removesuffix("-guarded"), None, False, 60)
            configs[choice] = (choice, "learned", model["weights"], model["critical_training_reward"],
                               model["response_cap_seconds"])
        elif choice != "strict":
            configs[choice] = (choice, choice.removesuffix("-guarded"), None, False, 60)
    reserved = dataset(73, "evaluation", 8, root)
    used = {row["fingerprint"] for key in ("training", "fitting_days", "selection", "confirmation")
            for row in selection[key]}
    if guard_manifest.exists():
        used.update(row["fingerprint"] for row in guard_selection["days"])
    if any(day.input_signature in used for day in reserved):
        raise ValueError("Held-out scenario overlaps the frozen study")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        reports(root, {"held-out": evaluate(pool, reserved, paths, list(configs.values()))})


def load_checkpoint(model, name):
    learner = AllocationQ(model["weights"], alpha=model["alpha"], gamma=model["gamma"],
                          shared=name.startswith("learned-shared"))
    if (model["feature_version"] != learner.feature_version or tuple(model["feature_names"]) != learner.feature_names
            or model["solver"] != SOLVER or model["routing"] != ROAD_CONFIG
            or learner.alpha != .003 or learner.gamma != .5):
        raise ValueError("Incompatible checkpoint")
    return learner


def guard_iteration(root, workers):
    """Test a local overtime constraint after the first confirmation exposed overtime costs."""
    details = root/"details"
    old = read_json(details/"selection.json")
    stages = read_json(details/"evaluations.json")
    if "guard-selection" in stages or (root/"models"/"learned-shared-guarded.json").exists():
        raise ValueError("Existing overtime-guard experiment preserved")
    training = inputs(root, TRAIN, "training")
    selection = inputs(root, SELECTION, "validation")
    confirmation = inputs(root, GUARD_CONFIRMATION, "validation")
    if describe(training) != old["training"] or describe(selection) != old["selection"]:
        raise ValueError("Study inputs changed")
    used = {r["fingerprint"] for key in ("training", "selection", "confirmation") for r in old[key]}
    fresh = {d.input_signature for d in confirmation}
    if len(fresh) != len(confirmation) or fresh & used:
        raise ValueError("Guard confirmation overlaps previous stages")
    paths = tuple(d.path for d in training)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        fixed = [("scarce-guarded", "scarce", None, False, 60), ("spatial-guarded", "spatial", None, False, 60)]
        learned, _ = train(root, "learned-shared-guarded", training, paths, shared=True)
        options = [*fixed, learned]
        guarded = evaluate(pool, selection, paths, options)
        stages["guard-selection"] = [r for r in stages["selection"] if r["policy"] in ACTIONS] + guarded
        print_rows("guard selection", stages["guard-selection"])
        choice = select(stages["guard-selection"])
        save_json(details/"guard-selection.json", {"choice": choice, "days": describe(confirmation),
                  "checkpoint_sha256": digest((root/"models"/f"{choice}.json").read_bytes())
                  if choice.startswith("learned") else None})
        references = [(p, p, None, False, 60) for p in ACTIONS]
        fresh = evaluate(pool, confirmation, paths, references + options)
        stages["guard-confirmation"] = fresh
        print_rows("guard confirmation", fresh)
    prior = read_json(details/"recommendation.json")
    reports(root, stages)
    apply_confirmation(root, choice, fresh)
    recommendation = read_json(details/"recommendation.json")
    if choice not in ACTIONS and recommendation["passed_confirmation_limits"]:
        save_json(details/"prior-selection.json", old)
        freeze(root, choice, training=describe(training), selection=describe(selection),
               confirmation=describe(confirmation), fitting_days=describe(training))
    else:
        save_json(details/"guard-recommendation.json", recommendation)
        save_json(details/"recommendation.json", prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", choices=["allocation"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reproduce", action="store_true")
    parser.add_argument("--guard-iteration", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--held-out", type=Path, help="Explicit frozen development study directory")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = OUTPUT
    if args.guard_iteration and not (args.reproduce or args.held_out):
        guard_iteration(root, args.workers)
        return
    if args.reproduce or args.held_out:
        folder = OUTPUT/("held-out-runs" if args.held_out else "reproductions")
        folder.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="allocation-", dir=folder))
    elif (root/"details"/"selection.json").exists() or any((root/"models").glob("*.json")):
        parser.error("Existing allocation study preserved. Pass --reproduce for a new run.")
    if args.held_out:
        held_out(root, args.workers, args.held_out)
    else:
        study(root, args.workers)


if __name__ == "__main__":
    main()
