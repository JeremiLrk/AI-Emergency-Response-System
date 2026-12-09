"""Read-only operational diagnostics on the Experiment 8 development trajectories."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import inf, isfinite
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp, NamedTemporaryFile

from emergency_response.learning.relocation.coverage import PRIORITIES
from emergency_response.learning.relocation.learner import Rewards
from emergency_response.learning.relocation.training import ROAD_CONFIG, SOLVER
from emergency_response.relocation import RelocationSettings, TravelTimes, district
from emergency_response.simulation import _Simulator, _add_time
from experiments.late_admission.common import read_json, save_csv

from .heuristic_workflow import NAME as REFERENCES, OUTPUT, POLICIES, THRESHOLD, evaluation, gate, prepare_days

NAME = "experiment9_bottleneck_analysis"
HISTORY_SECONDS = 1800


class Trace:
    """Observe actual emergency decisions and their solver results without rescheduling events."""

    def __init__(self):
        self.decisions = []

    def simulate(self, scenario, graph, allocator, *, strict_deadlines, route_planner, reporting, relocation):
        trace = self
        solve = allocator.solve

        def observe_solver(snapshot, candidates, *, decision_scope):
            result = solve(snapshot, candidates, decision_scope=decision_scope)
            trace.solved = candidates, result
            return result

        allocator.solve = observe_solver

        class ObservedSimulator(_Simulator):
            def _dispatch_teams(self, snapshot):
                trace.solved = None
                super()._dispatch_teams(snapshot)
                trace.decisions.append((snapshot, trace.solved, tuple(self.active_relocations.values())))

        engine = ObservedSimulator(scenario, graph, allocator, strict_deadlines, (), route_planner, False,
                                   team_mode=True, reporting=reporting, relocation=relocation)
        self.result = engine.run()
        self.scenario, self.times = scenario, TravelTimes(graph)
        return self.result


def provider_times(incident, responders, arrival):
    """Fastest provider per skill. A union of timely providers contains a minimal team."""
    best = dict.fromkeys(incident.required_capabilities, inf)
    for responder in responders:
        skills = responder.capabilities & incident.required_capabilities
        if skills:
            at = arrival(responder)
            for skill in skills:
                best[skill] = min(best[skill], at)
    return best


def road_steps(move, graph):
    """Reconstruct the cumulative directed road costs from a recorded route."""
    elapsed = 0.0
    steps = []
    for origin, target, key in zip(move.path, move.path[1:], move.route.roads):
        edge, = (edge for edge in graph.neighbors(origin) if edge.target == target and edge.road_id == key)
        elapsed += edge.seconds
        steps.append((target, _add_time(move.departure_time, elapsed), edge.seconds))
    if elapsed != move.route.seconds:
        raise ValueError("Archived route cost disagrees with its directed edges")
    return steps


def diversion_point(move, steps, now):
    if now == move.departure_time:
        return move.path[0], now
    return next((node, arrival) for node, arrival, _ in steps if arrival >= now)


def audit(trace, policy):
    times, scenario = trace.times, trace.scenario
    outcomes = {v.incident.id: v.deadline_result for v in trace.result.incidents}
    missed = {key for key, verdict in outcomes.items() if verdict != "met"}
    opportunity, probes, movement, by_move = [], [], [], []
    moves = getattr(trace.result, "relocations", ())
    steps = {move: road_steps(move, times.graph) for move in moves}
    for move in moves:
        by_move.append({"responder": move.responder_id, "origin": move.path[0], "destination": move.path[-1],
                        "departure": move.departure_time, "planned_arrival": move.arrival_time,
                        "route": list(move.path), "directed_road_seconds": [s[2] for s in steps[move]],
                        "capabilities": sorted(next(r.capabilities for r in scenario.responders
                                                    if r.id == move.responder_id))})
    cohort = defaultdict(list)
    nodes = {n.id: n for n in scenario.nodes}
    seen_releases = set()
    sampled_times = set()
    pending_opportunities = {}
    shifts = None if scenario.shifts is None else defaultdict(list)
    for shift in scenario.shifts or ():
        shifts[shift.responder_id].append(shift)
    changes = [{"incident": a.incident_id, "responder": a.responder_id,
                "origin_district": district(nodes[a.route.nodes[0]]),
                "destination_district": district(nodes[a.route.nodes[-1]]),
                "departure": a.departure_time, "arrival": a.arrival_time, "completion": a.completion_time}
               for a in trace.result.assignments]
    for snapshot, solved, active in trace.decisions:
        now = snapshot.time
        # The decision view contains released incidents only.
        free = tuple(r for r in snapshot.responders if r.can_dispatch)
        duty = tuple(r for r in snapshot.responders if r.on_duty)
        options = defaultdict(list)
        selected = {}
        if solved:
            candidates, result = solved
            for team in candidates:
                options[team.incident_id].append(team)
            selected = {t.incident_id: {m.responder_id for m in t.members} for t in result.selected}
        for v in snapshot.incidents:
            i = v.incident
            if v.status != "pending" or i.deadline < now:
                continue
            base_times = provider_times(i, free, lambda r: _add_time(now, t)
                                        if isfinite(t := times.seconds(r.location, i.location)) else inf)
            if i.id in missed:
                required = i.required_capabilities
                population_skills = set().union(*(r.capabilities for r in snapshot.responders))
                duty_skills = set().union(*(r.capabilities for r in duty))
                busy_skills = set().union(*(r.capabilities for r in duty if r.status not in ("available", "relocating")))
                off_skills = set().union(*(r.capabilities for r in snapshot.responders if not r.on_duty))
                moving_skills = set().union(*(r.capabilities for r in duty if r.status == "relocating"))
                unavailable = {skill for skill in required if not any(skill in r.capabilities for r in free)}
                options_here = options.get(i.id, ())
                used = set().union(*(ids for k, ids in selected.items() if k != i.id))
                row = {"incident": i.id, "priority": i.priority, "tick": now, "at_release": now == i.timestamp,
                       "capability": bool(required - population_skills),
                       "shift": bool((required - duty_skills) & off_skills),
                       "busy": bool(unavailable & busy_skills), "relocating": bool(unavailable & moving_skills),
                       "geographic_skill": any(isfinite(t) and t > i.deadline for t in base_times.values()),
                       "unreachable_skill": any(t == inf and s not in unavailable for s, t in base_times.items()),
                       "zero_travel_team": not unavailable,
                       "half_travel_team": not unavailable and all(now + (t - now) / 2 <= i.deadline
                                                                  for t in base_times.values()),
                       "actual_team": bool(options_here),
                       "competition": bool(options_here) and all(used & {m.responder_id for m in team.members}
                                                                for team in options_here),
                       "solver_unproven": bool(options_here) and not result.diagnostic.lexicographic_optimal,
                       "solver_status": result.diagnostic.status if options_here else None,
                       "team_options": len(options_here), "selected_other_incidents": sorted(selected),
                       "skills": {s: {"on_duty": [r.id for r in duty if s in r.capabilities],
                                      "free": [r.id for r in free if s in r.capabilities],
                                      "earliest": at if isfinite(at) else None}
                                  for s, at in base_times.items()}}
                probes.append(row)
                cohort[i.id].append(row)
            if not active:
                continue
            at_release = now == i.timestamp and i.id not in seen_releases
            if at_release:
                seen_releases.add(i.id)
            divert, wait = base_times.copy(), base_times.copy()
            alternatives = []
            responders = {r.id: r for r in duty}
            for move in active:
                r = responders.get(move.responder_id)
                if r is None or not r.capabilities & i.required_capabilities:
                    continue
                node, at = diversion_point(move, steps[move], now)
                def arrival(origin, ready):
                    if shifts is not None and not any(s.contains(ready) for s in shifts[r.id]):
                        return inf
                    duration = times.seconds(origin, i.location)
                    return _add_time(ready, duration) if isfinite(duration) else inf

                diverted = arrival(node, at)
                completed = arrival(move.path[-1], move.arrival_time)
                for skill in r.capabilities & i.required_capabilities:
                    divert[skill] = min(divert[skill], diverted)
                    wait[skill] = min(wait[skill], completed)
                alternatives.append({"responder": r.id, "move_departure": move.departure_time,
                                     "planned_arrival": move.arrival_time, "diversion_node": node,
                                     "diversion_time": at, "incident_on_route": i.location in move.path,
                                     "incident_on_remaining_route": i.location in move.path[move.path.index(node):],
                                     "diverted_arrival": diverted if isfinite(diverted) else None,
                                     "completed_then_arrival": completed if isfinite(completed) else None,
                                     "earlier": diverted < completed and diverted <= i.deadline})
            before, after = max(base_times.values()), max(divert.values())
            waiting = max(wait.values())
            candidate = {"incident": i.id, "priority": i.priority, "released": i.timestamp,
                         "decision_time": now, "at_release": at_release,
                         "relevant": bool(alternatives), "on_time": outcomes[i.id] == "met",
                         "earlier_responder": any(a["earlier"] for a in alternatives),
                         "no_diversion_team": before <= i.deadline,
                         "diversion_team": after <= i.deadline and after < waiting,
                         "new_timely_team": before > i.deadline >= after and after < waiting,
                         "saved_seconds": waiting - after if after <= i.deadline and after < waiting
                         and isfinite(waiting) else None, "alternatives": alternatives}
            if at_release:
                opportunity.append(candidate)
            elif candidate["diversion_team"]:
                prior = pending_opportunities.get(i.id)
                # Retain one strongest opportunity per incident outside the release decision.
                if prior is None or (candidate["new_timely_team"], candidate["saved_seconds"] or 0) > (
                        prior["new_timely_team"], prior["saved_seconds"] or 0):
                    pending_opportunities[i.id] = candidate
        if policy == "strict" and now not in sampled_times and any(
                v.incident.timestamp == now for v in snapshot.incidents):
            sampled_times.add(now)
            for area, site in enumerate(RelocationSettings().staging):
                live = {r.id for r in snapshot.responders if r.location is not None
                        and district(nodes[r.location]) == area}
                near = tuple(r for r in free if times.seconds(r.location, site) <= 300)
                inc = {v.incident.id for v in snapshot.incidents
                       if now - HISTORY_SECONDS < v.incident.timestamp <= now
                       and district(nodes[v.incident.location]) == area}
                local = tuple(r for r in snapshot.responders if r.id in live)
                inbound = {v.incident.id for v in snapshot.incidents
                           if v.status == "travelling" and district(nodes[v.incident.location]) == area}
                movement.append({"time": now, "district": area, "recent_calls": len(inc),
                                 "available_local": sum(r.can_dispatch for r in local),
                                 "busy_local": sum(r.status != "available" for r in local),
                                 "treating_local": sum(r.status == "treating" for r in local),
                                 "travelling_to_district": sum(r.incident_id in inbound and r.status == "travelling"
                                                               for r in snapshot.responders),
                                 "available_within_300s": len(near),
                                 "arrivals_from_other_district": sum(
                                     trip["origin_district"] != area == trip["destination_district"]
                                     and now - HISTORY_SECONDS < trip["arrival"] <= now for trip in changes),
                                 "departures_to_other_district": sum(
                                     trip["destination_district"] != area == trip["origin_district"]
                                     and now - HISTORY_SECONDS < trip["departure"] < now for trip in changes),
                                 "emergency_completions": sum(
                                     trip["destination_district"] == area
                                     and now - HISTORY_SECONDS < trip["completion"] <= now for trip in changes),
                                 "skill_providers_within_300s": dict(Counter(s for r in near for s in r.capabilities))})
    incidents = []
    for i in scenario.incidents:
        if i.id not in missed:
            continue
        evidence = cohort[i.id]
        incidents.append({"incident": i.id, "priority": i.priority, "observed_decisions": len(evidence),
                          **{k: any(r[k] for r in evidence) for k in (
                              "capability", "shift", "busy", "relocating", "geographic_skill",
                              "unreachable_skill", "zero_travel_team", "half_travel_team", "actual_team",
                              "competition", "solver_unproven")},
                          "decision_evidence": evidence})
    return {"incidents": incidents, "opportunities": opportunity, "moves": by_move,
            "movement": movement, "emergency_trips": changes,
            "later_opportunities": list(pending_opportunities.values())}


def audit_day(task):
    seed, index, path, history, capability = task
    result = []
    for policy in POLICIES:
        trace = Trace()
        metrics = evaluation(path, history, capability, policy, simulator=trace.simulate)
        result.append({"seed": seed, "day_index": index, "policy": policy, "metrics": metrics,
                       **audit(trace, policy)})
    return result


def summarize(records):
    for policy in POLICIES:
        group = [r for r in records if r["policy"] == policy]
        for priority in (*PRIORITIES, "All"):
            incidents = [i for r in group for i in r["incidents"] if priority in (i["priority"], "All")]
            opportunities = [i for r in group for i in r["opportunities"] if priority in (i["priority"], "All")]
            later = [i for r in group for i in r["later_opportunities"] if priority in (i["priority"], "All")]
            motion = [row for r in group for row in r["movement"]] if priority == "All" else []
            trips = [row for r in group for row in r["emergency_trips"]] if priority == "All" else []
            saves = [x["saved_seconds"] for x in opportunities if x["saved_seconds"] is not None]
            hot, other = [], []
            tick_rows = defaultdict(list)
            for record in group if motion else ():
                for row in record["movement"]:
                    tick_rows[record["seed"], record["day_index"], row["time"]].append(row)
            for areas in tick_rows.values():
                peak = max(a["recent_calls"] for a in areas)
                hot.extend(a for a in areas if a["recent_calls"] == peak)
                other.extend(a for a in areas if a["recent_calls"] < peak)
            yield {"policy": policy, "priority": priority, "days": len(group), "unhandled": len(incidents),
                   "observed_unhandled": sum(bool(i["observed_decisions"]) for i in incidents),
                   **{f"ever_{k}": sum(i[k] for i in incidents) for k in (
                       "capability", "shift", "busy", "relocating", "geographic_skill",
                       "unreachable_skill", "zero_travel_team", "half_travel_team", "actual_team",
                       "competition", "solver_unproven")},
                   "positioning_upper_bound": sum(i["zero_travel_team"] and not i["actual_team"] for i in incidents),
                   "half_travel_new_team": sum(i["half_travel_team"] and not i["actual_team"] for i in incidents),
                   "blocker_overlaps": " ".join(
                       f"{'+'.join(keys)}:{count}" for keys, count in sorted(Counter(
                           tuple(k for k in ("capability", "shift", "busy", "relocating", "geographic_skill",
                                             "unreachable_skill", "competition", "solver_unproven") if i[k])
                           for i in incidents).items()) if keys),
                   "relocations": sum(len(r["moves"]) for r in group) if priority == "All" else None,
                   "released_during_relocation": len(opportunities),
                   "relevant_relocating_responder": sum(x["relevant"] for x in opportunities),
                   "earlier_timely_responder": sum(x["earlier_responder"] for x in opportunities),
                   "earlier_complete_team": sum(x["diversion_team"] for x in opportunities),
                   "new_timely_team_at_release": sum(x["new_timely_team"] for x in opportunities),
                   "previously_unhandled_new_team": sum(x["new_timely_team"] and not x["on_time"] for x in opportunities),
                   "later_earlier_complete_team": len(later),
                   "later_previously_unhandled_new_team": sum(x["new_timely_team"] and not x["on_time"] for x in later),
                   "mean_diversion_saving_seconds": mean(saves) if saves else None,
                   "emergency_responder_trips": len(trips) if motion else None,
                   "cross_district_emergency_trips": sum(r["origin_district"] != r["destination_district"] for r in trips)
                   if motion else None,
                   **{f"{label}_mean_{key}": mean(x[key] for x in areas) if areas else None
                      for label, areas in (("hot", hot), ("other", other))
                      for key in ("recent_calls", "available_local", "busy_local", "treating_local",
                                  "travelling_to_district", "available_within_300s", "arrivals_from_other_district",
                                  "departures_to_other_district", "emergency_completions")}}


def verify_archive(records):
    archived = read_json(OUTPUT / "details" / REFERENCES / "per-day.json")
    fields = ("scenario", "released", "on_time", "critical_on_time", "unhandled", "moves", "relocation_seconds",
              "relocation_distance", "total_occupied_seconds", "overtime_seconds", "reward")
    known = {(r["generator_seed"], r["day_index"], r["policy"]): r for r in archived}
    for r in records:
        key = r["seed"], r["day_index"], r["policy"]
        if any(known[key][k] != r["metrics"][k] for k in fields):
            raise ValueError(f"Trace disagrees with archived Experiment 8 metrics for {key}")


def run(root, workers, limit):
    details = root / "details" / NAME
    summary = root / "summaries" / f"{NAME}.csv"
    if summary.exists() or (details / "trajectory-audit.json.gz").exists():
        raise ValueError(f"Saved results already exist at {summary}. Use --reproduce.")
    manifest = gate()
    tasks, days, _ = prepare_days(manifest, details / "logs")
    archived = read_json(OUTPUT / "details" / REFERENCES / "run.json")
    expected = {"development_days": days, "history": manifest["cohorts"]["history"],
                "settings": asdict(RelocationSettings()), "reward": asdict(Rewards()),
                "routing": ROAD_CONFIG, "solver": SOLVER, "threshold": THRESHOLD}
    for key, value in json.loads(json.dumps(expected)).items():
        if archived[key] != value:
            raise ValueError(f"{key} differs from the Experiment 8 archive")
    tasks = tasks[:limit]
    records = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=get_context("spawn")) as pool:
        for group in pool.map(audit_day, tasks):
            records.extend(group)
            print(f"Audited seed {group[0]['seed']} day {group[0]['day_index']}", flush=True)
    verify_archive(records)
    details.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=details, delete=False) as file:
        temporary = Path(file.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as file:
            json.dump(records, file, separators=(",", ":"), allow_nan=False)
        temporary.replace(details / "trajectory-audit.json.gz")
    finally:
        temporary.unlink(missing_ok=True)
    for name in ("incidents", "opportunities", "later_opportunities", "moves", "movement", "emergency_trips"):
        save_csv(details / f"{name}.csv", [
            {"seed": r["seed"], "day_index": r["day_index"], "policy": r["policy"],
             **{k: v for k, v in row.items() if not isinstance(v, (list, dict))}}
            for r in records for row in r[name]])
    save_csv(summary, list(summarize(records)))
    print(f"Main CSV: {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", choices=["9a"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--days", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = OUTPUT
    if args.reproduce or args.days != 8:
        parent = OUTPUT / "reproductions"
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="experiment9a-", dir=parent))
    try:
        run(root, args.workers, args.days)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
