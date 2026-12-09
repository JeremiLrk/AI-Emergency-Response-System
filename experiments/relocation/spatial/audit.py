"""Observational audit of frozen relocation and matched feasibility on its snapshots."""
from collections import defaultdict
from dataclasses import replace
from math import fsum

from emergency_response.allocation import CspTeamAllocator
from emergency_response.learning.relocation.coverage import Coverage
from emergency_response.learning.relocation.learner import LearningDay
from emergency_response.learning.relocation.policy import heuristic
from emergency_response.learning.relocation.training import (
    Day, ROAD_CONFIG, SOLVER, load_checkpoint,
)
from emergency_response.outputs import make_plan, make_relocations
from emergency_response.plan_validation import validate_plan
from emergency_response.relocation import RelocationSession, TravelTimes
from emergency_response.simulation import simulate_teams
from emergency_response.statistics import summarize, summarize_relocation
from experiments.late_admission.common import digest, read_json
from .geometry import immediate_supply
from .prediction import recent_counts


class ObservedSession(RelocationSession):
    def __init__(self, settings, episode, regions, choose):
        super().__init__(settings, choose, observer=episode)
        self.regions_to_measure = regions
        self.ticks = []
        self.supply = []

    def bind(self, graph, nodes, shifts):
        super().bind(graph, nodes, shifts)
        self.alternatives = {}
        for region in self.regions_to_measure:
            if tuple(region.staging.values()) == self.settings.staging:
                continue
            probe = RelocationSession(replace(self.settings, staging=tuple(region.staging.values())),
                                      self.choose, times=self.times)
            probe.bind(graph, nodes, shifts)
            # Keep original source-region guard centers even with a larger destination set.
            probe.centers = self.centers
            self.alternatives[region.name] = probe

    def decide(self, snapshot, route_to, ongoing):
        genuine = self.counts["genuine"]
        options = self.counts["move_options"]
        move = super().decide(snapshot, route_to, ongoing)
        row = {"tick": snapshot.time, "moved": move is not None, "relocated_responder": move.responder_id if move else None,
               "genuine": self.counts["genuine"] > genuine,
               "original_move_options": self.counts["move_options"] - options}
        for name, probe in self.alternatives.items():
            probe.last_arrival = self.last_arrival
            row[f"{name}_move_options"] = len(probe.options(snapshot, route_to)) - 1
        self.ticks.append(row)
        if snapshot.time % 3600 == 0:
            incidents = tuple(v.incident for v in snapshot.incidents)
            district = self.regions_to_measure[0]
            pressure = recent_counts(incidents, snapshot.time, 1800, district.assignment, "critical")
            for area, site in district.staging.items():
                supply = immediate_supply(snapshot.responders, site, self.times, 300, ("Medical emergency", "Rescue"))
                self.supply.append({"tick": snapshot.time, "district": area, "site": site,
                                    "recent_critical": pressure[area], **supply})
        return move


def assess_day(spec, model_path, regions, *, use_heuristic=False):
    """Run one frozen training-day audit. No update, no new model, no counterfactual."""
    demand, settings, rewards, learner, threshold = load_checkpoint(model_path)
    day = Day.load(spec.path)
    initial_weights = learner.weights
    coverage = Coverage(demand, TravelTimes(day.graph), settings, day.scenario.shifts)
    episode = LearningDay(learner, coverage, rewards, day.scenario.shifts)
    def heuristic_choice(snapshot, actions, ongoing):
        return heuristic(snapshot, actions, ongoing, coverage, threshold)

    session = ObservedSession(settings, episode, regions, heuristic_choice if use_heuristic else episode.choose)
    result = simulate_teams(day.scenario, day.graph, CspTeamAllocator(
        deterministic_work_limit=SOLVER["deterministic_work_limit"], memo=day._allocation_memo),
        strict_deadlines=True, route_planner=day._router(), reporting="summary", relocation=session)
    if learner.weights != initial_weights or episode.updates:
        raise ValueError("Frozen audit changed learned weights")
    replay = validate_plan(day.scenario, make_plan(result), team_plan=True, **ROAD_CONFIG,
                           relocation_settings=settings, relocations=make_relocations(result))
    if not replay.valid or replay.statistics != summarize(result):
        raise ValueError("Independent replay did not reproduce frozen audit")
    workload = summarize_relocation(replay.statistics.workload, result.relocations, day.scenario.roads)
    if replay.relocation_workload != workload:
        raise ValueError("Independent replay did not reproduce relocation workload")
    incidents = {view.incident.id: view for view in result.incidents}
    commitments = defaultdict(list)
    for assignment in result.assignments:
        commitments[assignment.incident_id].append(assignment)
    completions = []
    for incident, assignments in commitments.items():
        view = incidents[incident]
        credited = rewards.points(view.incident.priority) if view.deadline_result == "met" else 0
        # Identical overtime accounting via the existing reward observer.
        meter = LearningDay(learner, None, rewards, day.scenario.shifts)
        meter.completed(view.incident.priority, view.deadline_result == "met", assignments)
        completions.append((assignments[0].completion_time, credited, credited - meter.total,
                            {a.responder_id for a in assignments}))
    moves = {move.departure_time: move for move in result.relocations}
    genuine = [row for row in session.ticks if row["genuine"]]
    for index, row in enumerate(genuine):
        start = row["tick"]
        end = genuine[index + 1]["tick"] if index + 1 < len(genuine) else result.time
        window = [(points, overtime, responders) for t, points, overtime, responders in completions if start < t <= end]
        move = moves.get(start)
        relocation_cost = move.route.seconds / rewards.travel_seconds_per_point if move else 0.
        row.update(transition_end=end, emergency_points=fsum(x[0] for x in window),
                   overtime_points=fsum(x[1] for x in window), relocation_cost_points=relocation_cost,
                   transition_points=fsum(x[0] - x[1] for x in window) - relocation_cost,
                   emergency_points_without_mover_in_team=fsum(points for points, _, responders in window
                                                              if move and move.responder_id not in responders)
                   if move else None)
        if move is None:
            continue
        next_move = next((other.departure_time for other in result.relocations
                          if other.responder_id == move.responder_id and other.departure_time > start), None)
        jobs = [a for a in result.assignments if a.responder_id == move.responder_id
                and a.departure_time >= move.arrival_time and (next_move is None or a.departure_time < next_move)]
        first = min(jobs, key=lambda a: a.departure_time, default=None)
        row.update(trip_seconds=move.route.seconds, destination=move.path[-1],
                   reassigned_before_next_relocation=bool(first),
                   moved_again_without_assignment=next_move is not None and first is None,
                   seconds_until_assignment=first.departure_time - move.arrival_time if first else None,
                   assignment_within_300_road_seconds=(session.times.seconds(
                       move.path[-1], incidents[first.incident_id].incident.location) <= 300) if first else None)
    if abs(rewards.total(replay.statistics, workload.relocation_seconds) - episode.total) > 1e-8:
        raise ValueError("Reward audit disagrees with independently replayed totals")
    return session.ticks, session.supply


def checkpoint_audit(root):
    """Read checkpoint identity, real weights, training counts and saved policy exports."""
    rows = []
    for path in sorted((root / "models").glob("*.json")):
        name = path.stem
        if name.startswith(("experiment5_", "experiment6_")):
            experiment, setting, round_ = name.rsplit("-v", 1)[0], name.split("-v", 1)[1].split("-round-")[0], name[-1]
            details = root / "details" / experiment / ("v" + setting)
        elif name.startswith("round-"):
            details, round_ = root / "details/experiment3_rl_pilot", name[-1]
        elif name.startswith("experiment4-balanced"):
            details, round_ = root / "details/experiment4_balanced_exploration", name[-1]
        else:
            continue
        _, _, _, learner, _ = load_checkpoint(path)
        history = read_json(details / "history.json")["rounds"][int(round_) - 1]
        plans = details / f"round-{round_}-plans"
        rows.append({"model": path.name, "version": learner.feature_version, "gamma": learner.gamma,
                     "weight_count": len(learner.weights),
                     "weight_fingerprint": digest(repr(learner.weights).encode()),
                     "training_choices_by_day": [{k: d["learning"].get(k, 0) for k in (
                         "forced_stay", "greedy_stay", "greedy_move", "explore_stay", "explore_move")}
                         for d in history["training"]],
                     "frozen_output_hashes": {p.relative_to(plans).as_posix(): digest(p.read_bytes())
                         for p in sorted(plans.glob("day-*/0-learned/*.json"))
                         if p.name in ("plan.json", "relocations.json")}})
    return rows
