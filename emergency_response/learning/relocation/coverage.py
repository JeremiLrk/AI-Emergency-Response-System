"""Training-only counts and simple complete-skill coverage at district centers."""
from collections import Counter
from dataclasses import dataclass
from math import inf

from ...relocation import STAY

PRIORITIES = ("Critical", "High", "Medium", "Low")
THRESHOLDS = dict(zip(PRIORITIES, (300, 600, 1200, 1800), strict=True))
BLOCK_SECONDS = 7200
PROFILE_LIMIT = 4
MIN_BLOCK_CALLS = 20


def block(time):
    return min(5, int(time // BLOCK_SECONDS))


@dataclass(frozen=True)
class HistoricalDemand:
    # Each block holds (priority, exact skill tuple, training count) entries.
    blocks: tuple

    def __post_init__(self):
        if len(self.blocks) != 6:
            raise ValueError("Expected six historical demand blocks")
        for group in self.blocks:
            if not group or any(p not in THRESHOLDS or not skills or type(count) is not int or count < 1
                                for p, skills, count in group):
                raise ValueError("Invalid historical demand profiles")


def fit_demand(days):
    """Fit only labelled training days, keeping the four most common sets per priority."""
    counts = [Counter() for _ in range(6)]
    for split, incidents in days:
        if split != "training":
            raise ValueError("Relocation demand fitting accepts training days only")
        for incident in incidents:
            counts[block(incident.timestamp)][incident.priority, tuple(sorted(incident.required_capabilities))] += 1
    pooled = sum(counts, Counter())
    if not pooled:
        raise ValueError("Cannot fit relocation demand without training incidents")
    profiles = tuple(key for priority in PRIORITIES for key in
                     sorted((k for k in pooled if k[0] == priority),
                            key=lambda k: (-pooled[k], k[1]))[:PROFILE_LIMIT])
    groups = []
    for group in counts:
        # Keep a simple pooled fallback for small blocks and missing priorities.
        use = pooled if sum(group.values()) < MIN_BLOCK_CALLS else group
        selected = tuple((p, skills, use[p, skills]) for p, skills in profiles if use[p, skills])
        groups.append(selected or tuple((p, skills, pooled[p, skills]) for p, skills in profiles))
    return HistoricalDemand(tuple(groups))


def full_skill_arrival(required, earliest):
    """The last of the earliest required providers determines coverage."""
    return max(earliest.get(skill, inf) for skill in required)


class Coverage:
    """Compare coverage now and at a short horizon with the same incident profiles."""

    def __init__(self, demand, times, settings, shifts):
        self.demand, self.times, self.settings = demand, times, settings
        self.roster = None if shifts is None else {}
        for shift in shifts or ():
            self.roster.setdefault(shift.responder_id, []).append(shift)

    def on_duty(self, responder_id, time):
        return self.roster is None or any(s.contains(time) for s in self.roster.get(responder_id, ()))

    def options(self, snapshot, actions, ongoing):
        site_ids = self.settings.staging
        responders = {r.id: r for r in snapshot.responders}
        incident_sites = {v.incident.id: v.incident.location for v in snapshot.incidents}
        moving = {move.responder_id: move.path[-1] for move in ongoing}
        sums = {action: [0.0, 0.0] for action in actions}
        times = tuple(dict.fromkeys((snapshot.time, min(snapshot.time + self.settings.max_seconds,
                                                       self.settings.horizon - 1))))
        for time in times:
            profiles = self.demand.blocks[block(time)]
            overall_n = sum(count for _, _, count in profiles) * len(site_ids)
            critical_n = sum(count for p, _, count in profiles if p == "Critical") * len(site_ids)
            provider_rows = {site: {} for site in site_ids}
            for r in responders.values():
                if time < r.available_at or not self.on_duty(r.id, time):
                    continue
                origin = moving.get(r.id) or r.location or incident_sites.get(r.incident_id)
                if origin is None:
                    continue
                for site, skills in provider_rows.items():
                    duration = self.times.seconds(origin, site)
                    for skill in r.capabilities:
                        skills.setdefault(skill, []).append((duration, r.id))
            for skills in provider_rows.values():
                for skill, rows in skills.items():
                    skills[skill] = sorted(rows)[:2]

            for action, move in actions.items():
                mover = responders[move.responder_id] if move is not None else None
                present = (move is not None and move.arrival_time <= time and self.on_duty(mover.id, time))
                critical = overall = 0
                for site, skills in provider_rows.items():
                    earliest = {skill: next((seconds for seconds, rid in rows
                                             if mover is None or rid != mover.id), inf)
                                for skill, rows in skills.items()}
                    if present:
                        travel = self.times.seconds(move.path[-1], site)
                        for skill in mover.capabilities:
                            earliest[skill] = min(earliest.get(skill, inf), travel)
                    for priority, required, count in profiles:
                        if full_skill_arrival(required, earliest) <= THRESHOLDS[priority]:
                            overall += count
                            if priority == "Critical":
                                critical += count
                sums[action][0] += critical / critical_n if critical_n else 0.0
                sums[action][1] += overall / overall_n
        return {action: (critical / len(times), overall / len(times))
                for action, (critical, overall) in sums.items()}
