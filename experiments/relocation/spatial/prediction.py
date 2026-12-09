"""Count-based spatial forecasts. Only scoring consumes future windows."""
from collections import Counter, defaultdict

import numpy as np

BLOCK = 7200
RECENT = (900, 1800, 3600)
FUTURE = (600, 1200, 1800)
TICKS = np.arange(3600, 43200 - max(FUTURE) + 1, 600)
NODE_FRACTION = .20


def categories(days):
    incidents = [incident for day in days for incident in day]
    skills = sorted({skill for i in incidents for skill in i.required_capabilities})
    combinations = Counter(tuple(sorted(i.required_capabilities)) for i in incidents
                           if len(i.required_capabilities) > 1)
    common = sorted(combinations, key=lambda key: (-combinations[key], key))[:5]
    return ("all", "critical", "high_or_critical", *("skill/" + s for s in skills),
            *("combination/" + ";".join(s) for s in common))


def tags(incident):
    yield "all"
    if incident.priority == "Critical":
        yield "critical"
    if incident.priority in ("High", "Critical"):
        yield "high_or_critical"
    yield from ("skill/" + s for s in incident.required_capabilities)
    yield "combination/" + ";".join(sorted(incident.required_capabilities))


def recent_counts(incidents, now, seconds, assignment, category="all"):
    """Safe at decision time even if an offline caller passes a whole day."""
    return Counter(assignment[i.location] for i in incidents
                   if now - seconds < i.timestamp <= now and category in tags(i))


class DayCounts:
    """Prefix counts indexed by release time. Window ends are inclusive."""

    def __init__(self, incidents, regions, labels):
        indexed = {label: index for index, label in enumerate(labels)}
        areas = {key: index for index, key in enumerate(regions.staging)}
        ordered = sorted(incidents, key=lambda i: i.timestamp)
        self.times = np.array([i.timestamp for i in ordered])
        counts = np.zeros((len(ordered) + 1, len(labels), len(areas)), dtype=np.int32)
        for position, incident in enumerate(ordered, 1):
            area = areas[regions.assignment[incident.location]]
            for label in tags(incident):
                if label in indexed:
                    counts[position, indexed[label], area] += 1
        self.prefix = counts.cumsum(axis=0, dtype=np.int32)

    def between(self, left, right):
        at = self.times.searchsorted
        return self.prefix[at(right, side="right")] - self.prefix[at(left, side="right")]


def normalized(counts, fallback):
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, total, out=np.broadcast_to(fallback, counts.shape).copy(), where=total != 0)


def forecast(recent, historical, clock, uniform):
    now = normalized(recent, uniform)
    return {"uniform_regions": np.broadcast_to(uniform, now.shape),
            "historical": np.broadcast_to(historical, now.shape),
            "historical_clock": np.broadcast_to(clock, now.shape),
            "recent": now, "half_history_half_recent": (historical + now) / 2}


def capture_weights(shares, sizes):
    """Rank predicted demand per road node. Split the cutoff budget across ties."""
    density = np.round(shares / sizes, 14)
    order = np.argsort(-density, axis=-1)
    limit = sizes.sum() * NODE_FRACTION
    index = (sizes[order].cumsum(axis=-1) < limit).sum(axis=-1, keepdims=True)
    cutoff = np.take_along_axis(np.take_along_axis(density, order, axis=-1), index, axis=-1)
    above, tied = density > cutoff, density == cutoff
    fraction = (limit - (above * sizes).sum(axis=-1, keepdims=True)) / (tied * sizes).sum(axis=-1, keepdims=True)
    return above + tied * fraction


def history_model(days, regions, labels):
    # A clock block is known from current time. The fit sees historical days only.
    counts = sum(DayCounts(day, regions, labels).between(np.arange(6)*BLOCK - .001,
                 (np.arange(6)+1)*BLOCK - .001) for day in days)
    uniform = np.full(len(regions.staging), 1 / len(regions.staging))
    historical = normalized(counts.sum(axis=0), uniform)
    clock = normalized(counts, historical)
    return historical, clock, uniform


def score_day(incidents, regions, labels, historic, *, ticks=TICKS, lead=0):
    historical, clock, uniform = historic
    counts = DayCounts(incidents, regions, labels)
    size = np.array([len(regions.members[key]) for key in regions.staging])
    # This is the only future input, confined to evaluation targets.
    future = {h: counts.between(ticks + lead, ticks + lead + h) for h in FUTURE}
    for window in RECENT:
        observed = counts.between(ticks - window, ticks)
        predicted = forecast(observed, historical, clock[ticks // BLOCK], uniform)
        for method, shares in predicted.items():
            weights = capture_weights(shares, size)
            for horizon, actual in future.items():
                total = actual.sum(axis=-1)
                nonempty = total > 0
                hit = (weights * actual).sum(axis=(0, 2))
                # Half total absolute share error is the fraction of share misplaced.
                error = (abs(shares - normalized(actual, uniform)).sum(axis=-1) / 2 * nonempty).sum(axis=0)
                for k, label in enumerate(labels):
                    yield {"representation": regions.name, "observation_minutes": window // 60,
                           "future_minutes": horizon // 60, "category": label, "method": method,
                           "future_calls": int(total[:, k].sum()), "captured_calls": float(hit[k]),
                           "scored_ticks": int(nonempty[:, k].sum()), "share_error_sum": float(error[k]),
                           "ticks": len(ticks), "empty_recent_ticks": int(sum(observed[:, k].sum(axis=-1) == 0)),
                           "empty_recent_region_windows": int((observed[:, k] == 0).sum()),
                           "usable_regions": len(size), "regions": len(regions.members)}


KEYS = ("representation", "observation_minutes", "future_minutes", "category", "method")


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["cohort"], *(row[key] for key in KEYS))].append(row)
    for keys, group in groups.items():
        calls = sum(r["future_calls"] for r in group)
        scored = sum(r["scored_ticks"] for r in group)
        ticks = sum(r["ticks"] for r in group)
        regions = group[0]["usable_regions"]
        yield {"cohort": keys[0], **dict(zip(KEYS, keys[1:], strict=True)), "evaluated_days": len(group),
               "regions": group[0]["regions"], "usable_regions": regions, "scored_ticks": scored,
               "future_call_window_occurrences": calls,
               "capture_percent": 100 * sum(r["captured_calls"] for r in group) / calls if calls else None,
               "misplaced_share_percent": 100 * sum(r["share_error_sum"] for r in group) / scored if scored else None,
               "empty_recent_windows_percent": 100 * sum(r["empty_recent_ticks"] for r in group) / ticks,
               "empty_recent_region_windows_percent": 100 * sum(r["empty_recent_region_windows"] for r in group)
               / (regions * ticks)}
