"""Deterministic relocation comparison and the ten versioned Q features."""
from ...relocation import STAY

FEATURE_VERSION = 1
FEATURE_NAMES = ("bias", "day_progress", "free_fraction", "urgent_pending", "current_critical_coverage",
                 "move", "critical_coverage_change", "overall_coverage_change",
                 "relocation_duration", "move_when_capacity_scarce")


def features(snapshot, actions, coverage, settings):
    counts = sum(view.status == "pending" and view.incident.priority in ("High", "Critical")
                 and 0 <= view.incident.deadline - snapshot.time <= 600 for view in snapshot.incidents)
    free = sum(r.can_dispatch for r in snapshot.responders) / max(1, len(snapshot.responders))
    critical, overall = coverage[STAY]
    state = (1.0, snapshot.time / settings.horizon, free, counts / (counts + 4), critical)
    return {
        action: (*state, float(action is not STAY), coverage[action][0] - critical,
                 coverage[action][1] - overall, move.route.seconds / settings.max_seconds if move else 0.0,
                 1.0 - free if move else 0.0)
        for action, move in actions.items()
    }


def heuristic(snapshot, actions, ongoing, coverage, threshold=0.02):
    if len(actions) == 1:
        return STAY
    scores = coverage.options(snapshot, actions, ongoing)
    critical, overall = scores[STAY]
    values = {a: 2 * (c - critical) + (o - overall)
              - 0.10 * (actions[a].route.seconds / coverage.settings.max_seconds if actions[a] else 0.0)
              for a, (c, o) in scores.items()}
    best = max(values, key=values.get)
    return best if values[best] > threshold else STAY
