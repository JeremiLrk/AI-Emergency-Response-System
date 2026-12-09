"""Deterministic relocation comparison and versioned Q features."""
from ...relocation import STAY

FEATURE_VERSION = 1
ACTION_FEATURE_VERSION = 2
FEATURE_NAMES = ("bias", "day_progress", "free_fraction", "urgent_pending", "current_critical_coverage",
                 "move", "critical_coverage_change", "overall_coverage_change",
                 "relocation_duration", "move_when_capacity_scarce")
ACTION_FEATURE_NAMES = (
    *(f"stay_{name}" for name in FEATURE_NAMES[:5]),
    *(f"move_{name}" for name in FEATURE_NAMES[:5]),
    *FEATURE_NAMES[6:9],
)


def feature_names(version):
    if type(version) is not int or version not in (FEATURE_VERSION, ACTION_FEATURE_VERSION):
        raise ValueError(f"Unknown relocation feature version: {version}")
    return FEATURE_NAMES if version == FEATURE_VERSION else ACTION_FEATURE_NAMES


def encode_features(state, moving, changes, version):
    if version == FEATURE_VERSION:
        return (*state, float(moving), *changes, 1.0 - state[2] if moving else 0.0)
    zeros = (0.0,) * 5
    return (*zeros, *state, *changes) if moving else (*state, *zeros, 0.0, 0.0, 0.0)


def features(snapshot, actions, coverage, settings, *, version=FEATURE_VERSION):
    feature_names(version)
    counts = sum(view.status == "pending" and view.incident.priority in ("High", "Critical")
                 and 0 <= view.incident.deadline - snapshot.time <= 600 for view in snapshot.incidents)
    free = sum(r.can_dispatch for r in snapshot.responders) / max(1, len(snapshot.responders))
    critical, overall = coverage[STAY]
    state = (1.0, snapshot.time / settings.horizon, free, counts / (counts + 4), critical)
    return {
        action: encode_features(state, action is not STAY, (
            coverage[action][0] - critical, coverage[action][1] - overall,
            move.route.seconds / settings.max_seconds if move else 0.0,
        ), version)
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
