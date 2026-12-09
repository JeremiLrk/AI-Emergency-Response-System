"""Course-based linear approximate Q-learning for one relocation decision at a time."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum, hypot, isfinite

from .coverage import PRIORITIES
from .policy import FEATURE_VERSION, feature_names, features
from ...relocation import STAY


@dataclass(frozen=True)
class Rewards:
    on_time: tuple[float, ...] = (12, 4, 2, 1)
    travel_seconds_per_point: float = 600
    overtime_points_per_hour: float = 0.5
    scale: float = 12

    def __post_init__(self):
        weights = tuple(self.on_time)
        if (len(weights) != 4 or any(type(x) not in (int, float) or not isfinite(x) or x < 0
                                     for x in (*weights, self.overtime_points_per_hour))
                or any(type(x) not in (int, float) or not isfinite(x) or x <= 0
                       for x in (self.travel_seconds_per_point, self.scale))):
            raise ValueError("Invalid relocation reward settings")
        object.__setattr__(self, "on_time", weights)

    def points(self, priority):
        return self.on_time[PRIORITIES.index(priority)]

    def total(self, stats, relocation_seconds):
        return (fsum(self.points(p) * stats.priority_outcomes[p].on_time for p in PRIORITIES)
                - relocation_seconds / self.travel_seconds_per_point
                - (stats.workload.overtime_seconds or 0) / 3600 * self.overtime_points_per_hour)


class LinearQ:
    def __init__(self, *, alpha=0.003, gamma=1.0, weights=None, feature_version=FEATURE_VERSION):
        if type(alpha) not in (int, float) or not isfinite(alpha) or alpha <= 0:
            raise ValueError("Use positive finite alpha for relocation")
        if type(gamma) not in (int, float) or not 0 <= gamma <= 1:
            raise ValueError("Use finite gamma between 0 and 1 for relocation")
        self.alpha, self.gamma = alpha, gamma
        self.feature_version = feature_version
        self.feature_names = feature_names(feature_version)
        self.weights = (0.0,) * len(self.feature_names) if weights is None else tuple(weights)
        if len(self.weights) != len(self.feature_names) or not all(isfinite(x) for x in self.weights):
            raise ValueError("Weights must match the relocation feature schema")

    def value(self, vector):
        return fsum(w * f for w, f in zip(self.weights, vector, strict=True))

    def select(self, options, epsilon, rng, *, exploration="ordinary"):
        if epsilon and rng.random() < epsilon:
            if exploration == "balanced" and len(options) > 1:
                if rng.random() < 0.5:
                    return STAY, "explore"
                return rng.choice(tuple(action for action in options if action is not STAY)), "explore"
            return rng.choice(tuple(options)), "explore"
        # Options are ordered with stay first and then stable responder/staging order.
        return max(options, key=lambda a: self.value(options[a])), "greedy"

    def update(self, vector, reward, next_options):
        future = max((self.value(v) for v in next_options.values()), default=0.0)
        diff = reward + self.gamma * future - self.value(vector)
        weights = tuple(w + self.alpha * diff * f for w, f in zip(self.weights, vector, strict=True))
        if not isfinite(diff) or not all(isfinite(w) for w in weights):
            raise ArithmeticError("Nonfinite relocation learning update")
        self.weights = weights
        return diff


class LearningDay:
    def __init__(self, learner, coverage, rewards, shifts, *, training=False, epsilon=0.0, rng=None,
                 exploration="ordinary"):
        if exploration not in ("ordinary", "balanced"):
            raise ValueError("Choose ordinary or balanced exploration")
        self.exploration = exploration
        if not 0 <= epsilon <= 1 or (epsilon and (not training or rng is None)):
            raise ValueError("Exploration is only available in seeded training")
        self.learner, self.coverage, self.rewards = learner, coverage, rewards
        self.training, self.epsilon, self.rng = training, epsilon, rng
        self.roster = None if shifts is None else defaultdict(list)
        for shift in shifts or ():
            self.roster[shift.responder_id].append(shift)
        self.total = self.pending = self.absolute_td = self.max_td = 0.0
        self.previous = self.terminal_td = None
        self.updates = 0
        self.selections = Counter()

    def _book(self, points):
        self.total += points
        self.pending += points

    def completed(self, priority, on_time, members):
        overtime = 0.0
        if self.roster is not None:
            for member in members:
                start, end = member.departure_time, member.completion_time
                covered = fsum(max(0.0, min(end, s.end) - max(start, s.start))
                               for s in self.roster[member.responder_id])
                overtime += max(0.0, end - start - covered)
        self._book((self.rewards.points(priority) if on_time else 0.0)
                   - overtime / 3600 * self.rewards.overtime_points_per_hour)

    def departed(self, move):
        self._book(-move.route.seconds / self.rewards.travel_seconds_per_point)

    def _advance(self, options):
        if self.previous is not None:
            diff = self.learner.update(self.previous, self.pending / self.rewards.scale, options)
            self.updates += 1
            self.absolute_td += abs(diff)
            self.max_td = max(self.max_td, abs(diff))
            if not options:
                self.terminal_td = diff
        self.pending = 0.0

    def choose(self, snapshot, actions, ongoing):
        if len(actions) == 1:
            self.selections["forced_stay"] += 1
            return STAY
        vectors = features(snapshot, actions, self.coverage.options(snapshot, actions, ongoing),
                           self.coverage.settings, version=self.learner.feature_version)
        self._advance(vectors)
        action, reason = self.learner.select(vectors, self.epsilon, self.rng, exploration=self.exploration)
        self.selections[reason + ("_stay" if action is STAY else "_move")] += 1
        if self.training:
            self.previous = vectors[action]
        return action

    def finish(self):
        self._advance({})
        self.previous = None

    def diagnostics(self):
        return {"updates": self.updates, "mean_abs_td": self.absolute_td / max(1, self.updates),
                "max_abs_td": self.max_td, "terminal_td": self.terminal_td,
                "weight_norm": hypot(*self.learner.weights), **self.selections}
