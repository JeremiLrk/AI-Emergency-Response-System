"""Course linear Q-learning using the existing update and epsilon-greedy selection."""
from collections import defaultdict
from math import isfinite
from types import SimpleNamespace

from ..relocation.learner import LearningDay, LinearQ, Rewards
from .policy import FEATURE_NAMES, SHARED_FEATURE_NAMES, WORKLOAD_FEATURE_NAMES


class AllocationQ(LinearQ):
    def __init__(self, weights=None, *, alpha=.003, gamma=.5, shared=False, workload_aware=False):
        """Initialize an allocation learner for the requested feature schema.

        Preconditions: Alpha is positive and finite, gamma is between zero and one, and any
            supplied weights match the schema.
        Postconditions: The learner has ordered feature names and a finite weight tuple. New
            weights start at zero.
        """
        # Choose the feature schema before checking the checkpoint weights.
        if not isfinite(alpha) or alpha <= 0 or not 0 <= gamma <= 1:
            raise ValueError("Invalid allocation Q parameters")
        self.alpha, self.gamma = alpha, gamma
        if workload_aware and not shared:
            raise ValueError("Workload interactions require shared features")
        self.shared = shared
        self.workload_aware = workload_aware
        self.feature_version = "allocation-v2" if shared else "allocation-v1"
        self.feature_names = SHARED_FEATURE_NAMES if shared else FEATURE_NAMES
        if workload_aware:
            self.feature_version, self.feature_names = "allocation-v3", WORKLOAD_FEATURE_NAMES
        self.weights = (0.,) * len(self.feature_names) if weights is None else tuple(weights)
        if len(self.weights) != len(self.feature_names) or not all(isfinite(w) for w in self.weights):
            raise ValueError("Invalid allocation checkpoint weights")


class Episode(LearningDay):
    def __init__(self, learner, shifts, *, training=False, epsilon=0., rng=None, critical=False, variant="common"):
        """Set up one day of allocation decisions, rewards, and diagnostics.

        Preconditions: Supply a learner, public duty roster, and supported reward variant.
            Exploration requires seeded training.
        Postconditions: Reward counters and transition diagnostics start empty. The learner keeps
            its existing weights.
        """
        # Only the experimental settings change the Critical reward or overtime charge.
        if variant not in ("common", "overtime", "preservation"):
            raise ValueError("Unknown training reward")
        reward = Rewards(on_time=(24, 4, 2, 1) if critical else (12, 4, 2, 1),
                         overtime_points_per_hour=1.0 if variant == "overtime" else 0.5)
        super().__init__(learner, None, reward, shifts, training=training, epsilon=epsilon, rng=rng)
        self.variant = variant
        self.signed_td = self.bonus = self.emergency_points = 0.
        self.td_actions = defaultdict(lambda: [0, 0., 0.])
        self.previous_action = self.last_time = None
        self.intervals = []
        self.feedback = []
        self.ranges = defaultdict(lambda: [0., 0.])

    def book(self, batch, snapshot):
        """Record the reward of each committed emergency team.

        Preconditions: Each team appears once in the batch and refers to a released incident in the
            snapshot.
        Postconditions: Timely points and the team's overtime charge enter the day total and
            pending reward.
        """
        # Credit each committed team once. With strict dispatch, all committed teams finish.
        priorities = {v.incident.id: v.incident.priority for v in snapshot.incidents}
        for team in batch:
            priority = priorities[team.incident_id]
            self.emergency_points += self.rewards.points(priority) if team.on_time else 0.
            self.completed(priority, team.on_time,
                           [SimpleNamespace(responder_id=m.responder_id, departure_time=team.departure_time,
                                                    completion_time=team.completion_time)
                            for m in team.members])

    def _advance(self, options):
        """Use the buffered reward to update the previous genuine choice.

        Preconditions: Options contain feasible next feature vectors, or are empty at the end of
            the day.
        Postconditions: A stored choice gets one TD update and diagnostics. The pending reward is
            cleared.
        """
        # Normalize the accumulated reward once for the whole transition.
        if self.previous is not None:
            diff = self.learner.update(self.previous, self.pending / self.rewards.scale, options)
            self.updates += 1
            self.signed_td += diff
            action_stats = self.td_actions[self.previous_action]
            action_stats[0] += 1
            action_stats[1] += diff
            action_stats[2] = max(action_stats[2], abs(diff))
            self.absolute_td += abs(diff)
            self.max_td = max(self.max_td, abs(diff))
            if not options:
                self.terminal_td = diff
        self.pending = 0.

    def choose(self, vectors, *, now=None, attribution=None):
        """Select an allocation from the distinct feasible batches.

        Preconditions: Vectors is a nonempty action map in the learner's feature order.
        Postconditions: Return one action. Genuine choices may learn during training, while forced
            choices leave the reward buffer intact.
        """
        # A single feasible batch gives the learner no choice, so keep buffering reward.
        if len(vectors) == 1:
            return next(iter(vectors))
        previous_reward = self.pending
        if self.last_time is not None and now is not None:
            self.intervals.append(now-self.last_time)
        self.last_time = now
        self._advance(vectors)
        action, reason = self.learner.select(vectors, self.epsilon, self.rng)
        self.selections[f"{reason}_{action}"] += 1
        for vector in vectors.values():
            for i, v in enumerate(vector):
                limits = self.ranges[self.learner.feature_names[i]]
                limits[0], limits[1] = min(limits[0], v), max(limits[1], v)
        if self.training:
            self.previous = vectors[action]
            self.previous_action = action
        bonus = 0.
        if self.training and self.variant == "preservation":
            if self.learner.feature_version != "allocation-v2":
                raise ValueError("Preservation signal expects shared allocation features")
            vector = vectors[action]
            bonus = .30 * max(-1., min(1., vector[6])) + .30 * max(-1., min(1., vector[7]))
            self.bonus += bonus
            self._book(bonus)
        if len(self.feedback) < 6:
            self.feedback.append({"time": now, "chosen": action, "accumulated_reward": previous_reward,
                                  "attribution": attribution, "bonus": bonus,
                                  "q_values": {name: self.learner.value(v) for name, v in vectors.items()}})
        return action

    def diagnostics(self):
        """Assemble the allocation day's training and reward statistics.

        Preconditions: The episode has been initialized. A day without choices or updates is
            allowed.
        Postconditions: Return counters, reward components, and sampled feedback without changing
            the learner.
        """
        # Subtract net reward from the positive components to recover the overtime charge.
        return {**super().diagnostics(), "mean_signed_td": self.signed_td / max(1, self.updates),
                "feature_ranges": dict(self.ranges), "td_by_action": dict(self.td_actions),
                "emergency_points": self.emergency_points,
                "overtime_points": self.emergency_points+self.bonus-self.total,
                "preservation_points": self.bonus, "feedback_sample": self.feedback,
                "mean_transition_seconds": sum(self.intervals)/len(self.intervals) if self.intervals else None}
