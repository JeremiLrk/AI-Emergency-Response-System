"""Decision-time features, rewards and the linear dispatch policy."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum, isfinite

from ...allocation import PRIORITY_ORDER
from .allocator import ACTIONS

DAY_SECONDS = 43_200
URGENT_SECONDS = 600
RECOVERY_SECONDS = 1800
QUEUE_SCALE = 20
OCCUPATION_SCALE = 900
FEATURE_VERSION = 1
FEATURE_SCALES = {"day_seconds": DAY_SECONDS, "urgent_seconds": URGENT_SECONDS,
                  "recovery_seconds": RECOVERY_SECONDS, "queue_count": QUEUE_SCALE,
                  "occupation_seconds_per_responder": OCCUPATION_SCALE}

STATE_FEATURES = (
    "bias", "day_progress", "after_releases",
    *(f"open_{p}" for p in PRIORITY_ORDER),
    *(f"overdue_{p}" for p in PRIORITY_ORDER),
    "critical_or_high_due_soon", "on_duty_fraction", "dispatchable_fraction",
    "anchor_zero_providers", "anchor_one_provider", "anchor_urgent_skill_delay",
)
ACTION_FEATURES = (
    *(f"extra_{p}" for p in PRIORITY_ORDER),
    "extra_already_overdue", "extra_responder_fraction", "extra_responder_seconds",
    "after_free_fraction", "lost_last_provider", "after_urgent_skill_delay",
)
FEATURE_NAMES = tuple(f"{a}/{x}" for a in ACTIONS for x in STATE_FEATURES) + ACTION_FEATURES


@dataclass(frozen=True)
class RewardTable:
    """Episode points per completed incident, ordered Critical through Low."""

    on_time: tuple[float, ...] = (12, 4, 2, 1)
    late: tuple[float, ...] = (2, 1, .5, .25)

    def __post_init__(self):
        """Validate and freeze the timely and late reward vectors.

        Preconditions: Each vector supplies four finite nonnegative numbers in priority order.
        Postconditions: Both vectors are stored as tuples. Invalid inputs raise ValueError.
        """
        # Validate the two vectors independently so each uses all four priorities.
        for field in ("on_time", "late"):
            values = tuple(getattr(self, field))
            if len(values) != len(PRIORITY_ORDER) or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v < 0
                for v in values
            ):
                raise ValueError(f"{field} needs four finite nonnegative priority weights")
            object.__setattr__(self, field, values)

    @property
    def scale(self):
        """Return the reward normalization denominator.

        Preconditions: The reward table has passed validation.
        Postconditions: Return the largest configured reward with a lower bound of one.
        """
        # The lower bound also supports an all-zero reward table.
        return max(1.0, *self.on_time, *self.late)

    def points(self, priority, on_time):
        """Look up the reward for one completed incident.

        Preconditions: Priority is supported and on_time is its deadline verdict.
        Postconditions: Return the configured timely or late points for that priority.
        """
        # The deadline verdict selects which vector supplies the points.
        weights = self.on_time if on_time else self.late
        return weights[PRIORITY_ORDER.index(priority)]

    def score(self, statistics):
        """Calculate the unscaled reward from aggregate incident outcomes.

        Preconditions: The statistics provide timely and late counts for supported priorities.
        Postconditions: Return the total points for completed incidents without changing the
            statistics.
        """
        # Unhandled incidents have no term in the sum.
        return fsum(weights[PRIORITY_ORDER.index(priority)] * count
                    for priority, outcomes in statistics.priority_outcomes.items()
                    for weights, count in ((self.on_time, outcomes.on_time), (self.late, outcomes.late)))


class CompletionRewards:
    """One buffer for rewards occurring between consecutive decisions."""

    def __init__(self, table):
        """Start a completion reward buffer for a new episode.

        Preconditions: Supply a validated reward table.
        Postconditions: The episode total and pending reward both start at zero.
        """
        # Keep separate totals for the whole episode and the current transition.
        self.table = table
        self.total = 0.0
        self.pending = 0.0

    def completed(self, priority, on_time):
        """Record one incident completion in the reward buffer.

        Preconditions: The caller supplies a supported priority and reports each completion once.
        Postconditions: Both reward totals increase by the points for the completion.
        """
        # Use the full incident deadline verdict to select the reward.
        reward = self.table.points(priority, on_time)
        self.total += reward
        self.pending += reward

    def take(self):
        """Read and clear the pending normalized reward.

        Preconditions: The configured reward scale is positive.
        Postconditions: Return the scaled pending points and reset the pending buffer. The episode
            total stays available.
        """
        # Normalize at the transition boundary so every completion is credited once.
        reward = self.pending / self.table.scale
        self.pending = 0.0
        return reward


class DispatchFeatures:
    """Encode proposed batches using only a snapshot and the public roster."""

    def __init__(self, shifts):
        """Prepare the public duty schedule for feature calculation.

        Preconditions: Shifts is absent for the unrostered case or contains responder duty
            intervals.
        Postconditions: The encoder stores intervals by responder in start-time order.
        """
        # Sort duty intervals so the recovery calculation can find the earliest valid shift.
        self.shifts = None if shifts is None else defaultdict(list)
        if self.shifts is not None:
            for shift in sorted(shifts, key=lambda item: (item.responder_id, item.start)):
                self.shifts[shift.responder_id].append(shift)

    def _duty_delay(self, responder, now, planned_ready):
        """Estimate when the responder can next start another assignment.

        Preconditions: Times share the same simulation clock and planned_ready reflects the
            proposed commitment.
        Postconditions: Return the delay to a possible on-duty start, or the recovery fallback if
            none is scheduled.
        """
        # The earliest new start must respect both current and proposed work.
        ready = max(now, responder.available_at, planned_ready)
        if self.shifts is None:
            return ready - now
        for shift in self.shifts.get(responder.id, ()):
            start = max(ready, shift.start)
            if start < shift.end:
                return start - now
        return RECOVERY_SECONDS

    def _capacity(self, snapshot, batch, skills):
        """Summarize available skills and their recovery after a proposed batch.

        Preconditions: The batch contains valid teams visible in this snapshot and skills names the
            capabilities to monitor.
        Postconditions: Return the free-responder count, provider counts, and normalized recovery
            delay.
        """
        # Responders assigned by the proposal are excluded from immediately free supply.
        ready = {member.responder_id: team.completion_time
                 for team in batch for member in team.members}
        free = [r for r in snapshot.responders if r.id not in ready and r.can_dispatch]
        providers = Counter(skill for r in free for skill in r.capabilities)
        delays = {skill: RECOVERY_SECONDS for skill in skills}
        for responder in snapshot.responders:
            delay = self._duty_delay(responder, snapshot.time, ready.get(responder.id, snapshot.time))
            for skill in responder.capabilities & skills:
                delays[skill] = min(delays[skill], delay)
        recovery = fsum(delays.values()) / (max(1, len(skills)) * RECOVERY_SECONDS)
        return len(free), providers, recovery

    def encode(self, snapshot, options):
        """Build one feature vector for each feasible late-admission action.

        Preconditions: The snapshot is current and each option extends the same preserve anchor.
        Postconditions: Return vectors in checkpoint feature order without changing the snapshot or
            options.
        """
        # Only count pending incidents that have already been released.
        now = snapshot.time
        pending = {view.incident.id: view.incident for view in snapshot.incidents
                   if view.status == "pending" and view.incident.timestamp <= now}
        roster_skills = frozenset().union(*(responder.capabilities for responder in snapshot.responders))
        roster_size = max(1, len(snapshot.responders))
        skill_count = max(1, len(roster_skills))
        anchor = options["preserve"]
        covered = {team.incident_id for team in anchor}
        urgent = [i for i in pending.values() if i.id not in covered
                  and i.priority in ("Critical", "High") and i.deadline >= now]
        demand = frozenset().union(*(i.required_capabilities for i in urgent)) or roster_skills
        open_counts = Counter(i.priority for i in pending.values() if i.deadline >= now)
        overdue_counts = Counter(i.priority for i in pending.values() if i.deadline < now)
        anchor_free, reserve, anchor_delay = self._capacity(snapshot, anchor, demand)

        def count(value):
            """Scale a queue count into the feature range.

            Preconditions: Value is a nonnegative incident count.
            Postconditions: Return the count divided by the queue scale, capped at one.
            """
            # Large queues saturate at the same upper bound.
            return min(value / QUEUE_SCALE, 1.0)

        state = (
            1.0, min(now / DAY_SECONDS, 1.0), float(now > DAY_SECONDS),
            *(count(open_counts[p]) for p in PRIORITY_ORDER),
            *(count(overdue_counts[p]) for p in PRIORITY_ORDER),
            count(sum(i.deadline - now <= URGENT_SECONDS for i in urgent)),
            sum(r.on_duty for r in snapshot.responders) / roster_size,
            sum(r.can_dispatch for r in snapshot.responders) / roster_size,
            sum(reserve[s] == 0 for s in roster_skills) / skill_count,
            sum(reserve[s] == 1 for s in roster_skills) / skill_count,
            anchor_delay,
        )
        zeros = (0.0,) * len(state)
        encoded = {}
        for action, batch in options.items():
            extra = batch[len(anchor):]
            if action == "preserve":
                free, after, recovery = anchor_free, reserve, anchor_delay
            else:
                free, after, recovery = self._capacity(snapshot, batch, demand)
            late_counts = Counter(pending[t.incident_id].priority for t in extra)
            occupied = sum(len(t.members) for t in extra)
            seconds = fsum(len(t.members) * t.occupation_time for t in extra)
            action_values = (
                *(count(late_counts[p]) for p in PRIORITY_ORDER),
                count(sum(pending[t.incident_id].deadline < now for t in extra)),
                occupied / roster_size, min(seconds / (roster_size * OCCUPATION_SCALE), 1.0),
                free / roster_size,
                sum(reserve[s] > 0 and after[s] == 0 for s in roster_skills) / skill_count,
                recovery,
            )
            state_by_action = tuple(value for label in ACTIONS for value in (state if label == action else zeros))
            encoded[action] = state_by_action + action_values
        return encoded


class LinearQ:
    """One-step semi-gradient Q-learning for the undiscounted finite day."""

    def __init__(self, *, alpha=.01, weights=None):
        """Initialize the historical late-admission linear learner.

        Preconditions: Alpha is finite and positive. Supplied weights are finite and match
            FEATURE_NAMES.
        Postconditions: The learner stores alpha and either the checkpoint weights or a zero
            vector.
        """
        # Keep the historic feature order when loading saved weights.
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not isfinite(alpha) or alpha <= 0:
            raise ValueError("Alpha must be finite and positive")
        self.alpha = alpha
        self.weights = (0.0,) * len(FEATURE_NAMES) if weights is None else tuple(weights)
        if len(self.weights) != len(FEATURE_NAMES) or not all(isfinite(w) for w in self.weights):
            raise ValueError("Weights must match the feature layout and be finite")

    def value(self, features):
        """Calculate the weighted value of one action vector.

        Preconditions: Features match the ordered weight vector.
        Postconditions: Return the Q-value without changing weights.
        """
        # Strict pairing detects a feature dimension mismatch.
        return fsum(weight * feature for weight, feature in zip(self.weights, features, strict=True))

    def select(self, options, epsilon, rng):
        """Return the action chosen under ordered epsilon-greedy selection.

        Preconditions: Options includes a feasible action and exploration has an RNG if needed.
        Postconditions: Return the selected action without changing weights.
        """
        # This caller needs the action only, so discard the selection reason.
        return self.select_with_reason(options, epsilon, rng)[0]

    def select_with_reason(self, options, epsilon, rng, *, random_ties=False):
        """Select an action and label how it was chosen.

        Preconditions: Options includes a recognized feasible action. Random exploration or tie-
            breaking requires an RNG.
        Postconditions: Return a feasible action and selection label without updating weights.
        """
        # A forced action is returned before drawing any exploration randomness.
        actions = tuple(action for action in ACTIONS if action in options)
        if len(actions) == 1:
            return actions[0], "forced"
        if epsilon and rng.random() < epsilon:
            return rng.choice(actions), "explore"
        scores = {a: self.value(options[a]) for a in actions}
        best = max(scores.values())
        tied = tuple(a for a in actions if scores[a] == best)
        if len(tied) == 1:
            return tied[0], "greedy"
        return (rng.choice(tied) if random_ties else tied[0]), "greedy_tie"

    def update(self, features, reward, next_options):
        """Apply one undiscounted approximate Q-learning update.

        Preconditions: Features use the checkpoint layout, reward is normalized, and next options
            are feasible.
        Postconditions: Store the finite updated weights and return the signed error.
        """
        # At termination, the empty option map gives the future estimate of zero.
        estimate = max((self.value(candidate) for candidate in next_options.values()), default=0.0)
        error = reward + estimate - self.value(features)
        step = self.alpha * error
        weights = tuple(w + step * f for w, f in zip(self.weights, features, strict=True))
        if not isfinite(error) or not all(isfinite(w) for w in weights):
            raise ArithmeticError("Non-finite Q-learning update")
        self.weights = weights
        return error


class LearningEpisode:
    """Connect completion notifications to the next dispatch decision or terminal."""

    def __init__(self, learner, shifts, rewards, rng, *, training=False, epsilon=0.0,
                 random_ties=False, trace=None):
        """Set up one episode with its encoder, reward buffer, and diagnostics.

        Preconditions: Epsilon is between zero and one. Frozen evaluation uses zero epsilon and
            ordered ties.
        Postconditions: The episode starts with no previous action or pending reward. Existing
            weights are retained.
        """
        # Store each episode's reward and action state separately from the learner weights.
        if not 0 <= epsilon <= 1 or (not training and (epsilon or random_ties)):
            raise ValueError("Frozen evaluation requires zero exploration and ordered ties")
        self.learner = learner
        self.encoder = DispatchFeatures(shifts)
        self.rewards = CompletionRewards(rewards)
        self.rng = rng
        self.training = training
        self.epsilon = epsilon
        self.random_ties = random_ties
        self.trace = trace
        self.previous = None
        self.done = False
        self.actions = Counter()
        self.availability = Counter()
        self.selection_modes = defaultdict(Counter)
        self.updates = 0
        self.absolute_td_sum = 0.0
        self.max_absolute_td = 0.0
        self.max_nonterminal_td = 0.0
        self.terminal_td = None
        self.peak_td = None

    def _advance(self, next_options):
        """Consume buffered rewards and update the previous training choice.

        Preconditions: Next options are feasible or empty after the last event has been processed.
        Postconditions: Clear pending reward, and update the stored choice and TD diagnostics when
            a choice exists.
        """
        # Consume the reward even if no earlier training action can receive it.
        reward = self.rewards.take()
        if self.previous is not None:
            features, estimate, action, time = self.previous
            delta = self.learner.update(features, reward, next_options)
            error = abs(delta)
            self.updates += 1
            self.absolute_td_sum += error
            if next_options:
                self.max_nonterminal_td = max(self.max_nonterminal_td, error)
            else:
                self.terminal_td = delta
            if self.peak_td is None or error > self.max_absolute_td:
                self.max_absolute_td = error
                self.peak_td = {"time": time, "action": action, "q": estimate,
                                "target": estimate + delta, "reward": reward, "terminal": not next_options}

    def choose(self, snapshot, options):
        """Encode the current options and choose a feasible dispatch action.

        Preconditions: The episode is active and the options extend the preserve anchor.
        Postconditions: Return the chosen action and record decision diagnostics. Only training
            stores a vector for later learning.
        """
        # Advance the previous transition before evaluating the current choices.
        if self.done:
            raise RuntimeError("Decision after episode termination")
        features = self.encoder.encode(snapshot, options)
        self._advance(features)
        action, reason = self.learner.select_with_reason(features, self.epsilon, self.rng,
                                                         random_ties=self.random_ties)
        if self.training:
            vector = features[action]
            self.previous = (vector, self.learner.value(vector), action, snapshot.time)
        self.actions[action] += 1
        self.availability[len(features)] += 1
        self.selection_modes[reason][action] += 1
        if self.trace is not None:
            self.trace(features, action)
        return action

    def completed(self, priority, on_time):
        """Send one completion verdict to the episode's reward buffer.

        Preconditions: The simulator reports one full-team completion with a supported priority.
        Postconditions: The corresponding points are available for the next learning transition.
        """
        # Only completion notifications earn points in this episode.
        self.rewards.completed(priority, on_time)

    def finish(self):
        """Close the episode and flush rewards after the final decision.

        Preconditions: The episode has not already finished and all completion rewards have
            arrived.
        Postconditions: Finish the terminal transition, clear the previous choice, and mark the
            episode done.
        """
        # An empty option map prevents bootstrapping beyond the end of the day.
        if self.done:
            raise RuntimeError("Episode already terminated")
        self._advance({})
        self.previous = None
        self.done = True
