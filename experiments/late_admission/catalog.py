"""The recorded configurations for Assignment 2."""
from dataclasses import dataclass
from emergency_response.project_paths import PART2_GENERATED as GENERATED, PART2_RESULTS, PART2_ROOT as PART
from emergency_response.project_paths import PROJECT_ROOT as ROOT

OUTPUT = PART2_RESULTS / "late_admission"
MAIN = GENERATED / "RL-Lab-137"
PRIORITIES = ("Critical", "High", "Medium", "Low")
REWARDS = {"original": {"on_time": [12, 4, 2, 1], "late": [2, 1, .5, .25]}}
for critical in (24, 36):
    REWARDS[f"critical{critical}"] = {**REWARDS["original"], "on_time": [critical, 4, 2, 1]}

NAMES = {
    1: "training_data", 2: "exploration", 3: "learning_rate", 4: "rewards",
    5: "learner_seeds", 6: "policy_comparison", 7: "generalization", 8: "final_evaluation",
}


@dataclass(frozen=True)
class Fit:
    run: str
    days: int = 32
    rounds: int = 2
    seed: int = 31
    alpha: float = .003
    start: float = .50
    end: float = .05
    reward: str = "original"


CONTROL = Fit("d32-r2-s31-e.35-.35", start=.35, end=.35)
EXPLORATION = Fit("d32-r2-s31-e.50-.05")
CRITICAL36 = Fit("reward-critical36", reward="critical36")
SEED_FITS = (CRITICAL36, Fit("reward-critical36-s57", seed=57, reward="critical36"),
             Fit("reward-critical36-s83", seed=83, reward="critical36"))
MATRIX = {
    1: (Fit("d16-r4-s31-e.35-.35", days=16, rounds=4, start=.35, end=.35),
        CONTROL,
        Fit("d64-r1-s31-e.35-.35", days=64, rounds=1, start=.35, end=.35),
        Fit("d96-r1-s31-e.35-.35", days=96, rounds=1, start=.35, end=.35)),
    2: (CONTROL, Fit("d32-r2-s31-e.35-.10", start=.35, end=.10),
        EXPLORATION, Fit("d32-r2-s31-e.55-.15", start=.55, end=.15)),
    3: (EXPLORATION, Fit("alpha.001-d32-r2-s31", alpha=.001),
        Fit("alpha.0005-d32-r2-s31", alpha=.0005)),
    4: (EXPLORATION, Fit("reward-critical24", reward="critical24"), CRITICAL36),
    5: SEED_FITS,
}


def experiment_name(number):
    return f"experiment{number}_{NAMES[number]}"
