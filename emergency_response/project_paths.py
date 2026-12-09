"""Repository locations for both assignments' inputs and outputs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PART1_ROOT = PROJECT_ROOT / "Part 1"
PART1_SCENARIOS = PART1_ROOT / "Scenarios"
PART1_RESULTS = PART1_ROOT / "results"
PART2_ROOT = PROJECT_ROOT / "Part 2"
PART2_GENERATOR = PART2_ROOT / "Generator" / "incident_generator.py"
PART2_GENERATED = PART2_ROOT / "Generated"
PART2_RESULTS = PART2_ROOT / "results"


def portable_path(path):
    """Use repository-relative paths for artifacts stored with the project."""
    path = Path(path).resolve()
    return path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else path.as_posix()
