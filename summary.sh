python - <<'PY'
import csv
from pathlib import Path

directory = Path("Part 2/results/rl-lab")

runs = {
    "d32-r2-s31-e.50-.05",
    "reward-critical24",
    "reward-critical36",
}

with (directory / "summary.csv").open() as file:
    reader = csv.DictReader(file)
    columns = reader.fieldnames
    rows = [row for row in reader if row["run"] in runs]

with (directory / "experiment4_rewards.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

print(f"Experiment 4: {len(rows)} rows saved")
PY