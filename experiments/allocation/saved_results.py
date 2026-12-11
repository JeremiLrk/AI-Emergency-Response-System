"""Read the published allocation comparisons for the terminal and offline guide."""

import csv

from emergency_response.project_paths import PART2_RESULTS

POLICIES = {
    "strict": "Strict CSP",
    "scarce": "Fixed scarcity",
    "spatial": "Fixed spatial",
    "learned-shared-common-12": "RL",
    "original-rl": "Original RL",
}
COUNTS = ("critical_on_time", "high_on_time", "on_time")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def allocation_summary(study):
    """Return pooled rows while keeping archived cohorts and workloads separate."""
    path = PART2_RESULTS / "allocation" / study / "summary.csv"
    rows = [row for row in read_rows(path) if row["seed"] == "all"]
    if study == "robustness":
        rows = [row for row in rows if row["phase"] == "confirmation"]
    return path, rows


def comparison_rows(rows):
    for row in rows:
        yield (POLICIES.get(row["policy"], row["policy"]),
               *(str(int(float(row[field]))) for field in COUNTS),
               f'{float(row["overtime_seconds"]) / 3600:.2f}')


def print_comparison(rows):
    table = [("Approach", "Critical", "High", "Total", "Overtime (h)"), *comparison_rows(rows)]
    widths = [max(map(len, column)) for column in zip(*table)]
    for label, *values in table:
        print(f"{label:<{widths[0]}}  " + "  ".join(
            value.rjust(width) for value, width in zip(values, widths[1:])))


def strict_differences(rows, policy):
    """Report signed count differences and relative overtime change per matched cohort."""
    strict = {(row["cohort"], float(row["workload"])): row for row in rows if row["policy"] == "strict"}
    for row in sorted(rows, key=lambda row: (row["cohort"], float(row["workload"]))):
        if row["policy"] != policy:
            continue
        baseline = strict[row["cohort"], float(row["workload"])]
        overtime = float(baseline["overtime_seconds"])
        change = (float(row["overtime_seconds"]) - overtime) * 100 / overtime if overtime else None
        yield_row = [row["cohort"], f'{float(row["workload"]):.2f}',
                     *(f'{int(float(row[key]) - float(baseline[key])):+d}' for key in COUNTS),
                     f"{change:+.2f}%" if change is not None else ""]
        yield yield_row
