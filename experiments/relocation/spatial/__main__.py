"""Run spatial experiments through the shared environment and checkout lock."""
import sys

from emergency_response.project_paths import PART2_RESULTS
from experiments.late_admission.launcher import main

if __name__ == "__main__":
    number, *args = sys.argv[1:] or ["7"]
    if number not in ("7", "8", "9a"):
        sys.exit("Choose spatial experiment 7, 8 or 9a.")
    if "--dry-run" in args:
        if number == "7":
            print("Experiment 7 uses 16 historical, 12 selection and 12 confirmation days.")
            name = "experiment7_spatial_demand_analysis"
        elif number == "8":
            print("Experiment 8 compares four policies on eight new development days after Experiment 7 review.")
            name = "experiment8_spatial_heuristic"
        else:
            print("Experiment 9A audits eight existing Experiment 8 development days.")
            name = "experiment9_bottleneck_analysis"
        print(f"Main CSV: Part 2/results/relocation/summaries/{name}.csv")
        sys.exit(0)
    if any(arg in ("--help", "-h") for arg in args):
        if number == "9a":
            print("Experiment 9A options: --dry-run, --workers N, --days 1–8, --reproduce.")
            sys.exit(0)
        print("Experiment 7 options: --dry-run, --reproduce, --skip-audit." if number == "7" else
              "Experiment 8 options: --dry-run, --approve-comparison, --workers N, --reproduce.")
        sys.exit(0)
    if number == "8" and "--approve-comparison" not in args:
        sys.exit("Review Experiment 7, then pass --approve-comparison to run Experiment 8.")
    workflow = {"7": "workflow", "8": "heuristic_workflow", "9a": "bottlenecks"}[number]
    sys.exit(main([number, *args], workflow=f"experiments.relocation.spatial.{workflow}",
                  output=PART2_RESULTS / "relocation"))
