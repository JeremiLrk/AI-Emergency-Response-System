"""Launch allocation experiments with the shared environment and checkout lock."""
import sys

from emergency_response.project_paths import PART2_RESULTS
from experiments.late_admission.launcher import main

if __name__ == "__main__":
    if "--dry-run" in sys.argv[1:]:
        if "--generalization" in sys.argv[1:]:
            print("Allocation generalization: 64 normal and 48 shifted-load days, plus 8 previously evaluated seed-73 days reported separately. Four frozen policies; no training.")
        elif "--robustness" in sys.argv[1:]:
            print("Allocation robustness: controlled 96-day training runs, 32 development days and 112 fresh confirmation days.")
        elif "--final-study" in sys.argv[1:]:
            print("Final allocation study: 96-day learning curve, 48-day variants, 16 selection and 16 confirmation days.")
        else:
            print("Allocation study: eight archived audit days, twelve training days, separate development comparisons.")
        if "--generalization" not in sys.argv[1:]:
            print("Separate reserved-cohort replay requires an explicit --held-out study directory.")
        sys.exit(0)
    if "--robustness" in sys.argv[1:]:
        args = [arg for arg in sys.argv[1:] if arg != "--robustness"]
        sys.exit(main(["allocation-robustness", *args], workflow="experiments.allocation.robustness",
                      output=PART2_RESULTS/"allocation"))
    if "--generalization" in sys.argv[1:]:
        args = [arg for arg in sys.argv[1:] if arg != "--generalization"]
        sys.exit(main(["allocation-generalization", *args], workflow="experiments.allocation.generalization",
                      output=PART2_RESULTS/"allocation"))
    if "--final-study" in sys.argv[1:]:
        args = [arg for arg in sys.argv[1:] if arg != "--final-study"]
        sys.exit(main(["allocation-final", *args], workflow="experiments.allocation.final_study",
                      output=PART2_RESULTS/"allocation"))
    sys.exit(main(["allocation", *sys.argv[1:]], workflow="experiments.allocation.study",
                  output=PART2_RESULTS/"allocation"))
