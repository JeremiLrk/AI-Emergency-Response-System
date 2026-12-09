"""Launch relocation with the shared environment check and checkout lock."""
import os
from pathlib import Path
import sys

from emergency_response.project_paths import PART2_RESULTS, PROJECT_ROOT
from experiments.late_admission.launcher import main

if __name__ == "__main__":
    try:
        environment = Path(os.getenv("RL_RELOCATION_VENV", PROJECT_ROOT / ".venv-relocation"))
        sys.exit(main(sys.argv[1:], workflow="experiments.relocation.workflow",
                      output=PART2_RESULTS / "relocation", environment=environment))
    except (OSError, RuntimeError) as error:
        sys.exit(f"Relocation launcher: {error}")
