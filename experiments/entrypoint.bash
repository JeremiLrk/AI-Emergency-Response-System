# Shared launcher. Source from an experiment entry point.
set -euo pipefail

launch_experiment() {
  local experiment=$1 arg
  shift
  local root
  root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
  local args=("$@")
  # Resolve an explicit model relative to the caller's directory.
  local i
  for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[i]}" == --model && $((i+1)) -lt ${#args[@]} ]]; then
      args[i+1]="$(realpath -m -- "${args[i+1]}")"
    elif [[ "${args[i]}" == --model=* ]]; then
      args[i]="--model=$(realpath -m -- "${args[i]#--model=}")"
    fi
  done
  cd "$root"
  local bootstrap="${RL_PYTHON:-python3}"
  for arg in "${args[@]}"; do
    if [[ "$arg" == --dry-run || "$arg" == --help || "$arg" == -h ]]; then
      exec "$bootstrap" -B experiments/workflow.py "$experiment" "${args[@]}"
    fi
  done

  local work='Part 2/results/experiments'
  mkdir -p "$work"
  exec 9>"$work/.workflow.lock"
  flock -n 9 || { echo 'An experiment workflow is already running in this checkout.' >&2; exit 1; }
  local log_root="$work"
  if [[ "$experiment" != all ]]; then
    log_root="$work/$(basename -- "$0" .sh)"
  fi
  for arg in "${args[@]}"; do
    if [[ "$arg" == --reproduce ]]; then log_root="$work"; fi
  done
  mkdir -p "$log_root/details/logs"
  local log="$log_root/details/logs/entry-${experiment}-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
  local python='.venv/bin/python' want
  want="$(sed -n 's/^ortools==//p' requirements.txt)"
  {
    echo "Workflow log  $log"
    [[ -x "$python" ]] || "$bootstrap" -m venv .venv || exit
    if ! "$python" -c 'import sys; from importlib.metadata import version; from ortools.sat.python import cp_model; sys.exit(version("ortools") != sys.argv[1])' "$want"; then
      "$python" -m pip install -r requirements.txt || exit
    fi
    "$python" -u -B experiments/workflow.py "$experiment" "${args[@]}"
  } 2>&1 | tee "$log"
}
