# Shared launcher. Source from an experiment entry point.
set -euo pipefail

launch_experiment() {
  local experiment=$1
  shift
  local root bootstrap i
  root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
  local args=("$@")
  # Resolve model arguments from the caller's working directory before cd.
  for ((i=0; i<${#args[@]}; i++)); do
    if [[ "${args[i]}" == --model && $((i+1)) -lt ${#args[@]} ]]; then
      args[i+1]="$(realpath -m -- "${args[i+1]}")"
    elif [[ "${args[i]}" == --model=* ]]; then
      args[i]="--model=$(realpath -m -- "${args[i]#--model=}")"
    fi
  done
  bootstrap="${RL_PYTHON:-}"
  if [[ -z "$bootstrap" ]]; then
    bootstrap="$(command -v python3 || command -v python)"
  fi
  cd "$root"
  exec "$bootstrap" -B -m experiments.late_admission.launcher "$experiment" "${args[@]}"
}
