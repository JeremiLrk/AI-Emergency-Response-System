#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec "${RL_PYTHON:-$(command -v python3 || command -v python)}" -B -m experiments.relocation.launcher 2 "$@"
