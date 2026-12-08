#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/entrypoint.bash"
launch_experiment all "$@"
