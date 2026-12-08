#!/usr/bin/env bash
# Assignment 2: reproducible RL experiments in GitHub Codespaces.
# Run from anywhere inside the repository: bash /path/to/run_rl_experiments.sh help
# No held-out evaluation is generated or used by this script.
set -euo pipefail

# Work from the repository root, even if the terminal is in a subdirectory.
cd "$(git rev-parse --show-toplevel)"
DATA='Part 2/Generated/RL-Lab-137'
RESULTS='Part 2/results/rl-lab'
PY='.venv/bin/python'
EXPERIMENT_JOBS=${RL_EXPERIMENT_JOBS:-1}
VALIDATION_WORKERS=${RL_VALIDATION_WORKERS:-1}

# Fixed settings: same generated world, learning rate, and optional CP-SAT budget.
# --generator-seed records provenance; --seed controls learner randomness.
# --optional-work is deterministic solver work, NOT seconds.
COMMON=(--days "$DATA" --generator-seed 137 --alpha .003 --optional-work .03 --optional-initial-q 0)
if [[ -n ${RL_VALIDATION_CACHE:-} ]]; then COMMON+=(--validation-cache "$RL_VALIDATION_CACHE"); fi

usage() {
  cat <<'HELP'
Usage: bash run_rl_experiments.sh COMMAND [arguments]
  setup                         Create virtual environment; install pinned dependencies
  generate                      Generate 96 training + 4 validation days (seed 137)
  data [learner_seed]           A/B/C/D: compare training days and repetition (default 31)
  exploration DAYS ROUNDS [seed] Compare four exploration schedules for chosen data size
  train DAYS ROUNDS SEED START END  Run one custom training configuration
  summary                       Print results for all completed training runs; export CSV
  evaluate RUN_NAME [primary|reward|last]  Frozen validation vs matched fixed controls
  generalize RUN_NAME [primary|reward|last] Validate on new generator seeds 42 and 101
  help                          Show this menu

Set RL_EXPERIMENT_JOBS to run independent data/exploration experiments concurrently.
Set RL_VALIDATION_WORKERS for parallel frozen validation within a run. Both default to 1.
On a four-core Codespace, use 4 experiment jobs with 1 validation worker, or vice versa.
Set RL_VALIDATION_CACHE to a new cache directory to reuse matching preserve baselines.

Recommended: setup -> generate -> data 31 -> summary -> exploration DAYS ROUNDS 31
Then repeat promising configurations with learner seeds 57 and 83.
Do not choose a model merely because one seed was lucky. Inspect Critical timeliness.
HELP
}

require_python() {
  [[ -x "$PY" ]] || { echo 'Run setup first.' >&2; exit 1; }
  [[ -f train_dispatch.py ]] || { echo 'Missing train_dispatch.py; check your Git branch.' >&2; exit 1; }
  [[ "$EXPERIMENT_JOBS" =~ ^[1-9][0-9]*$ && "$VALIDATION_WORKERS" =~ ^[1-9][0-9]*$ ]] || {
    echo 'RL_EXPERIMENT_JOBS and RL_VALIDATION_WORKERS must be positive integers.' >&2; exit 1;
  }
  local cpus
  cpus=$(getconf _NPROCESSORS_ONLN)
  if command -v nproc >/dev/null; then cpus=$(nproc); fi
  (( EXPERIMENT_JOBS * VALIDATION_WORKERS <= cpus )) || {
    echo "The requested experiment jobs × validation workers exceeds $cpus available CPUs." >&2; exit 1;
  }
}

# Generate each dataset only once. Never overwrite an existing dataset of unknown origin.
generate_pool() {
  local seed=$1 training=$2 validation=$3 dest=$4
  local marker="$dest/.rl-lab-provenance"
  local expected="seed=$seed training=$training validation=$validation demand_scale=1.0"
  if [[ -e "$dest" ]]; then
    [[ -f "$marker" && "$(cat "$marker")" == "$expected" ]] || {
      echo "Refusing to reuse unverified dataset: $dest" >&2; exit 1;
    }
  else
    "$PY" -B 'Part 2/Generator/incident_generator.py' --seed "$seed" \
      --training "$training" --validation "$validation" --output "$dest"
    printf '%s\n' "$expected" > "$marker"
  fi
  # Confirm manifest counts and scenario directories; no evaluation rows allowed.
  "$PY" - "$dest" "$training" "$validation" <<'PY'
import csv, sys
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1])
with (root/'splits.csv').open(newline='', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
assert Counter(r['split'] for r in rows) == Counter({'training': int(sys.argv[2]), 'validation': int(sys.argv[3])}), 'Unexpected split counts'
assert len({r['scenario'] for r in rows}) == len(rows), 'Duplicate scenarios'
assert all((root/r['scenario']/'incidents.csv').is_file() for r in rows), 'Missing incident data'
print(f'Validated manifest: {root}')
PY
}

# One episode = one simulated day. One training round = one pass over selected days.
# Every invocation starts with fresh weights; it does not resume a previous model.
# Epsilon is the probability of random exploration at a genuine choice, scheduled per day.
# All runs share the same validation split; training only uses the requested training prefix.
train_one() {
  local days=$1 rounds=$2 seed=$3 start=$4 end=$5
  local name="d${days}-r${rounds}-s${seed}-e${start}-${end}"
  local out="$RESULTS/$name"
  mkdir -p "$RESULTS/logs"
  if [[ -f "$out/training.json" && -f "$out/model.json" && -f "$out/reward_best_model.json" ]]; then
    echo "Skipping completed run: $name"; return
  fi
  [[ ! -e "$out" ]] || { echo "Incomplete output exists: $out. Rename it before retrying." >&2; exit 1; }
  echo "=== Training $name ==="
  # tee shows progress and saves it; pipefail ensures trainer errors stop the script.
  "$PY" -B train_dispatch.py train "${COMMON[@]}" \
    --seed "$seed" --training-days "$days" --rounds "$rounds" \
    --epsilon-start "$start" --epsilon-end "$end" --workers "$VALIDATION_WORKERS" --output "$out" \
    2>&1 | tee "$RESULTS/logs/$name.log"
}

train_group() {
  local days rounds seed start end pid failed=0
  local -a pids=()
  while (( $# )); do
    days=$1 rounds=$2 seed=$3 start=$4 end=$5
    shift 5
    if (( EXPERIMENT_JOBS == 1 )); then
      train_one "$days" "$rounds" "$seed" "$start" "$end"
    else
      train_one "$days" "$rounds" "$seed" "$start" "$end" &
      pids+=("$!")
      if (( ${#pids[@]} == EXPERIMENT_JOBS )); then
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        pids=()
      fi
    fi
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  return "$failed"
}

# Evaluate the selected checkpoint, reward-best checkpoint, or last-round weights.
# No learning or exploration happens; the trainer also replays plans independently.
# The explicit validation split is essential: the evaluator defaults to held-out evaluation.
select_model() {
  local run=$1 kind=$2
  case "$kind" in
    primary) MODEL="$run/model.json" ;;
    reward) MODEL="$run/reward_best_model.json" ;;
    last)
      MODEL="$run/last_round_model.json"
      "$PY" - "$run/model.json" "$MODEL" <<'PY'
import json, sys
from pathlib import Path
m=json.loads(Path(sys.argv[1]).read_text())
m['weights']=m['last_weights']; m['best_round']=m['rounds']
m['checkpoint_rule']='Last training round (not selected by validation)'
Path(sys.argv[2]).write_text(json.dumps(m, indent=2)+'\n')
PY
      ;;
    *) echo 'Choose primary, reward or last.' >&2; exit 1 ;;
  esac
  [[ -f "$MODEL" ]] || { echo "Missing model: $MODEL" >&2; exit 1; }
}

summary() {
  # Read real JSON fields from train_dispatch.py. Report each round and both selected checkpoints.
  # Compare final rounds at equal episode budgets: more rounds give more checkpoint-selection chances.
  "$PY" - "$RESULTS" <<'PY'
import csv, json, sys
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1]); rows=[]
for path in sorted(root.glob('*/training.json')):
    data=json.loads(path.read_text()); m=json.loads((path.parent/'model.json').read_text())
    reward_model=json.loads((path.parent/'reward_best_model.json').read_text())
    base=data['preserve_validation']; history=data['history']
    def totals(days):
        a=Counter()
        for d in days: a.update(d.get('actions', {}))
        result=dict(reward=sum(d['reward'] for d in days),
                    critical=sum(d['priority']['Critical']['on_time'] for d in days),
                    on_time=sum(d['on_time'] for d in days), late=sum(d['late'] for d in days),
                    unhandled=sum(d['unhandled'] for d in days),
                    optional=a['accept_one']+a['accept'])
        for p in ('Critical','High','Medium','Low'):
            for k in ('on_time','late','unhandled'):
                result[f'{p}_{k}']=sum(d['priority'][p][k] for d in days)
        return result
    b=totals(base)
    def add(label, n, ds):
        t=totals(ds); tr=[d for h in history[:n] for d in h['train']]
        rows.append(dict(run=path.parent.name, checkpoint=label, round=n,
            learner_seed=m['training_seed'], distinct_days=m['training_days'], episodes=n*m['training_days'],
            epsilon_start=m['epsilon_start'],epsilon_end=m['epsilon_end'], **t,
            reward_delta=round(t['reward']-b['reward'],3), critical_delta=t['critical']-b['critical'],
            eligible=t['critical']>=b['critical'], updates=sum(d['updates'] for d in tr),
            max_td=max((d['max_absolute_td'] for d in tr),default=0),
            weight_norm=tr[-1]['weight_norm'] if tr else 0,
            run_wall_seconds=round(data['wall_seconds'],2)))
    add('preserve',0,base)
    for h in history: add('round',h['round'],h['validation'])
    for label, n in [('primary',m['best_round']),('reward_best',reward_model['best_round'])]:
        add(label,n,base if n==0 else history[n-1]['validation'])
if not rows:
    print('No completed training runs yet.'); sys.exit(0)
with (root/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'Run':32} {'Checkpoint':12} {'Round':>5} {'Reward':>9} {'Delta':>9} {'Crit':>5} {'ΔCrit':>5} {'Unhand':>7} {'Eligible':>8}")
for r in rows:
    print(f"{r['run']:32} {r['checkpoint']:12} {r['round']:5} {r['reward']:9.2f} {r['reward_delta']:9.2f} {r['critical']:5} {r['critical_delta']:5} {r['unhandled']:7} {str(r['eligible']):>8}")
print(f'Full metrics, including priority counts and training diagnostics: {root / "summary.csv"}')
PY
}

case "${1:-help}" in
  setup)
    [[ -x "$PY" ]] || python3 -m venv .venv
    "$PY" -m pip install -r requirements.txt
    "$PY" -B train_dispatch.py train --help
    ;;
  generate) require_python; generate_pool 137 96 4 "$DATA" ;;
  data)
    require_python; generate_pool 137 96 4 "$DATA"
    seed=${2:-31}
    # A, B and C each have 64 episodes; D has 96.
    train_group 16 4 "$seed" .35 .35 32 2 "$seed" .35 .35 \
      64 1 "$seed" .35 .35 96 1 "$seed" .35 .35
    summary ;;
  exploration)
    require_python; generate_pool 137 96 4 "$DATA"
    days=${2:?Supply training days}; rounds=${3:?Supply training rounds}; seed=${4:-31}
    # Constant control is reused if it already exists; the third arm matches its mean epsilon.
    train_group "$days" "$rounds" "$seed" .35 .35 "$days" "$rounds" "$seed" .35 .10 \
      "$days" "$rounds" "$seed" .55 .15 "$days" "$rounds" "$seed" .50 .05
    summary ;;
  train)
    require_python; generate_pool 137 96 4 "$DATA"
    [[ $# -eq 6 ]] || { usage; exit 1; }
    train_one "$2" "$3" "$4" "$5" "$6"; summary ;;
  summary) require_python; summary ;;
  evaluate|generalize)
    require_python
    run="$RESULTS/${2:?Supply run name}"; kind=${3:-primary}; select_model "$run" "$kind"
    if [[ $1 == evaluate ]]; then
      generate_pool 137 96 4 "$DATA"
      "$PY" -B train_dispatch.py evaluate --days "$DATA" --split validation \
        --model "$MODEL" --workers "$VALIDATION_WORKERS" --output "$run/validation-$kind"
    else
      # These are additional validation streams, never final held-out evaluation.
      for seed in 42 101; do
        dest="Part 2/Generated/RL-Lab-Validation-$seed"
        generate_pool "$seed" 0 8 "$dest"
        "$PY" -B train_dispatch.py evaluate --days "$dest" --split validation \
          --model "$MODEL" --workers "$VALIDATION_WORKERS" --output "$run/generalization-$seed-$kind"
      done
    fi ;;
  help|-h|--help) usage ;;
  *) usage; exit 1 ;;
esac
