# Dispatch performance

The speedup depends on how much of a day the new policy reproduces. Cold runs still solve every previously unseen CP-SAT phase. A repeated day can reuse exact solver results, and checkpoint evaluation can reuse an entire trajectory when the checkpoint chooses the same batch at every decision. The independent validator still replays the plan.

## Changes

- The trainer shares Bayesian and HMM startup inference and the frozen routing graph between days with identical city inputs. Inference also reuses matching evidence patterns within a call. Posterior dictionaries returned by inference are independent copies. The validator derives its own Bayesian costs from scenario inputs.
- The built-in HMM router caches reachable metadata checks and resumes lexicographic UCS from each source in its original heap order. Bounded searches are keyed by graph, endpoints, effective time cap, and label limit. Keeping only live labels in each node's dominance list preserves insertion order and the original label count and failure threshold. Mutable graphs and custom callbacks retain their ordinary search behavior.
- Candidate construction groups available responders by the incident's required skill set within each snapshot. A bounded cache holds inclusion-minimal responder ID sets keyed by the exact eligible skill contributions. Candidates still use the current route, availability, incident, and elapsed time.
- The deterministic solver memo reuses complete allocation problems and individual phases. Phase keys include the ordered model structure, prior proven bounds, the actual remaining deterministic budget, and response coefficients when relevant. Reuse preserves incumbent indices, solver status, objective bounds, deterministic work, and fallback behavior. The full model and objective order remain available on a miss. Wall-clock-limited allocation uses its regular solve path.
- Feature extraction calculates the anchor's capacity once per decision. Reward accounting, TD arithmetic, learner updates, and random draws retain their existing order.
- Training checkpoint evaluation extends the initialization study's trajectory comparison to the regular trainer. Every frozen action must match, in order, and the original plan must independently replay against the current scenario. A disagreement triggers normal simulation. The workers option runs frozen days in separate single-CP-SAT-worker processes while training stays sequential. The experiment script can also run independent fits concurrently.

Route and allocation caches are in memory. The optional **--validation-cache DIRECTORY** shares preserve baselines across independent fits. It fingerprints the loaded scenario, graph, traffic, rewards, routing, solver settings, and implementation. An intact cache entry contains the preserve choices and the plan. Each read independently replays that plan and checks the resulting statistics. Cache files are atomically written into the chosen directory. The experiment script passes this directory through **RL_VALIDATION_CACHE** when set. The existing heap, solver objectives, solver limits, and dependencies are retained.

## Full training workload

These are elapsed times on an AMD Ryzen 7 4800HS workstation with 16 logical CPUs and about 15 GiB RAM. Both revisions used Python 3.12.13, OR-Tools 9.15.6755, and the same generated input files. Training began from zero weights with the Critical-36 experiment settings. The individual day probes loaded the saved Critical-36 model. Some benchmarks overlapped other runs on the workstation. Timing varies with machine load, particularly CP-SAT wall time.

| 32 training days × two rounds, four validation days | Elapsed | Saved vs. original | Reduction | Speedup | Peak process RSS |
|---|---:|---:|---:|---:|---:|
| Original serial | 24:32.20 | | | | 177 MiB |
| Optimized serial, cold | 10:19.64 | 14:12.56 | 57.9% | 2.38× | 515 MiB |
| Optimized, four validation workers, cold | 7:29.22 | 17:02.98 | 69.5% | 3.28× | 307 MiB |
| Optimized, four validation workers, preserve cache populated | 6:41.33 | 17:50.87 | 72.7% | 3.67× | 307 MiB |

The original and all three optimized runs produced identical deterministic model files and training histories. They reproduced both checkpoints, all 61 weights per checkpoint, every per-day summary, and all 44,539 updates. The selected checkpoint is round 1 with 88 timely Critical calls and 6,084 validation reward. The archived Critical-36 experiment also matched after remapping validation directory names from Scenario97–100 to Scenario33–36 and ignoring the data root and timing fields.

The serial comparison measures the algorithmic changes. Over the 64 sequential training episodes, candidate time fell from 284.3 to 30.1 seconds and total simulation time from 634.5 to 306.3 seconds. Moving from one to four validation workers saved another 2:50.42 (27.5%) end to end. The persistent preserve cache saved a further 47.89 seconds (10.7%) relative to the cold four-worker run. The warm run excludes the earlier work to populate the cache. Parallel peak RSS reports the largest process, with multiple workers using memory concurrently.

## Full-day measurements

| Workload | Original | Optimized | Saved | Reduction | Speedup |
|---|---:|---:|---:|---:|---:|
| Scenario33, frozen learned, cold | 77.62 s | 43.79 s | 33.84 s | 43.6% | 1.77× |
| Scenario33, frozen learned, repeated | 74.34 s | 5.82 s | 68.52 s | 92.2% | 12.77× |
| Scenario33, fixed preserve, cold | 76.68 s | 43.05 s | 33.63 s | 43.9% | 1.78× |
| Scenario33, fixed preserve after learned runs | 76.23 s | 5.31 s | 70.93 s | 93.0% | 14.37× |
| Scenario34, learned with one late admission, cold | 102.28 s | 66.58 s | 35.70 s | 34.9% | 1.54× |
| Scenario34, learned with one late admission, repeated | 93.36 s | 9.72 s | 83.64 s | 89.6% | 9.60× |
| Scenario28, sequential training with profiling | 123.17 s | 50.03 s | 73.14 s | 59.4% | 2.46× |
| Scenario28, sequential training, cold | 13.77 s | 9.09 s | 4.68 s | 34.0% | 1.51× |
| Scenario28, sequential training, exact repeat | 12.84 s | 2.25 s | 10.58 s | 82.5% | 5.70× |
| Two complete training days × two rounds, one validation day | 307.89 s | 84.85 s | 223.04 s | 72.4% | 3.63× |
| Same two-day fit with the preserve cache populated | 307.89 s | 31.68 s | 276.21 s | 89.7% | 9.72× |

Scenario33's learned model makes the same choices as fixed preserve. Each policy's fingerprints match its original run. Scenario34 includes one full accept choice and an interrupted allocation with a retained incumbent. Its choices, features, routes, teams, times, rewards, and replay also match. Scenario28 makes 575 updates, including 62 accept-one and 30 accept decisions. All deterministic fingerprints, including learned weights, match.

Peak process RSS was 118 → 162 MiB for the combined Scenario33 suite and 117 → 176 MiB for the two Scenario34 runs. The increase comes from retained immutable route and solver results. The warmed figures include a full simulator run and independent plan replay. They exclude the faster checkpoint-trajectory shortcut.

The shorter training run used the first two full training days and the first full validation day. Its selected model, reward-best model, and every non-timing field in its training history matched in both cache conditions. Peak RSS was 110 MiB originally, 193 MiB with a cold optimized run, and 154 MiB when the preserve cache was populated.

An intermediate four-worker run took 9:22.23 with a 540 MiB process peak. The final implementation keeps each validation day assigned to the same worker across checkpoints and releases training-day allocation caches after their last use.

A persistent preserve-cache lookup for Scenario33 reduced baseline preparation plus independent replay from 42.97 seconds on an empty cache to 0.163 seconds in a separate process with the populated cache. The complete process, including startup and scenario loading, took 43.44 versus 0.39 seconds. The payload was 77 KiB, and the baseline rows matched. This figure applies only to the repeated fixed-policy validation stage.

## Profile

Scenario28 uses the saved model as the initial weights for a full training day, with epsilon 0.50 and exploration seed 32. The figures below are cumulative under cProfile unless they come from the simulator's stage timers. Nested stages overlap.

| Stage | Original | Optimized before cap-range reuse |
|---|---:|---:|
| Scenario load | 0.44 s | 0.43 s |
| Bayesian inference, including independent replay | 0.84 s | 0.08 s |
| HMM inference | 0.39 s | 0.18 s |
| Candidate construction, including routing | 101.55 s | 31.20 s |
| Inclusion-minimal team enumeration | 1.70 s | 0.59 s |
| Traffic routing | 94.42 s | 27.19 s |
| Reachable traffic metadata checks | 27.99 s | 0.07 s |
| Shortest-route queries | 24.26 s | 1.14 s |
| Bounded route search | 41.64 s | 25.56 s |
| CP-SAT model construction and validation | 3.81 s | 4.04 s |
| CP-SAT solver wall time | 2.78 s | 2.07 s |
| Optional-solve portfolio diagnostic assembly | 0.11 s | 0.11 s |
| Event application and snapshot construction | 1.33 s | 1.36 s |
| RL feature extraction | 2.24 s | 1.80 s |
| Q-value calls | 0.48 s | 0.50 s |
| Weight updates, including their Q-values | 0.63 s | 0.65 s |
| Plan construction | 0.001 s | 0.001 s |
| Independent plan validation | 0.58 s | 0.20 s |
| JSON encoding in the benchmark | 0.04 s | 0.04 s |

The additional effective-cap range reuse reduced the profiled day from 51.77 to 50.03 seconds. The high-accept training profile is routing-heavy. Cold preserve-heavy validation differs. On Scenario33, after route changes alone, warm candidate time dropped from 5.37 to 3.07 seconds while native solver time remained roughly 56–58 seconds. With the solver memo, cold native solver time fell to 31.74 seconds and the exact repeat required zero native solve time. New CP-SAT subproblems and bounded routing misses remain the largest costs. The measured Q-kernel time did not justify vectorization or a compiled extension. Complete plan export with reporting and independent replay took about 0.06 seconds in both versions on Scenario28. Generating all 36 input days took 6.84 seconds, with a peak RSS of 18 MiB, and a regeneration produced byte-identical input files.

Separate cold preserve timing on Scenario33 put 60.31 seconds into the late-extension model and solve before optimization and 33.77 seconds after it. The on-time anchor took 0.87 and 0.85 seconds respectively. Portfolio filtering and assembly outside the subset solves took about 0.16 seconds in both revisions. This accounts for the large payoff from memoizing deterministic solve phases and the small payoff available from rewriting the optional-action scan.

## Reproduce

Run from the root of the optimized checkout with Python 3.12 and the pinned dependencies. All outputs below use a new temporary directory. The generated inputs contain training and validation streams only.

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PY="$PWD/.venv/bin/python"
ROOT="$(mktemp -d)"
BASE=70e24f331c4216881dc878a113fc4ec06008f75d
MODEL="$PWD/Part 2/results/late_admission/models/reward-critical36/model.json"
mkdir "$ROOT/base"
git archive "$BASE" | tar -x -C "$ROOT/base"
printf '%s\n' '{"on_time":[36,4,2,1],"late":[2,1,0.5,0.25]}' > "$ROOT/rewards.json"

/usr/bin/time -v "$PY" "Part 2/Generator/incident_generator.py" \
  --seed 137 --training 32 --validation 4 --output "$ROOT/days"

for target in base optimized; do
  repo="$PWD"
  training=(-m emergency_response.learning.late_admission.training)
  if [ "$target" = base ]; then
    repo="$ROOT/base"
    training=("$repo/train_dispatch.py")
  fi
  /usr/bin/time -v -o "$ROOT/$target-train.time" "$PY" "${training[@]}" train \
    --days "$ROOT/days" --output "$ROOT/$target-train" --training-days 32 --rounds 2 \
    --seed 31 --generator-seed 137 --alpha .003 --epsilon-start .50 --epsilon-end .05 \
    --optional-work .03 --rewards "$ROOT/rewards.json"

  /usr/bin/time -v -o "$ROOT/$target-day33.time" "$PY" -m experiments.benchmarks.dispatch \
    --repo "$repo" --days "$ROOT/days" --day Scenario33 --model "$MODEL" --policies learned preserve \
    > "$ROOT/$target-day33.jsonl"

  /usr/bin/time -v -o "$ROOT/$target-day34.time" "$PY" -m experiments.benchmarks.dispatch \
    --repo "$repo" --days "$ROOT/days" --day Scenario34 --model "$MODEL" --policies learned \
    > "$ROOT/$target-day34.jsonl"

  "$PY" -m experiments.benchmarks.dispatch --repo "$repo" --days "$ROOT/days" \
    --day Scenario28 --split training --model "$MODEL" --policies learned \
    --training-seed 32 --repeat 1 --profile "$ROOT/$target.prof"
  "$PY" -c 'import pstats, sys; pstats.Stats(sys.argv[1]).strip_dirs().sort_stats("cumulative").print_stats(50)' \
    "$ROOT/$target.prof"
done

"$PY" -m unittest discover -s "Part 1/tests" -q
"$PY" -m unittest discover -s "Part 2/tests" -q
~~~

For frozen-day parallelism, repeat the optimized training command with a fresh output directory and **--workers 4**. For experiment-level throughput, run **RL_EXPERIMENT_JOBS=4 RL_VALIDATION_WORKERS=1 bash experiments/late_admission/experiment1_training_data.sh --reproduce** on a four-core Codespace. Use one validation worker per fit at that concurrency. To parallelize validation instead, use **RL_VALIDATION_WORKERS=4** with the default single experiment job.
To reproduce the warm four-worker fit, run the four-worker command with **--validation-cache "$ROOT/preserve-cache"** twice, using distinct output directories.

To time the shorter training run, build a manifest from the same complete scenario directories and use **--days "$ROOT/short-days" --training-days 2** in both training commands. Give each command a fresh output directory.

~~~bash
mkdir "$ROOT/short-days"
cp -a "$ROOT/days"/Scenario{1,2,33} "$ROOT/short-days/"
printf 'scenario,split\nScenario1,training\nScenario2,training\nScenario33,validation\n' \
  > "$ROOT/short-days/splits.csv"
~~~

For the unprofiled Scenario28 measurements, drop the profile argument, set **--repeat 2**, and add **--report-to "$ROOT/$target-plans"**. The report timing is printed separately and includes independent replay.
For the standalone cold preserve measurement, use **--policies preserve --repeat 1** on Scenario33 in a new process. Add **--portfolio-timing** to measure the on-time anchor and late extension separately.

For the persistent preserve benchmark, run the following command twice with the same cache directory. Each invocation starts a new Python process and prints only the checkpoint stage time after loading the day.

~~~bash
"$PY" - "$ROOT/days/Scenario33" "$ROOT/preserve-cache" <<'PY'
from pathlib import Path
import sys
from time import perf_counter
from emergency_response.learning.late_admission.training import Day, LinearQ, RewardTable, frozen_evaluator

days = [Day.load(Path(sys.argv[1]))]
started = perf_counter()
with frozen_evaluator(days, 1, checkpoints=True, validation_cache=Path(sys.argv[2])) as evaluate:
    row, = evaluate(days, LinearQ(), RewardTable(on_time=(36, 4, 2, 1)), .03, policies=("preserve",))
print(perf_counter() - started, row)
PY
~~~

To reproduce the populated-cache training row, run the shorter optimized training command after this probe with **--validation-cache "$ROOT/preserve-cache"** and a fresh output directory.

The benchmark fingerprints the completed simulation (including committed routes and teams, the chronological event log, and terminal times), allocation evidence, action trace and features, independent replay, and summary counts. Training mode also fingerprints the resulting weights. For the full trainer, compare its three output JSON files after discarding wall_seconds and the timing fields inside each runtime map.

~~~bash
"$PY" - "$ROOT/base-train" "$ROOT/optimized-train" <<'PY'
import json
from pathlib import Path
import sys

def without_timing(value, *, runtime=False):
    if isinstance(value, dict):
        return {key: without_timing(item, runtime=key == "runtime") for key, item in value.items()
                if key != "wall_seconds" and not (runtime and key.endswith("_seconds"))}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value

left, right = map(Path, sys.argv[1:])
for name in ("model.json", "reward_best_model.json", "training.json"):
    a, b = [without_timing(json.loads((path / name).read_text())) for path in (left, right)]
    assert a == b, name
    print(name, "matches")
PY
~~~

The complete suites passed 178 Part 1 and 124 Part 2 tests. The regressions exercise graph and time-cap cache boundaries, changed static inputs, deterministic CP-SAT budget changes and phase reuse, checkpoint action disagreement, persistent cache misses and corruption, independent replay, and parallel ordering.
