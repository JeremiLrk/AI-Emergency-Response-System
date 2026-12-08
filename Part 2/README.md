# Part 2 — Team dispatch baseline

Run `python run.py` from the repository root and choose **Part 2**. The menu lists scenarios under `Part 2/Generated/`. It can also generate a training day or open a scenario directory elsewhere. Generation uses the [supplied generator and city inputs](Generator/README.md) directly. The menu never passes the generator's overwrite flag.

Press Enter at the deadline and AI prompts to run the recommended baseline. This uses strict arrival deadlines, Bayesian road costs with a 20% blockage cutoff, and HMM route preferences allowing up to 5% extra travel for at least 10% less estimated exposure. Team CP-SAT uses one deterministic unit of solver work per decision. Choose **Customize** to change the road, traffic, or solver settings, and **Allow late** to permit dispatch beyond an incident's deadline.

## Explicit commands

With the project's Python environment active, generate a day and run both policies on the same files:

```powershell
python -B "Part 2/Generator/incident_generator.py" --seed 101 --split training --day 1 --output "Part 2/Generated/Day1"

python run.py "Part 2/Generated/Day1" --part2 --routing-policy bayesian --block-threshold .2 --traffic-policy hmm-bounded --max-extra-fraction .05 --min-exposure-reduction .10 --output-dir "Part 2/results/Day1/strict"

python run.py "Part 2/Generated/Day1" --part2 --routing-policy bayesian --block-threshold .2 --traffic-policy hmm-bounded --max-extra-fraction .05 --min-exposure-reduction .10 --allow-late --output-dir "Part 2/results/Day1/allow-late"
```

Each run saves `plan.json`, `statistics.txt`, and `config.json` after the plan passes independent replay. The configuration records the scenario path relative to the output folder when possible, deadline policy, actual AI settings, and solver settings and versions. For newly generated menu days, it also records the seed, split, day index, and demand scale. For external generation, keep the command used to produce the scenario.

Replay each saved plan in a separate process:

```powershell
python validate_plan.py --config "Part 2/results/Day1/strict/config.json"
python validate_plan.py --config "Part 2/results/Day1/allow-late/config.json"
```

Use the scenario and plan arguments with `--config` to point to a relocated scenario or a different copy of the plan. To validate without a config, pass the matching road and deadline settings explicitly:

```powershell
python validate_plan.py "Part 2/Generated/Day1" "Part 2/results/Day1/strict/plan.json" --part2 --routing-policy bayesian --block-threshold .2
```

For manual allow-late replay, add `--allow-late`. Exit codes are `0` for a plan valid under the selected rules, `1` for an invalid plan, and `2` for missing files or invalid configuration. A valid allow-late plan can still have missed deadlines.

## Testing

Run the Part 2 suite from the repository root with the project environment active.

```console
python -m unittest discover -s "Part 2/tests" -q
```

The suite covers loading, shifts, team generation and allocation, team execution, independent plan replay, reporting, the Part 2 CLI, and the fixed late-admission policies. The CLI tests generate a test day in a temporary directory.

## RL experiments

See the [automated RL experiment workflow](../experiments/README.md) for historical reproduction, policy comparison, generalization, and explicit held-out evaluation. Historical artifacts remain under `Part 2/results/rl-lab/`.

## Linear Q-learning pilot

The learning runner uses the same team simulator and three late-admission actions. Run its small training and validation pilot from the repository root with the project environment active.

```powershell
python "Part 2/Generator/incident_generator.py" --seed 137 --training 4 --validation 2 --output "Part 2/Generated/QPilot"
python train_dispatch.py train --days "Part 2/Generated/QPilot" --output "Part 2/results/QPilot" --rounds 2 --seed 31 --generator-seed 137 --optional-work .03
python train_dispatch.py evaluate --days "Part 2/Generated/QPilot" --model "Part 2/results/QPilot/model.json" --split validation --output "Part 2/results/QPilotValidation"
```

The trainer uses only the training and validation splits. A checkpoint must match or exceed the matched preserve policy's on-time Critical count on validation. Eligible checkpoints rank by total reward, then by more on-time Critical calls, then by fewer unhandled calls. An exact tie keeps the earlier checkpoint, with zero weights as the initial preserve checkpoint. `--rewards` can read an alternative JSON table with four `on_time` and four `late` values in Critical, High, Medium and Low order.

Training saves the feature layout and scales, rewards, weights, solver settings, and history. `model.json` holds the checkpoint selected with the Critical floor. `reward_best_model.json` holds the best trained checkpoint by reward, with no Critical floor. The history includes each training round's weights, forced and exploratory choices, and terminal and nonterminal TD errors.

Use `--training-days` to fit on a reproducible prefix of the training split, and `--alpha`, `--epsilon-start`, and `--epsilon-end` to compare training settings. `--random-ties` and `--optional-initial-q` allow separate experiments with exact training ties and the initial action values. Frozen evaluation reloads the saved settings, uses deterministic greedy ties, runs the same days with the learned policy and all three fixed controls, and independently validates the exported plans. Use `--split evaluation` with a separate held-out generated split for a final evaluation.

Use `--workers 4` on a four-core Codespace to distribute frozen validation or evaluation days. Q-learning still updates weights in the original sequential order. Use `--validation-cache DIRECTORY` to share matching preserve baselines across experiments with independent replay on every read. The experiment script supports `RL_EXPERIMENT_JOBS` for concurrent independent fits, `RL_VALIDATION_WORKERS` for frozen days, and `RL_VALIDATION_CACHE` for the shared baseline directory. See the [performance report and reproduction commands](PERFORMANCE.md).

The six-day development study used the following settings. This configuration reduced TD errors relative to the original pilot and still selected preserve on validation.

```powershell
python "Part 2/Generator/incident_generator.py" --seed 137 --training 6 --validation 2 --output "Part 2/Generated/QStudy"
python train_dispatch.py train --days "Part 2/Generated/QStudy" --output "Part 2/results/QStudy" --rounds 2 --seed 31 --generator-seed 137 --alpha .003 --epsilon-start .35 --epsilon-end .35 --optional-work .03
```

The [paired sixteen-day initialization study](<results/init-study/README.md>) records the reproduction commands, models and matched validation plans for zero and optimistic initialization.

## Output locations

- Generated scenarios in `Part 2/Generated/` and ordinary outputs under `Part 2/results/` are ignored by Git.
- Selected results under `Part 2/results/evaluation/` and artifacts under `Part 2/models/` can be committed later.
- For repeated experiments, use separate output directories and retain the generated scenarios or their exact generation commands. The training and evaluation commands require a fresh output directory. Direct plan exports replace matching files in their chosen directory.
- Explicit runs may use `--deterministic-work-limit` to change the team solver budget and `--reporting summary` to keep aggregate reporting without retaining detailed decision histories.
