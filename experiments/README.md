# Late-admission reinforcement learning experiments

Run the following from the repository root in Git Bash or a Linux shell. From another directory, invoke the script by its absolute path. Each script checks the Python environment, verifies or generates the recorded scenario inputs, locates the models, and prints its main CSV path. `--dry-run` shows the planned work without installing dependencies, writing files, or simulating days.

| Experiment | Bash command | Main CSV |
| --- | --- | --- |
| 1 · Training diversity and duration | `bash experiments/late_admission/experiment1_training_data.sh` | [Training data](<../Part 2/results/late_admission/summaries/experiment1_training_data.csv>) |
| 2 · Exploration | `bash experiments/late_admission/experiment2_exploration.sh` | [Exploration](<../Part 2/results/late_admission/summaries/experiment2_exploration.csv>) |
| 3 · Learning rate | `bash experiments/late_admission/experiment3_learning_rate.sh` | [Learning rate](<../Part 2/results/late_admission/summaries/experiment3_learning_rate.csv>) |
| 4 · Critical reward | `bash experiments/late_admission/experiment4_rewards.sh` | [Rewards](<../Part 2/results/late_admission/summaries/experiment4_rewards.csv>) |
| 5 · Learner seeds | `bash experiments/late_admission/experiment5_learner_seeds.sh` | [Learner seeds](<../Part 2/results/late_admission/summaries/experiment5_learner_seeds.csv>) |
| 6 · Policy comparison on familiar days | `bash experiments/late_admission/experiment6_policy_comparison.sh` | [Policy comparison](<../Part 2/results/late_admission/summaries/experiment6_policy_comparison.csv>) |
| 7 · Generalization to 24 further validation days | `bash experiments/late_admission/experiment7_generalization.sh` | [Generalization](<../Part 2/results/late_admission/summaries/experiment7_generalization.csv>) |

## Recorded settings and cohorts

One episode is one simulated day. One training round visits every selected training day once. Experiments 1–5 use the generator’s seed-137 dataset with 96 available training days and four validation days. All use zero initial weights, ordered ties, and 0.03 optional deterministic solver work. Unless the table varies a setting, the learning rate is 0.003 and the learner seed is 31.

| Experiment | What changes | Controls |
| --- | --- | --- |
| 1 | 16 × 4, 32 × 2, 64 × 1, 96 × 1 (days × rounds) | Epsilon 0.35 throughout, original rewards |
| 2 | Epsilon 0.35→0.35, 0.35→0.10, 0.50→0.05, 0.55→0.15 | 32 days × 2 rounds, original rewards |
| 3 | Alpha 0.003, 0.001, 0.0005 | 32 × 2, epsilon 0.50→0.05, original rewards |
| 4 | On-time Critical reward 12, 24, 36 | 32 × 2, epsilon 0.50→0.05, other rewards retained |
| 5 | Learner seeds 31, 57, 83 | 32 × 2, epsilon 0.50→0.05, Critical reward 36 |
| 6 | Strict CSP, allow-late CSP, preserve, accept-one, accept, and frozen learner seeds 31, 57, 83 | Four familiar validation days, 1,617 incidents |
| 7 | Same eight policies | Eight validation days each from seeds 42, 101 and 202, 9,724 incidents |

The default on-time rewards are 12, 4, 2 and 1 in Critical through Low order. The late rewards are 2, 1, 0.5 and 0.25. Unhandled incidents earn zero. The primary checkpoint must match preserve's aggregate on-time Critical count on validation. Eligible checkpoints rank by configured reward, then Critical timeliness, then fewer unhandled incidents. The reward-best checkpoint uses the same ranking without the eligibility floor.

The seed-57 round-one [primary checkpoint](<../Part 2/results/late_admission/models/reward-critical36-s57/model.json>) scored 4,035.75 original points and served 90 Critical incidents on time on the four familiar days. Strict CSP scored 3,899 points and served 88 Critical incidents on time. On the 24 additional days the same checkpoint handled 420 more incidents than strict CSP, but served 610 Critical incidents on time against 629 and used 219.15 responder-hours of overtime against 141.57. Its late responses arrived an average of about 3 hours 35 minutes late. The reward has no explicit overtime or lateness-duration term. [Comparison](<../Part 2/results/late_admission/summaries/experiment6_policy_comparison.csv>) · [Generalization](<../Part 2/results/late_admission/summaries/experiment7_generalization.csv>)

## Reuse and reproduction

The default run verifies the original reports, configurations, day streams and fits before reusing completed results. The source and evidence fingerprints are in `details/historical-reports.json`. Checkpoints from before dataset fingerprinting are checked against recorded histories and reconstructed inputs. If an existing report or fit cannot be verified, keep it and use `--reproduce`. Reproduction gets a unique directory under `Part 2/results/late_admission/reproductions/` with its own summaries and logs. Experiments 1–5 fit from scratch there. Experiments 6–7 use the recorded models to replay the same validation cohorts.

```bash
bash experiments/late_admission/experiment5_learner_seeds.sh --dry-run
bash experiments/late_admission/experiment5_learner_seeds.sh --reproduce
RL_EXPERIMENT_JOBS=2 RL_VALIDATION_WORKERS=2 bash experiments/late_admission/experiment1_training_data.sh --reproduce
```

`RL_PYTHON` selects the bootstrap Python. `RL_EXPERIMENT_JOBS` controls independent fits and `RL_VALIDATION_WORKERS` controls frozen workers per fit. Defaults use detected CPUs and available Linux memory. Their product must fit the CPU count. `RL_VALIDATION_CACHE` can set a different persistent preserve-cache directory. Existing raw exports are reused only when their inputs, implementation, and recorded checksums agree. Native Windows and Linux virtual environments are supported by the same launchers.

`summaries/` holds one main CSV per experiment. `models/` holds each fit once, including its selected model, reward-best checkpoint and training history. `details/` holds per-day, per-priority and workload breakdowns, paired differences, stream provenance, and surviving historical logs. Future raw plans and logs are local, and future model references within the checkout are repository-relative. Where historic CSV model paths changed, `original_model_file` keeps the laptop path. Historical checkpoint JSON retains its original metadata.

## Development tools and split separation

Use `python -m emergency_response.learning.late_admission.training train --help` for custom fits and `python -m emergency_response.learning.late_admission.training evaluate --help` for frozen replay. Specify `--split validation` when evaluating a model during development. Training, validation, and held-out incident streams are distinct. All seven completed experiments used only training and validation. Experiment 8 has a separate, pending launcher that requires an explicit `--model` and freezes it before opening the held-out cohort.

The [performance record](benchmarks/PERFORMANCE.md) documents the optimization measurements and the diagnostic benchmark commands. The [earlier paired initialization study](<../Part 2/results/late_admission/details/initialization/>) contains its reports, verified plans and round artifacts. To reproduce it with a fresh output directory from the root:

```bash
python "Part 2/Generator/incident_generator.py" --seed 137 --training 16 --validation 4 --output "Part 2/Generated/InitStudy"
study=(--days "Part 2/Generated/InitStudy" --output "Part 2/results/late_admission/reproductions/initialization" --cache "Part 2/Generated/InitStudyCache")
python -m experiments.late_admission.initialization "${study[@]}" reference
for round in 1 2; do
  for seed in 31 57; do
    for initial in zero optimistic; do
      python -m experiments.late_admission.initialization "${study[@]}" fit --seed "$seed" --initial "$initial" --round "$round"
    done
  done
  python -m experiments.late_admission.initialization "${study[@]}" validate
done
```

Use the recorded `InitStudy` inputs when independently replaying its saved `config.json` files. The two initializations use the same day-order and exploration seeds within each learner seed. Their shared settings were alpha 0.003, constant epsilon 0.35 and the original reward table. The optimistic start adds one normalized unit to each optional-action bias.


## Proactive responder relocation

Start with the heuristic comparison. It automatically prepares the training inputs for demand counts and compares strict CSP, static staging and the deterministic heuristic on four separate development days.

~~~bash
bash experiments/relocation/experiment2_heuristic_comparison.sh
~~~

| Experiment | Command | Main CSV |
| --- | --- | --- |
| 1. Training-only demand and staging analysis | bash experiments/relocation/experiment1_demand_analysis.sh | experiment1_demand_analysis.csv |
| 2. Strict CSP, static staging and heuristic comparison | bash experiments/relocation/experiment2_heuristic_comparison.sh | experiment2_heuristic_comparison.csv |
| 3. Two-round approximate Q-learning pilot after review | bash experiments/relocation/experiment3_rl_pilot.sh --approve-training | experiment3_rl_pilot.csv |
| 4. Matched balanced-exploration comparison | bash experiments/relocation/experiment4_balanced_exploration.sh | experiment4_balanced_exploration.csv |

Use Git Bash or a Linux shell. The commands create or use the relocation virtual environment and check the pinned solver dependency. RL_PYTHON sets the bootstrap Python and RL_RELOCATION_VENV can point at an existing working environment. --dry-run performs no generation, simulation or file writes. --reproduce creates a separate directory and preserves the previous run. --workers changes frozen evaluation parallelism only. --interval, --max-seconds, --cooldown and --threshold set the decision interval, trip cap, post-arrival cooldown and heuristic margin. Use the same values in experiments 2 and 3. Experiment 3 requires a matching completed Experiment 2 and the explicit approval flag, then records all checkpoints even if a fixed policy wins.

The training streams use seeds 311 and 521, four days each. Seed 617 supplies four separate heuristic development days. Seeds 719 and 823 supply four checkpoint validation days each. Only the eight training days fit the demand table. It keeps the four most frequent exact skill sets per priority, uses simple counts per two-hour block and falls back to pooled counts for sparse blocks. The districts have equal weight. Critical, High, Medium and Low coverage deadlines are 300, 600, 1,200 and 1,800 seconds, respectively. These thresholds fall within the generator's slack ranges and are below the median slacks of 410, 790, 1,318 and 2,087.5 seconds in two existing training days. The coverage estimate uses both current availability and availability one maximum trip duration later, limited by the day boundary. A traveller contributes only after arriving.

The pilot uses strict CP-SAT emergency dispatch, the original Bayesian and HMM routing settings, six directed-road medoids, a 600-second tick, a 300-second trip cap and a 900-second per-responder cooldown after arrival. A move occupies the responder until arrival and must stay within continuous duty. The source guard preserves existing 300-second access to Medical emergency plus Rescue, Life support and Fire suppression at the origin medoid. A currently feasible pending emergency vetoes relocation. The policy cannot see unreleased calls.

The ten relocation features are bias, elapsed-day fraction, dispatchable-roster fraction, urgent pending count divided by that count plus four, current Critical coverage, move indicator, Critical and overall coverage changes, trip time divided by the cap, and move multiplied by the unavailable fraction. The last feature replaces post-move free fraction because the latter is exactly the current free fraction minus the move indicator divided by roster size. The interaction lets the weight reflect scarce capacity. The implementation is in emergency_response/learning/relocation/policy.py.

The learner uses ordinary epsilon-greedy selection and the same linear approximate Q-learning equations as late admission. Relocation has its own feature schema and weights. Reward is timely priority points (12, 4, 2, 1), minus trip seconds divided by 600, minus 0.5 points per emergency overtime responder-hour, then divided by 12. Heuristic coverage scores do not earn reward. The pilot uses learner seed 31, eight distinct training days, two training rounds, alpha 0.003, epsilon 0.30 to 0.10, gamma 1, and zero initial weights. Frozen policies use zero exploration. Checkpoints must match the better fixed reference on aggregate Critical on-time count. Selection ranks Critical on time, total on time, lower relocation seconds, lower emergency overtime, and shorter mean response. A fixed reference can win.

Look under Part 2/results/relocation for summaries/, models/ and details/. The per-day files list veto reasons and action counts. The pending-emergency veto is counted per tick, while move reasons are counted per responder/destination pair using the first failed condition. The relocation sidecar is independently replayed with the original emergency plan using python validate_plan.py --config PATH_TO_CONFIG. Validation reconstructs operational feasibility and workload. It does not rerun the policy or require its proxy score. Regenerate ignored scenario files with the matching experiment command before replaying a moved checkout.

For a separate frozen comparison on a validation manifest, give the runner an explicitly chosen saved round model and a new output directory.

~~~bash
python -m emergency_response.learning.relocation.training evaluate --model "Part 2/results/relocation/models/round-1.json" --days "Part 2/Generated/Relocation/seed-719-validation" --output "Part 2/results/relocation/frozen-s719" --workers 2
~~~

This example reuses one of the pilot validation streams. For generalization, supply a fresh development validation manifest. Keep held-out evaluation separate until the design and selected model are frozen.

Experiment 4 starts a fresh zero-weight fit with the Experiment 3 settings, day order and epsilon schedule. When exploring, it flips an even coin between staying and drawing uniformly from the feasible moves. The standard greedy branch, Q-learning update, reward and feasibility rules stay the same. The ordinary pilot remains available through Experiment 3.

The launcher verifies the original Experiment 3 receipt and scenario fingerprints. It reuses the saved strict and heuristic scores and the ordinary training history. The heuristic and ordinary checkpoints are replayed with frozen weights to count longest feasible trips and coverage reductions. When the saved plans are present, the replay must reproduce them exactly. The main CSV distinguishes training action counts and TD errors from frozen outcomes and movement diagnostics.

New checkpoints use models/experiment4-balanced-round-1.json and models/experiment4-balanced-round-2.json. The supporting history, all four rounds' named weights, baseline diagnostics and checkpoint selection live under details/experiment4_balanced_exploration/. Experiment 4 uses the existing relocation environment and the same --dry-run, --workers and --reproduce options.
