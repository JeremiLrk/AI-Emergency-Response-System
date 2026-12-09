# Assignment 2 reinforcement learning experiments

## Run the next experiment

```bash
bash experiments/experiment6_policy_comparison.sh
```

The launcher prepares or reuses the repository virtual environment, verifies the seed-137 input files and the three frozen checkpoints, then compares the policies and writes their reports. Each entry point accepts `--dry-run` for a plan without installation, generation, or simulation.

## One entry point per experiment

All paths below are relative to the repository root. Unless reproducing, the CSV named in the last column goes under `Part 2/results/experiments/<CSV name without .csv>/`.

| Experiment | Bash command | Main CSV |
|---|---|---|
| 1 · Does diversity matter more than repeated exposure? | `bash experiments/experiment1_training_data.sh` | `experiment1_training_data.csv` |
| 2 · Which exploration schedule produces useful policies? | `bash experiments/experiment2_exploration.sh` | `experiment2_exploration.csv` |
| 3 · Do smaller learning rates improve stability and behavior? | `bash experiments/experiment3_learning_rate.sh` | `experiment3_learning_rate.csv` |
| 4 · Does weighting timely Critical responses improve the tradeoff? | `bash experiments/experiment4_rewards.sh` | `experiment4_rewards.csv` |
| 5 · Does the Critical-36 result hold across learner seeds? | `bash experiments/experiment5_learner_seeds.sh` | `experiment5_learner_seeds.csv` |
| 6 · Compare policies on the four familiar validation days | `bash experiments/experiment6_policy_comparison.sh` | `experiment6_policy_comparison.csv` |
| 7 · Check day-to-day consistency on 24 further validation days | `bash experiments/experiment7_generalization.sh` | `experiment7_generalization.csv` |
| 8 · Evaluate one explicitly frozen model on held-out days at two demand scales | `bash experiments/experiment8_final_evaluation.sh --model "Part 2/results/rl-lab/reward-critical36-s57/model.json"` | `experiment8_final_evaluation.csv` |

`bash experiments/run_all.sh` runs Experiments 1–7 and writes `Part 2/results/experiments/details/training_summary.csv` as a cumulative training index. Experiment 8 is a separate, explicit invocation. The example uses the primary seed-57 checkpoint selected on development validation.

## Historical configurations and reuse

Experiments 1–5 have saved outcomes in `Part 2/results/rl-lab/`. That directory is the historical record. Its Experiment 1 CSV is named `experiment1.csv`. The new reports use the names above. All five training experiments share generator seed 137, 96 available training days, four validation days, zero initialization, stable training ties and optional deterministic solver work 0.03. A training round visits each selected training day once. A generator seed identifies an incident stream. A learner seed controls training-day order and exploration.

| Experiment | Configurations in report order | Shared artifacts |
|---|---|---|
| 1 | 16 × 4, 32 × 2, 64 × 1, 96 × 1, listed as days × training rounds. Alpha 0.003, constant epsilon 0.35 and learner seed 31. | Four saved runs. |
| 2 | Epsilon 0.35→0.35, 0.35→0.10, 0.50→0.05, 0.55→0.15. All use 32 × 2, alpha 0.003 and seed 31. | The constant schedule comes from Experiment 1. |
| 3 | Alpha 0.003, 0.001 and 0.0005. All use 32 × 2, epsilon 0.50→0.05 and seed 31. | Alpha 0.003 comes from Experiment 2. |
| 4 | Critical on-time rewards 12, 24 and 36. All use 32 × 2, alpha 0.003, epsilon 0.50→0.05 and seed 31. | The Critical-12 control comes from Experiment 2. |
| 5 | Learner seeds 31, 57 and 83. All use Critical-36, 32 × 2, alpha 0.003 and epsilon 0.50→0.05. | Seed 31 comes from Experiment 4. Seeds 31 and 57 selected round 1. Seed 83 selected round 0. |

The original timely rewards are 12, 4, 2 and 1 in Critical, High, Medium and Low order. Late rewards are 2, 1, 0.5 and 0.25. Unhandled incidents earn zero. The primary checkpoint must meet the preserve reference's aggregate timely Critical count. Eligible checkpoints rank by configured reward, then timely Critical count, then fewer unhandled incidents. Ties keep the earlier checkpoint. The reward-best trained checkpoint is reported separately. Use the common **original reward** or **Critical-36 reward** columns across reward configurations. The configured reward describes what each learner optimized.

The 0.50→0.05 schedule led Experiment 2 by reward among trained checkpoints. It earned 4,046.50 in round 1 with 87 timely Critical incidents, one below the eligibility floor of 88. Its primary checkpoint was round 0, as were the other Experiment 2 primary checkpoints. Experiment 5 seed 57 earned 6,195.75 under Critical-36, with 90 timely Critical incidents, 280 unhandled incidents, and ten optional choices across the four familiar validation days.

By default, the launcher reuses compatible historical fits or completed fits in `Part 2/results/experiments/models/`. It verifies both checkpoints, all planned training rounds, the shuffled episode order, epsilon values, outcome counts, reward arithmetic, and the checkpoint selection rules. It also checks the generated inputs against the deterministic streams and supplied city files. Historic checkpoints record their dataset path and scenario names but lack per-file hashes captured at training time. Their archived reports are checked against the verified streams and incident counts. Newly created fits include a full input signature.

Use `--summaries-only` on an Experiment 1–5 entry point to regenerate CSVs from existing inputs and fits. A missing or incompatible input ends that command. Default mode trains a missing fit into the workflow result tree. An existing incomplete or incompatible fit produces an error with its path. Keep that fit for inspection and move it aside before retrying, or use explicit reproduction.

### Reproduce a previous run

Append `--reproduce` to the same entry point. For example, `bash experiments/experiment5_learner_seeds.sh --reproduce` makes a fresh, uniquely named directory under `Part 2/results/experiments/reproductions/` and fits the three original configurations for both planned training rounds. The reports then select the checkpoints using the original rules. A single `run_all.sh --reproduce` invocation shares newly produced fits across Experiments 1–5 within that reproduction directory. Each separate reproduction invocation has its own output. Experiments 6–8 reproduce frozen comparisons in separate directories using the supplied or recorded frozen models. The final cohort accepts the same model content on reproduction as was registered on its first execution.

The old menu, ad hoc reward and seed launchers, and standalone CSV extraction have been superseded. The user-edited seed and extraction scripts are retained as text in `archive/` for provenance. Direct use of `train_dispatch.py`, `study_dispatch.py`, and `run.py` remains available for development outside this workflow.

## Frozen comparisons

Experiment 6 uses `Scenario97` through `Scenario100` from the exact seed-137 development dataset. Experiments 6 and 7 compare original strict-deadline CSP, original allow-late CSP, preserve, accept-one, accept, and the selected seed-31, seed-57 and seed-83 frozen policies. Experiment 8 compares the same five fixed controls and the explicitly supplied frozen model. The six or eight comparison labels share one input per scenario and one routing configuration.

The original baselines use the Part 2 CSP allocator and its original deadline setting. The allow-late baseline can optimize an allocation across timely and late work jointly. The matched policies first establish an on-time anchor, then choose a feasible late extension. That architecture also prefers timely routes when available before falling back to late routes. All policies use the same Bayesian graph, 20% blockage cutoff, HMM bounds, responder roster and one deterministic unit of CP-SAT work per decision. The anchored policies share the additional 0.03 work ceiling for the optional solve within that budget. Thus the original baseline comparison includes architectural differences. The matched controls isolate the policy's choice within the anchor portfolio.

The saved seed-83 primary checkpoint is an all-zero round-zero model. The stable action order picks preserve on every tied decision, so its row is explicitly marked as a reused preserve reference. Its runtime is blank. The other frozen policies execute once per matching input and policy, with independent plan replay. Each completed export has an input, implementation, and configuration signature and a checksum for its result and plan. Compatible completed exports are reused on retries. Incomplete staging directories retain debugging evidence and a retry uses a fresh staging directory.

Experiment 7 requests eight days in the validation split for each of seeds 42, 101 and 202. Before use, the workflow checks exact incident-stream fingerprints against existing datasets and checks recorded development stream identities. Seed 101's documented **training** days are separate streams. The historical evaluator command listed validation seeds 42 and 101, and the audit also checks for outputs from that command. When a requested validation stream overlaps, it tries the next unused seed in the recorded replacement list and saves the reason and chosen seed in `stream-audit.json`. The current checkout audit found no evidence of overlap for the requested streams. Lost or externally stored runs are outside the audit's evidence. Keep these 24 days in development validation.

Experiment 8 uses eight days in the **evaluation** split of generator seed 73, with zero training and validation days. The current checkout audit found no evidence of overlap. The supplied model and SHA-256 are recorded before any generation or simulation. The same seeds and day indices are used at demand scales 1.00 and 1.25. The 1.25 setting increases the generator's background arrival rate by 25%, while retaining the same city, roster and policy settings. The random stream can yield different incident lists across scales. Compare policies on the identical day **within** a scale. The archived assignment brief discusses a changed requirement at the oral defence and leaves the change to the assessors. The 1.25 case is a documented stress test for this project. Freeze the model and analysis choices before opening held-out results.

The source brief is `Assignment2.pdf` in the archive stored at `d9dd209:Assignment 2 Materials/Assignment_2.zip`. Sections 6 and 8 describe the changed requirement and assessment.

## Reports, logs and interpretation

Each experiment directory contains one main CSV at the same path listed above. The launcher prints it as `MAIN CSV` when the experiment finishes. For Experiments 6–8, the main CSV includes incident totals, all priority outcomes, both common rewards, response times, overtime, responder workload and utilization. Supporting files live under the experiment's `details/` directory. Replace `N` with 6, 7 or 8 in the names below.

| File | Contents |
|---|---|
| `experimentN_per_day.csv` | One row per policy and actual input day. |
| `experiment7_per_seed.csv` | Experiment 7 only. Pooled outcomes for each generator seed and policy. |
| `experimentN_priority.csv` | Released, timely, late and unhandled counts by priority, including daily and pooled views. |
| `experimentN_workload.csv` | Total workload, late-incident workload, overtime, scheduled and occupied on-duty responder-hours, and utilization. |
| `experimentN_paired_differences.csv` | Learned minus each fixed policy on the same seed, day index, and demand scale. |
| `experimentN_variability.csv` | Pooled and per-seed means, sample standard deviations, ranges and directional counts across paired days. |
| `experimentN_optional_decisions.csv` | Observed optional choices, alternatives, Q-values, pending and overdue counts, responder availability, extra incidents and skills, projected responder occupation, remaining skill providers and actual overtime on the additional assignments. |
| `evaluation.json` and `raw/` | Machine-readable outcomes and validated plans, statistics, and configuration per simulated policy. The round-zero reference points to preserve instead of copying its plan. |

A response is timed from release until the required skills are present. On-time percentage uses all released incidents. Response means and nearest-rank P90 pool completed incidents; mean lateness uses late completions. Overtime and workload come from the independent replay. Utilization divides summed on-duty occupied time by summed scheduled time. Empty metrics are inapplicable or unavailable. The displayed Critical floor comparison on an evaluation split is descriptive and never selects a model. Summed per-policy wall time is different from elapsed time for a parallel experiment. Optional decision rows describe observed choices and associated commitments. Attribution of later improvements requires a counterfactual.

The launcher writes timestamped terminal logs to `details/logs/`, including setup, failures, and output locations. Individual launches use the experiment's details folder. Shared launcher logs for `run_all.sh` and reproduction startup go under `Part 2/results/experiments/details/logs/`. Reproduction reports still live in their own reproduction directory. Older supporting files are moved into the same layout without rerunning simulations. Models, CSVs, selection records and provenance can be committed. Generated scenarios, validation caches, detailed raw evaluation exports and logs are ignored.

## Execution settings

The Linux launcher uses `flock`, detects CPU affinity, and derives conservative defaults from available memory up to four CPU slots. Its default on a machine with at least four slots and roughly 6 GiB free is two independent fits and two frozen workers each.

- `RL_EXPERIMENT_JOBS` controls concurrent fits within a training experiment.
- `RL_VALIDATION_WORKERS` controls frozen workers per fit and parallel days in Experiments 6–8.
- `RL_VALIDATION_CACHE` sets the trainer's preserve validation cache directory. It defaults to `Part 2/Generated/RL-Workflow-Preserve-Cache`.
- `RL_PYTHON` selects the bootstrap interpreter if the repository virtual environment needs to be created.

Use positive counts whose product fits the available cores and reduce them if memory is tight. A checkout-wide lock prevents overlapping launchers. Parallel workers process frozen days or independent fits, with sequential learning updates inside each fit. Background failures are collected and reported. The policy comparison, generalization, and held-out outputs in this workflow are pending until their entry points are run.
