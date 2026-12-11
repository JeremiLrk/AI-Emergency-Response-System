# Late-admission reinforcement learning experiments

For the selected model and offline tables, open [the experiment overview](../docs/experiments/index.html) directly from a local checkout. The commands below regenerate inputs or rerun experiments. The overview reads the archived results without rerunning anything. To check its offline data against the source files, run `.venv/bin/python docs/experiments/build_data.py --check` from the repository root. Omit `--check` to rebuild only the browser data.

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

Use `python -m emergency_response.learning.late_admission.training train --help` for custom fits and `python -m emergency_response.learning.late_admission.training evaluate --help` for frozen replay. Specify `--split validation` when evaluating a model during development. Training, validation, and held-out incident streams are distinct. All seven completed experiments used only training and validation. Experiment 8 requires an explicit `--model` and a fresh `--evaluation-seed`. Seed 73 at workload 1.0 was evaluated in the allocation generalization study. The overlap check rejects it even without generated files.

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
| 5. Discount-factor comparison with the ten original features | bash experiments/relocation/experiment5_discount_factor.sh | experiment5_discount_factor.csv |
| 6. Stay/move feature blocks at matched discounts | bash experiments/relocation/experiment6_feature_representation.sh --gamma VALUE | experiment6_feature_representation.csv |

Use Git Bash or a Linux shell. The commands use the shared repository .venv (creating it if absent) and check the pinned solver dependency. RL_PYTHON sets the bootstrap Python and RL_RELOCATION_VENV can point at an existing working environment. --dry-run performs no generation, simulation or file writes. --reproduce creates a separate directory and preserves the previous run. --workers changes frozen evaluation parallelism only. --interval, --max-seconds, --cooldown and --threshold set the decision interval, trip cap, post-arrival cooldown and heuristic margin. Use the same values in experiments 2 and 3. Experiment 3 requires a matching completed Experiment 2 and the explicit approval flag, then records all checkpoints even if a fixed policy wins.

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


### Relocation Experiments 5 and 6

Run Experiment 5 first.

```bash
bash experiments/relocation/experiment5_discount_factor.sh
```

Experiment 5 reuses both balanced Experiment 4 checkpoints at gamma 1.00 and trains three fits at gamma 0.95, 0.90 and 0.50. Every fit uses the same eight training days, the same recorded shuffled day order, two training rounds, learner seed 31 (exploration seed 32), alpha 0.003, epsilon 0.30 to 0.10, balanced exploration, zero weights, and the original ten features. The eight validation days, reward accounting, strict CSP, relocation masks and heuristic remain the same. The launchers reuse verified saved strict and heuristic references and use the original Critical eligibility floor and ranking.

Gamma multiplies the maximum next Q-value once. Only feasible next actions participate in the maximum. At termination the future value is zero. Lower gamma reduces the influence of estimated future values. The large weight norms and negative terminal errors are reasons to test that hypothesis. Neither demonstrates why the archived policy moved so often. Gamma is per **learning transition**, with forced stays skipped as learning decisions. A transition can span more than one 600-second tick. The equation does not discount by elapsed physical time.

Review frozen Critical timeliness, voluntary stays, trip counts and duration, coverage losses and overtime before choosing a lower gamma. Experiment 6 requires completed compatible default Experiment 5 outputs and an explicit choice of one tested lower value. The archived comparison used **0.50**. To verify and reuse it, run:

```bash
bash experiments/relocation/experiment6_feature_representation.sh --gamma 0.50
```

| Configuration | Feature version | Gamma | Source |
|---|---|---|---|
| A | 1, ten features | 1.00 | Experiment 4 |
| B | 2, thirteen features | 1.00 | New fit |
| C | 1, ten features | Explicit lower value | Experiment 5 |
| D | 2, thirteen features | Same lower value | New fit |

Compare B with A and D with C to isolate the feature change. Compare C with A and D with B to inspect discounting within each representation. A chosen lower gamma is a development decision. The table does not establish how the winning choice would perform on fresh or held-out days.

Version 1's first five terms contribute the same weighted sum to every candidate at one state, so those terms cancel in an action comparison. Version 2 activates the five state values for either stay or move, with a separate set of weights for each block. A move also gets the two coverage changes and normalized trip time. Stay gets zeros in the move block and the three trip slots. Move bias replaces the move indicator, and move bias minus move free fraction already represents the old scarce-capacity term. All moving candidates in one state share the move-state block, so destination rankings still depend on the same global coverage and travel weights. These are application feature choices. The course-style learning rule remains a linear weighted sum, epsilon-greedy action choice, and a TD-error weight update. The tested gammas and alpha are experiment settings.

Main CSVs are under `Part 2/results/relocation/summaries/`. Per-configuration checkpoints go under `models/`, with feature version, ordered names and weights, gamma, alpha, epsilon, exploration, seeds, scenario fingerprints, day order and selected round. Histories, frozen plans, selections and `weights-and-rankings.json` go under `details/<experiment>/`. The ranking examples are illustrative feature vectors. They do not measure real counterfactual outcomes. Inspect each new checkpoint using the same relocation evaluate CLI. Version 1 archives load using their original order, and absent gamma defaults to 1.0. Version 2 requires its own ordered schema and 13 weights.

Both launchers support `--dry-run`, `--workers` for frozen days, and `--reproduce` for separate outputs. Configurations within a launcher run in sequence. A different lower gamma for a completed Experiment 6 requires `--reproduce` to preserve the existing table. A partial variant is left in place for inspection. Complete compatible variants and historical references are reused on retries.

### Relocation Experiment 7 — Spatial demand analysis

```bash
bash experiments/relocation/experiment7_spatial_demand_analysis.sh
```

The analysis fits historical demand on 16 training days, chooses recent-window settings on 12 development days and checks those settings on 12 separate confirmation days. Forecasts compare the six districts, three grids and six directed-road neighborhoods. The main measurement is the share of future calls captured with an equal budget of 20% of road nodes. Tied regions and cells larger than the budget receive fractional credit, so this measurement describes regional concentration. The separate five-minute-lead check allows for relocation travel before the forecast window starts. All future windows are offline scoring targets.

The main CSV is `Part 2/results/relocation/summaries/experiment7_spatial_demand_analysis.csv`. The corresponding `details/experiment7_spatial_demand_analysis/` directory holds the findings, figures, directed-road accessibility, compressed per-day results, matched forecasts and frozen training-day reward audits. Use `--dry-run` to preview or `--reproduce` for a fresh output directory. With `--skip-audit`, the forecasts run without the three frozen simulator audits. Existing saved results are protected.

### Relocation Experiment 8 — Spatial heuristic (completed)

Review Experiment 7 first. This command explicitly starts the paired comparison on eight additional development days from seeds 1993 and 2081.

```bash
bash experiments/relocation/experiment8_spatial_heuristic.sh --approve-comparison
```

The comparison runs strict CSP, the original relocation heuristic, uniform coverage at nine grid representatives, and district coverage weighted equally by historical and recent demand. Each relocation policy has the original six movement destinations, masks, score coefficients and threshold. The capability profile uses the original eight training days. Geographic historical weights use all 16 historical days from Experiment 7. The 3×3 grid changes where coverage is measured. The district treatment changes how the six coverage values are weighted. Critical demand uses a 60-minute lookback and overall demand uses 30 minutes. Available and projected responders contribute through the existing complete-capability coverage model. An isolated-incident coverage score cannot measure how many concurrent teams the system can field.

The launcher requires the saved confirmation and five-minute-lead results to show positive district gains for all and Critical calls. It uses the shared `.venv`, defaults to one worker, supports `--workers N` for independent paired days and writes a launcher log. The main CSV is `Part 2/results/relocation/summaries/experiment8_spatial_heuristic.csv`. The corresponding details directory contains per-day results, matched differences and the run manifest. Use `--dry-run` to preview and `--reproduce` to keep prior outputs intact. The comparison uses no held-out days and trains no model.

### Relocation Experiment 9A — Operational bottlenecks

```bash
bash experiments/relocation/experiment9_bottleneck_analysis.sh --workers 4
```

This replays strict CSP and the three Experiment 8 relocation policies on the same eight development days. It verifies the scenario fingerprints and compares replayed operational metrics with the archive. Every replay also runs the independent plan validator. The diagnostic observes the existing emergency batches and evaluates hypothetical travel reductions separately from policy decisions. Use `--days 1` for one complete paired day under a separate reproduction directory, `--reproduce` to preserve existing outputs, or `--dry-run` to preview. The default uses one worker.

The main CSV is `Part 2/results/relocation/summaries/experiment9_bottleneck_analysis.csv`. The corresponding details directory contains per-incident blocker evidence, emergency movement, completed relocation routes, next-node diversion opportunities at release and at later decisions, and the compressed machine-readable trajectory audit. It also contains a findings report for the completed eight-day analysis.

An `ever_` flag means at least one observed allocation opportunity had that blocker or property. Different flags can describe different times for the same incident. `ever_actual_team` counts incidents with a full CSP candidate at least once. `ever_competition` means every candidate at some opportunity shared a responder with another selected assignment. `ever_solver_unproven` records a non-optimality status when a candidate was available. `positioning_upper_bound` counts incidents with a complete zero-travel team at some observed opportunity and no actual candidate at any observed opportunity. `half_travel_new_team` uses half the shortest directed route time. These diagnostics keep observed availability fixed, so they cannot predict how many incidents a different policy would save.

A diversion opportunity finishes the current directed road before taking a new route. The offline calculation checks duty at the diversion node, compares complete-team arrival against leaving the current assignments and relocation route in place, and does not reserve a responder or run a different allocation. The completed audit found no previously unhandled call with a new timely team through interruption on these trajectories. Experiment 9B was deferred.

### Capability allocation

```bash
bash experiments/allocation/run.sh --workers 4
```

The study audits the Experiment 8 scenarios, fits on separate training data, and evaluates strict CSP, a fixed scarcity rule, a fixed spatial rule, and frozen linear Q-learning policies. The original strict CSP must prove its batch before the portfolio offers substitutions. Every alternative retains the exact same incidents with timely, inclusion-minimal teams. Only one team can change in a batch, it must be disjoint from the other selected teams, and its extra response time is capped at 60 seconds. Identical batches are shown to the learner once.

The fixed scarcity policy compares current response seconds, workload and the loss of dispatchable providers. Losing a provider costs more when there are few providers left. The fixed spatial policy also prices loss of full Critical skill coverage at the six district staging nodes. It uses existing directed travel costs, historical skill profiles, and the 50/50 historical/recent district mix with a 60-minute released-call window. Immediate coverage is a forecast input. The original simulator still decides all outcomes and responder occupation.

The first learner uses eight features per action, with only the evaluated action's block active. They are bias, free fraction, urgent pending count divided by five and capped at one, fraction of currently represented skills with one free provider, and changes relative to strict CSP in response time, workload, scarcity and spatial coverage. For example, an alternative adding 12 response seconds with 180 fewer responder-seconds has feature values 0.20 and −0.10 for those two inputs. If the learned response feature weight is −0.10, its contribution is −0.02. With total Q of 0.20, normalized transition reward 0.50, next feasible maximum Q of 0.40, gamma 0.50 and alpha 0.003, the TD error is 0.50 and that feature's weight changes by 0.0003. Terminal updates use zero future Q.

After the independently weighted pilots, a shared ten-feature learner used those eight features for every candidate plus scarcity gain times busy fraction and coverage gain times urgent pressure. Shared state terms represent the value of the current situation. The action ranking depends on the measured consequences and their interactions. A final trial guards against extra current-team overtime, using the existing shift intervals and candidate completion times, and compares matched fixed and learned policies on fresh development days. This guard constrains the current substitution only. Later overtime still depends on subsequent allocations.

The pilot used seed 31, 12 distinct days, one training round, alpha 0.003, gamma 0.50 and epsilon decreasing linearly from 0.30 to 0.10. A second pilot used a Critical training reward of 24 instead of 12. One normalized update covers each interval between genuine choices. The training reward credits each committed timely incident and its projected emergency overtime once. Daily totals are checked by independent replay. All frozen comparisons use the same common reward and leave weights immutable. Selection requires at least strict CSP's Critical and total timeliness and at most 105% of its overtime. Eligible policies are ranked by Critical timeliness, total timeliness, common reward, then overtime. The selection challenger is frozen before confirmation. It is recommended only if it meets the same operational limits on confirmation. Otherwise the fallback remains strict CSP. The held-out command compares the frozen challengers with strict CSP on the reserved stream.

The main CSV is `Part 2/results/allocation/summaries/capability_allocation.csv`. The output directory also holds the fitting and selection manifest, per-day rows, paired differences, diagnostics and checkpoints. Use `--reproduce` for a new output directory. The legacy `--held-out` option replays the already evaluated seed-73 cohort with an explicit completed study directory.

```bash
bash experiments/allocation/run.sh --workers 4 --held-out "Part 2/results/allocation"
```

### Final allocation learning study

```bash
bash experiments/allocation/run.sh --final-study --workers 4 --reproduce
```

This study writes to a separate directory and preserves the earlier capability allocation study. The principal learner trains on one sequence of 96 distinct days, with immutable checkpoints at 12, 24, 48 and 96 days. It uses the original ten shared allocation features and the original three actions. Alpha is 0.003, gamma is 0.50, seed is 31, initial weights are zero, and epsilon decreases from 0.30 to 0.10 over the complete planned sequence. The forecast fits the same first 12 training days for every policy. A 16-day selection cohort is shared across checkpoints. A separate 16-day confirmation cohort compares only frozen candidates and their fixed rules.

Two controlled allocation variants train for 48 distinct days using the first half of the same planned exploration schedule. One charges 1 point per responder-hour of emergency overtime in training. The other adds up to 0.30 points for normalized scarcity gain and up to 0.30 for normalized spatial coverage gain, with each signed feature clipped to [−1, 1]. The bonus is credited only to the actual alternative chosen. Emergency commitment points and overtime are booked once, then independently reconciled against the completed plan. Evaluation always uses the unchanged common reward. The TD equation and epsilon-greedy selection are shared with the previous study.

The opt-in deferral experiment offers strict dispatch or one deferral. It requires a Medium or Low call, at least 600 seconds of slack after the proposed arrival, and at least 600 seconds of projected occupation. The current team must consume the last available coverage of a historically urgent skill, with at most two available providers. A different already committed responder with all the incident skills must be expected free within 120 seconds, remain on duty through reconsideration, and have a directed route with at least 300 seconds of additional deadline margin. the opt-in simulator schedules a wake-up at 120 seconds. Ordinary emergency events can cause an earlier dispatch. Each incident can be intentionally deferred only once. The existing incident release, deadline, route checks and validation still apply.

Deferral Q-learning shares three context features between actions: bias, free fraction and urgent pending pressure. Seven other features activate for deferral: the deferral indicator, normalized slack, Low-priority flag, rare skills preserved, normalized occupation avoided, replacement readiness and released-call Critical demand around the original response team. For example, 900 seconds of slack gives 0.5 in the slack feature. If that is the only nonzero contribution with weight 0.40, its Q-value contribution is 0.20. With normalized reward 0.50, next feasible maximum Q of 0.40, gamma 0.50 and alpha 0.003, the TD error is 0.50 and that weight increases by 0.00075. At terminal states the future term is zero.

In the paired diagnostic, each training day is replayed with one forced deferral at its first eligible decision. The baseline uses the same exogenous stream and strict continuation. Full-day differences, released-call changes in the first 30 minutes and unfinished activity at that boundary are saved separately. These outcomes inform diagnosis and are excluded from the Q-learning updates.

Selection requires at least strict CSP's Critical, High and total timeliness and no more than 105% of its overtime. Eligible candidates are ranked on Critical, High, total, common reward and then lower overtime. The selection choice and checkpoint checksums are saved before confirmation. Confirmation applies the same operational limits, with strict CSP as fallback. The matched deterministic rules are included when assessing the value of learning.

The completed default study is under `Part 2/results/allocation/final-study/`. Its main comparison is `summaries/final_allocation.csv` and its learning curve is `summaries/learning_curve.csv`. The legacy `--held-out` command replays the already evaluated seed-73 cohort using the frozen manifest and matched policy references.

```bash
bash experiments/allocation/run.sh --final-study --workers 4 --held-out "Part 2/results/allocation/final-study"
```

### Frozen generalization and workload robustness

```bash
bash experiments/allocation/run.sh --generalization --workers 8 --reproduce
```

The evaluator verifies the retained shared-allocation checkpoint against the final study's recorded hash, validates the fitting fingerprints, and persists the protocol before regenerating or opening evaluation data. It evaluates strict CSP, fixed scarcity, fixed spatial scarcity, and the same frozen checkpoint for every workload. Seeds 3407, 3433, 3461 and 3491 contribute 16 days each at workload 1.0 and the first four day indices each at 0.75, 1.25 and 1.50. The generator's demand multiplier changes incident streams, so matching seed and day across workloads controls the input settings while policy comparisons are paired within each generated scenario. The original run evaluated eight days from the separate seed-73 stream after freezing. Reproduction replays those previously evaluated days.

The default report is under `Part 2/results/allocation/generalization/`. Open `summary.csv` for pooled and per-seed metrics. The `details/` directory holds daily data, paired distributions, decision context, and diagnostic single-choice interventions. Wins mean higher timeliness/reward or lower workload/overtime. Percentage-point changes use pooled call counts, while the mean and median daily changes give days equal weight. The reserved results have their own cohort label. The five SVG figures are generated with Gnuplot. The compressed trajectory file holds the source evidence.

The interventions keep the same frozen continuation in both branches and use the strict CSP batch for one previously observed RL decision. They establish the simulated effect of that substitution at the reproduced state. Comparisons of decision context or divergent whole-day policy runs describe associations.

### Allocation RL seed and workload optimization

```bash
bash experiments/allocation/run.sh --robustness --workers 10 --reproduce
```

This study verifies the archived original RL model and all four seed-31 checkpoints before training. It keeps the original fitting days, CSP alternatives, reward and Q-learning update. The original, new and matched 96-day sequences and the mixed 96-day sequence are recorded with generator seeds, day indices and demand multipliers. Each mixed sequence contains 24 days per workload. Its four-workload cycle rotates by generator-seed block, and the matched control uses the same generator seeds and day indices at workload 1.0. Learner seeds 31, 57 and 83 control exploration only. The development comparison uses days 0 and 1 from each of four earlier seeds at each workload. The finalists are frozen before four fresh generator seeds produce 64 normal and 48 shifted-load confirmation days.

The opt-in `allocation-v3` adds three terms to `allocation-v2`: response-time change multiplied by on-duty busy fraction, and workload and spatial coverage changes multiplied by recent observed demand. Demand pressure is the number of releases in the last ten minutes divided by ten and capped at one. Thus response, occupation and spatial effects can change rankings as the observable situation changes. Generator parameters are excluded from the input features. All settings otherwise use the original epsilon schedule from 0.30 to 0.10 over 96 days, alpha 0.003, gamma 0.5 and the original operational reward divided by 12.

Open `Part 2/results/allocation/robustness/summary.csv` for pooled and per-seed performance. `learning-curve.csv` includes the checkpoints and learning diagnostics. The details directory holds paired comparisons, same-state model rankings, and a small set of earlier-workload trajectory replays. The replays measure time to the next assignment for a substituted-out responder and include one controlled intervention per workload. The recorded confirmation rule governs promotion even when development performance favors a challenger. The figures use Gnuplot.

## Submission experiment index

| Family | What the archive establishes | Entry point |
|---|---|---|
| Late admission 1–7 | Compared training data, exploration, learning rates, reward priorities and seed effects. Handling more calls sometimes reduced timely Critical responses and increased overtime. | `bash experiments/late_admission/experiment7_generalization.sh` |
| Relocation 1–6 | Demand analysis, strict and heuristic references, ordinary and balanced exploration, discounts, and a 13-feature alternative. Learned policies kept relocating excessively. | Run `experiment4_balanced_exploration.sh`, `experiment5_discount_factor.sh`, then `experiment6_feature_representation.sh --gamma 0.50` under `experiments/relocation/` with Bash. |
| Spatial relocation 7–9A | Recent district demand predicted near-term calls, spatial relocation failed to beat strict CSP overall, and the bottleneck audit found no missed call made timely by a local interruption in the sampled trajectories. | `bash experiments/relocation/experiment9_bottleneck_analysis.sh --reproduce` |
| Capability allocation | Compared strict, fixed scarcity and fixed spatial scarcity, plus separate and shared features. Shared weights changed decisions more often. Confirmation gains were inconsistent. | `bash experiments/allocation/run.sh --reproduce` |
| Final allocation | Extended one training sequence to 96 days, tested two reward variants and selective deferral, and froze candidates before independent development confirmation. The longer runs and reward variants did not improve the measured selection results. | `bash experiments/allocation/run.sh --final-study --reproduce` |
| Frozen generalization | Across 64 normal-load days, the retained learner improved aggregate Critical and total timeliness and reward. Shifted workloads and the already-evaluated seed-73 cohort exposed resource and reliability trade-offs. | `bash experiments/allocation/run.sh --generalization --reproduce` |
| Allocation robustness | Learner and generator seeds, matched normal and mixed workloads, and three workload interactions. None displaced the original model after fresh confirmation. | `bash experiments/allocation/run.sh --robustness --reproduce` |

The 16-day **selection** cohort in the final allocation study chose the learned challenger. Its tied 12-, 24-, 48- and 96-day checkpoints had identical measured selection outcomes, so the first was retained. The separate 16-day **confirmation** cohort measured its +21 timely Critical, −6 timely High and +14 total timely changes against strict CSP. The 64-day normal-load generalization and later robustness confirmation are additional experiments with their own scenario manifests. The completed relocation Experiment 8 is a development comparison.

## Retained allocation model

The retained model uses `allocation-v2`. Strict CSP first proves its lexicographic batch. The portfolio keeps the same incidents and considers an on-time team replacement for **one** incident, with at most 60 additional response seconds and no responders shared with the rest of the batch. Existing team candidates and simulator checks enforce capabilities, shifts, availability, non-overlap and deadlines. The independent validator replays the committed plan. The learner sees three possible actions, with duplicate batches removed in strict, scarcity, spatial order. Without a proven nonempty baseline or a distinct alternative the batch is forced. [Portfolio and features](../emergency_response/learning/allocation/policy.py) · [Simulator](../emergency_response/simulation.py) · [Validator](../emergency_response/plan_validation.py)

Let `a₀` be the strict batch, `R(a)` the sum of team response seconds, and `W(a)` the sum of commitment seconds across assigned responders. Let `S(a)` be scarcity cost and `L(a)` weighted spatial coverage lost. The fixed scarcity alternative minimizes `R + W/20 + 40S` over the single-team replacements and original batch. The spatial alternative adds `120L`. Both break objective ties by response time and then workload, retaining the first exact tie. For skill `s`, if `nₛ` dispatchable providers exist and the batch consumes `kₛ`, add `1/nₛ + 1/(nₛ − 1) + … + 1/(nₛ − kₛ + 1)` to `S`. When the batch consumes no providers for that skill, its contribution is zero.

For (L), each of six staging sites receives weight ((h_d+r_d)/2). Here (h_d) is the pooled district share of Critical calls in the fitting days, and (r_d) is the district share of released Critical calls in ((t-3600,t]), using uniform shares when the corresponding count is zero. Skills are grouped by their exact required combinations. The profile fitter retains the four most frequent combinations per priority globally, then weights them by observed counts in the matching two-hour block, with a pooled fallback for blocks with fewer than 20 calls and for blocks with no retained profiles. Within each site, the spatial term normalizes the current block's Critical profile counts across its Critical profiles. A site-profile pair is counted as lost only if it was covered before assignment and all dispatchable providers of at least one required skill within directed travel time 300 seconds are in the batch. [Fitting and forecast](allocation/study.py) · [Historical capability profiles](../emergency_response/learning/relocation/coverage.py) · [Recent demand](relocation/spatial/heuristic_workflow.py) · [Spatial scoring](../emergency_response/learning/allocation/policy.py)

| # | Feature | Exact value | Retained weight |
|---|---|---|---:|
| 1 | `bias` | 1 | 2.3751668412354245 |
| 2 | `free_fraction` | (F=#dispatchable/max(1,#all responders)) | 0.8734060823567639 |
| 3 | `urgent_pending` | (U=min(1,#pending High or Critical/5)) | 0.5436499839758975 |
| 4 | `last_provider_fraction` | Skills with exactly one dispatchable provider divided by (max(1,#skills with at least one dispatchable provider)) | 0.4228211926978006 |
| 5 | `response_extra` | ((R(a)-R(a_0))/60) | 0.23439241526937127 |
| 6 | `workload_delta` | ((W(a)-W(a_0))/1800) | −0.2338924802113905 |
| 7 | `scarcity_gain` | ((S(a_0)-S(a))/5) | 0.26988019169596783 |
| 8 | `spatial_gain` | (L(a_0)-L(a)) | 0.026220891382532988 |
| 9 | `scarcity_when_busy` | Feature 7 times (1-F) | 0.17658737373857952 |
| 10 | `coverage_when_urgent` | Feature 8 times (U) | 0.005285627567506698 |

A responder is dispatchable only when free and on duty. The first four terms share the same weights and values across actions at one state, so they cancel in an action comparison. The last six depend on the batch, including two interactions with observed state. For this checkpoint, every allocated team books its priority points (12, 4, 2, 1) and subtracts 0.5 points per responder-hour of estimated overtime once at commitment. Work intervals run from departure to completion, with overlapping scheduled duty deducted. Strict assignments finish in simulation, and the resulting daily reward is checked against independent replay. The relocation penalty in the common evaluation formula is zero for this portfolio. [Shared representation](../emergency_response/learning/allocation/learner.py) · [Reward and Q-learning](../emergency_response/learning/relocation/learner.py)

The learner calculates `Q(s,a) = Σᵢ wᵢ fᵢ(s,a)`. At a genuine decision it uses the accumulated reward divided by 12 as `r` and updates the previous action. The error is `δ = r + γ max Q(s′,a′) − Q(s,a)`, where the maximum ranges over the distinct feasible next actions. Each update is `wᵢ ← wᵢ + α δ fᵢ(s,a)`. Forced allocations still contribute reward to the interval and create no new action or update. Before the first genuine decision there is no previous action to credit. The terminal update uses zero future value. Epsilon-greedy explores uniformly over distinct available batches or chooses the maximum Q-value, breaking ties in action order. Frozen evaluation uses epsilon zero and records no previous training action. All features use the current snapshot and fitted training counts. [Learning interval and terminal update](../emergency_response/learning/allocation/learner.py) · [Linear update](../emergency_response/learning/relocation/learner.py)

Training starts from zero weights. Generator seeds **311, 521, and 1301** supply training day indices **0–3 each**, in that order. The learner uses seed **31**, alpha **0.003**, gamma **0.5**, and epsilon `0.30 − 0.20(i − 1)/95` on training day `i` of the planned 96-day sequence. The retained checkpoint stops at day **12**, after **248 TD updates**, with epsilon about 0.27684. The [checkpoint](<../Part 2/results/allocation/final-study/models/learned-shared-common-12.json>) has SHA-256 `862fc72ede09b75bbc6c84c6aafa601c40b87ff9a2de4597d1396aabc9f796df`. The [training code](allocation/final_study.py) and [input manifest](<../Part 2/results/allocation/final-study/details/inputs.json>) define the sequence and preprocessing. The [reference command](allocation/reference.py) reproduces the selected archive bytes and validates the update count.

The retained allocation RL provides positive aggregate improvements at normal workload, with gains that vary across scenarios. It does not consistently outperform all deterministic heuristics or satisfy operational limits under every workload. Strict CSP remains the more robust default.

For a short clean-checkout check, run `bash experiments/allocation/run.sh --robustness --verify-prerequisites`. It restores the archived original training and development inputs, verifies their fingerprints and checks the retained model. It performs no training or evaluation.
