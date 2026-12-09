# Allocation RL optimization and robustness

## Controlled development results

The original 12-day seed-31 checkpoint was selected before this study and retained. The SHA-256 is `862fc72ede09b75bbc6c84c6aafa601c40b87ff9a2de4597d1396aabc9f796df`. The fitted spatial predictor used the original training-only fitting days in every arm. The original seed-31 learning curve was reused after verifying its seed, training order, schedule, settings, feature schema and reward. New runs saved checkpoints at 12, 24, 48 and 96 days.

- Learner randomness used seeds 31, 57 and 83 on the exact historical 96-day sequence. Seed 57 produced different weights with the same measured operational outcomes as the original reference at all four checkpoints. The 96-day seed-83 model changed one of 576 shared-state batches, with two fewer timely High and three fewer timely calls overall on the normal development subset.
- The independent normal dataset used generator seeds 4013, 4019, 4021 and 4027, with 24 days each. Its 96-day checkpoint differed in outcomes on five of 32 days from the archived 96-day seed-31 control, below the recorded eight-day trigger for additional learner seeds. It did not improve the poorest high-workload Critical outcomes. The 24- and 48-day checkpoints matched the original reference's measured outcomes.
- The matched and mixed datasets used generator seeds 4051, 4057, 4073 and 4079 with the same 96 seed/day identities. The mixed schedule cycled 0.75, 1.0, 1.25 and 1.50, rotating phase by seed block. By 96 days the matched normal control and all three mixed learners produced the same measured operational outcomes as the historical 12-day reference. Mixed experience did not improve heavy-load results.
- The three workload-aware learners used the exact mixed training sequence, reward and seeds of their ten-feature controls. The 13-feature representation made different decisions in some cases, but those changes did not give a stable gain. For example, seed 31 at 24 days gained eight timely Critical calls in the normal subset and lost three at 1.50. At 48 and 96 days it lost four at 1.50 and returned to the original normal Critical count. Its 96-day checkpoint changed four of 576 shared-state batches. The selected workload-aware seed-57 checkpoint matched the original on all 576.
- A second training round and reward refinement were deferred. Later checkpoints had no reliable improvement trajectory and the reward remained fixed throughout this study.

All new learner runs used zero initial weights, alpha 0.003, gamma 0.5 and epsilon 0.30 to 0.10 across one planned 96-day training round. Course Q-learning, the three existing allocation actions, the route and deadline constraints and the common reward divided by 12 were preserved. The three v3 features are response-time change times on-duty busy fraction, workload change times recent demand, and spatial coverage gain times recent demand. Recent demand is releases in the last ten minutes divided by ten and capped at one.

The development cohort used the first two days per workload and seed from the earlier study, 32 days in total. The archived reference and deterministic metrics were reused after configuration and scenario-fingerprint checks. The new evaluation seed families were kept out of training and development. The archived 24-day checkpoint tied the original and was frozen as the first challenger. The best newly trained seed and workload-aware checkpoints were then recorded from development scores before looking at confirmation outcomes. No confirmation metric was used to choose or tune them.

## Workload mechanism sample

The original policy's median time from preservation to the available responder's next assignment was 833, 776, 550 and 353 seconds as workload rose. These are medians among preservation slots whose responder was subsequently dispatched, on four days per workload. At normal load 80 of 84 responder slots had a subsequent assignment and three were assigned to a Critical call before the forgone team's expected completion. At 1.50, 83 of 85 slots had a subsequent assignment and only one had such a Critical assignment. The next assignment took the responder across district lines in 61 of 80 at normal load and 58 of 83 at 1.50. These ratios describe observed routes. They cannot establish where the responders would have gone under a different allocation.

The median additional team arrival time and median additional team occupation were zero at normal and overloaded demand. The median number of feasible substitutions at genuine decisions was one at both loads. The top forecast district captured 34.8% of next-20-minute Critical releases at sampled normal-load choices and 34.5% at overload. This comparison counts overlapping windows at selected decision states and uses no future inputs in the policy. The focused sample supports faster exhaustion of preserved availability. It does not show general deterioration of travel or forecast quality.

One single-choice replay at each workload replaced the first non-strict choice with the strict batch, then resumed the same frozen policy. The frozen-minus-intervened Critical differences were −2, −2, 0 and +7. A substitution can change later outcomes, with effects in both directions. These four interventions do not estimate the average causal effect.

## Independent confirmation

Generator seeds were 4091, 4093, 4099 and 4111. The archived 24-day finalist reproduced the original reference on every workload. The newly trained original-data seed-57 checkpoint matched it across the three shifted workloads. At normal load it gained one Critical and three total timely calls, lost two High calls and saved 1.01 overtime hours compared with the original. The workload-aware seed-57 checkpoint matched the original at 0.75, 1.0 and 1.25, and lost two Critical responses and 21.29 reward points at 1.50. It added 0.58 overtime hours and 1.09 workload hours at that load. No contender replaces the original learned reference.

| Workload | Original RL − strict Critical | High | Total timely | Reward | Overtime | Eligible |
|---|---:|---:|---:|---:|---:|---|
| 0.75 | −8 | −4 | +7 | −79.86 | −3.10% | No |
| 1.00 | +3 | +32 | +63 | +206.62 | −0.82% | Yes |
| 1.25 | −4 | −10 | −6 | −71.30 | −4.69% | No |
| 1.50 | +5 | +8 | +12 | +111.70 | +0.47% | Yes |

Critical rate changes were −1.15, +0.08, −0.35 and +0.38 percentage points. The relatively modest normal-load Critical gain and the gain at overload differ from the earlier study. This is a fresh cohort, with no change to the original policy. The original managed 51 fewer responder-hours of workload at normal load. Its normal-load Critical difference per seed was +5, −19, +14 and +3. It won/tied/lost 26/8/30 days on Critical and 39/4/21 on total timeliness against strict. At 1.50 it won eight and lost eight Critical comparisons. The pooled high-load gain does not establish broadly reliable resilience.

| Policy at workload 1.00 (64 days) | Critical timely | High timely | Total timely | Reward | Overtime h |
|---|---:|---:|---:|---:|---:|
| Strict CSP | 1,723 | 5,668 | 20,164 | 64,835.98 | 394.03 |
| Fixed scarcity | 1,677 | 5,709 | 20,200 | 64,508.42 | 397.16 |
| Fixed spatial scarcity | 1,730 | 5,700 | 20,220 | 65,068.67 | 394.66 |
| Original RL | 1,726 | 5,700 | 20,227 | 65,042.60 | 390.79 |
| Newly trained seed 57 | 1,727 | 5,698 | 20,230 | 65,049.11 | 389.78 |
| Workload-aware seed 57 | 1,726 | 5,700 | 20,227 | 65,042.60 | 390.79 |

At normal load, original RL beat spatial on overall timeliness and overtime, and spatial beat it on Critical timeliness and reward. At 1.50, original RL led both fixed policies in Critical, High and reward, and was one timely incident below fixed spatial. At 1.25, strict CSP led all challengers on Critical, and original RL had fewer total timely incidents than both fixed alternatives. Strict CSP remains the workload-agnostic default. Keep the original RL model as the reference for normal-load trade-offs.

The retained weights are recorded in `protocol.json` and the original `final-study/models/learned-shared-common-12.json`. All 960 new training episodes and 2,160 newly executed frozen development/confirmation runs used independent plan validation, with another 128 validated development baseline results reused. The trajectory audit ran 16 additional replays and four one-choice interventions. All 187 Part 2 tests passed. The main 10-worker phase took 766.7 seconds, excluding initial dataset preparation and the supplemental confirmation pass. Training-day medians were about 2.0–2.5 seconds under concurrent execution.
