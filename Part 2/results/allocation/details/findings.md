# Capability allocation development study

**Recommendation: keep strict CSP as the operational default.** Team substitution is a real opportunity, and several challengers improved some development outcomes. No learner consistently beat strict CSP and its matching deterministic policy under the Critical, total-timeliness and overtime limits. No late-admission or relocation policy was combined with this study.

## Opportunity audit

On the eight Experiment 8 days, strict CSP selected 2,553 incidents in 2,518 allocation batches. The same incident had more than one timely team in 1,211 assignments. In 450 assignments at least one alternative could replace the original team within 60 additional response seconds without conflicting with the rest of the batch. In 244 cases a freeable responder carried a skill with at most two immediately available providers. The fastest such substitution added 16.6 seconds on average. The selected team's remaining occupation averaged 24.6 minutes in those cases. A relevant High or Critical call was released during that occupation in 102 cases. It went unhandled in 47 cases, including 25 cases where a scarce skill provider's starting location was close enough under shortest directed travel. The latter is a skill-only diagnostic. It does not establish a full-team counterfactual or account for changed assignment sequences.

In 89 swappable assignments, two responders with identical skill sets differed in which district staging nodes they could reach within five minutes. Of the 304 multi-responder assignments, none included a skill-redundant member under the existing inclusion-minimal team rule. Eleven assignments had a usable smaller-team alternative. This points to geography and availability more than unnecessary members.

## Controlled alternatives

All alternatives start from the proven strict CSP batch, keep the exact incidents selected, and can replace just one already-enumerated timely team. Hard constraints, the response deadline, and the original CSP configuration are preserved. The replacement can add at most 60 seconds to the current incident. The scarcity rank uses response seconds + workload seconds / 20 + 40 times the scarcity cost. Removing providers of a skill costs the sum of the reciprocal provider counts before each removal. The dynamic version adds 120 times the lost forecast-weighted Critical coverage. It considers trained capability profiles at the current two-hour block and district weights from the existing 50/50 historical/recent forecast. It treats coverage as availability of a complete skill set for one call, which does not measure simultaneous team capacity or future responder releases.

The first two Q-learners used eight features per action, with separate blocks for strict, scarcity, and spatial alternatives. The common-reward pilot chose strict in all 212 greedy training choices. The Critical-24 training pilot also chose strict in all 212. Only three spatial choices were sampled by exploration in each pilot, since many choices were forced or duplicates and spatial usually shared a batch with another action. Both fitted models reproduced strict CSP on the two original development cohorts. The shared-feature version fit a single weight vector for both shared state and candidate effects. It made 177 greedy scarcity choices and 16 greedy spatial choices, and changed 137 batches on the first confirmation set. It still failed selection and exceeded the overtime limit on confirmation.

The overtime guard bars a candidate when it increases projected overtime on the current team relative to the strict team. It tested both fixed policies and a shared-feature learner. It has no authority over the overtime of later commitments. In selection, guarded scarcity was +1 Critical, +9 timely overall and −0.96 overtime hours. On a new eight-day confirmation cohort it was −10 Critical and +2 timely overall, with +2.65 overtime hours. The guarded learner improved timeliness overall on the fresh cohort but lost five Critical cases and added 3.07 overtime hours relative to strict. It did not qualify, despite a less severe Critical loss than the matching fixed guard policies.

## Results and protocol

| Policy | First confirmation Critical | First confirmation total on time | Common reward | Overtime hours |
|---|---:|---:|---:|---:|
| Strict CSP | 220 | 2581 | 8311.31 | 45.37 |
| Scarcity | 224 | 2578 | 8326.81 | 46.39 |
| Spatial scarcity | 228 | 2598 | 8436.71 | 48.58 |
| Learner, common training reward | 220 | 2581 | 8311.31 | 45.37 |
| Learner, Critical-24 training reward | 220 | 2581 | 8311.31 | 45.37 |
| Shared-feature learner | 227 | 2584 | 8368.10 | 49.80 |

| Policy | Guard confirmation Critical | Guard confirmation total on time | Common reward | Overtime hours |
|---|---:|---:|---:|---:|
| Strict CSP | 210 | 2509 | 7964.52 | 46.96 |
| Scarcity | 193 | 2499 | 7773.84 | 48.31 |
| Spatial scarcity | 203 | 2520 | 7925.08 | 47.85 |
| Guarded scarcity | 200 | 2511 | 7861.19 | 49.61 |
| Guarded spatial scarcity | 204 | 2516 | 7915.22 | 49.56 |
| Guarded shared learner | 205 | 2514 | 7918.98 | 50.03 |

All models used 12 distinct training days, generator seeds 311/521/1301, one training round, learner seed 31, alpha .003, gamma .5, zero initial weights and epsilon .30 to .10. Learning rewards were divided by 12. The common reward uses the original priority points and emergency overtime. Strict mode has no late outcomes or relocation costs in this study. Selection used eight days from seeds 2333/2357. The first confirmation used 2381/2411. The guard confirmation used 2437/2441. Expansion to 32 days did not run because no learned policy led selection under the limits.

Selection required at least strict CSP's Critical and total timely counts, with overtime no higher than 105% of strict. It ranked eligible policies by Critical count, total timely count, common reward and then lower overtime. The same limits applied to the preselected challenger on confirmation. The shared iteration was motivated by the training ranking collapse and selection results. Its comparison retained the same first confirmation for paired measurement. The guard iteration, motivated by the initial confirmation overtime results, used a fresh development confirmation cohort. The held-out stream is reserved for an explicit later run. It compares strict and the two frozen deterministic challengers, scarcity and guarded scarcity. No learned checkpoint was selected for it.

Data and checkpoints in this directory's parent preserve all comparisons, including release and priority counts, mean response times, workload, utilization, both runtime measurements, replay status and paired deltas. The guard and learned variants remain experimental.
