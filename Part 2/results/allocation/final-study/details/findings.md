# Final allocation learning study

**Recommendation: keep strict CSP as the operational default.** The strongest frozen learned challenger is `learned-shared-common-12.json`. On 16 fresh development days it improved Critical and total timeliness with a 2.2% overtime increase, but lost six timely High responses and lost to the spatial heuristic on Critical, High and common reward. The 24-, 48- and 96-day checkpoints tied it on the selection outcomes. The first checkpoint was retained under that tie before confirmation. This is a credible Critical-timeliness improvement with an explicit priority trade-off, rather than a verified improvement across the operational criteria.

## Learning curve and reward attribution

One cumulative 96-day run used seeds 31 (learner) and the frozen 24-seed generation list in `inputs.json`, with one training round, alpha 0.003, gamma 0.5 and epsilon 0.30 to 0.10 over the complete run. The same first 12 training days fit the demand profile for every study arm. A full-size training day took a median of about 1.5 seconds in the initial run. The overtime, preservation and deferral variants each trained on 48 distinct days. These are 240 training episodes across formulations, with deliberate reuse of scenario order for comparisons.

| Selection policy | Training days | Critical | High | Total timely | Reward | Overtime hours |
|---|---:|---:|---:|---:|---:|---:|
| Strict CSP | — | 393 | 1,442 | 5,033 | 15,860.52 | 90.96 |
| Shared allocation | 12 | 391 | 1,445 | 5,043 | 15,872.88 | 94.25 |
| Shared allocation | 24 | 391 | 1,445 | 5,043 | 15,872.88 | 94.25 |
| Shared allocation | 48 | 391 | 1,445 | 5,043 | 15,872.88 | 94.25 |
| Shared allocation | 96 | 391 | 1,445 | 5,043 | 15,872.88 | 94.25 |
| Overtime-aware allocation | 24 and 48 | 391 | 1,445 | 5,043 | 15,872.88 | 94.25 |
| Preservation feedback | 24 and 48 | 391 | 1,445 | 5,043 | 15,872.88 | 94.25 |
| Fixed deferral and learned deferral | Fixed and 12/24/48 | 387 | 1,440 | 5,026 | 15,790.41 | 89.18 |

The four common checkpoints had distinct weights and each changed 284 selection batches. The sign of the principal action weights and the prevalent greedy scarcity choice persisted into later training. The overtime training reward charged one point per responder-hour, and the preservation variant added a bounded signed change from the selected coverage and scarcity features. Both changed learning targets and left measured frozen selection outcomes unchanged. In a bounded attribution sample, 149 of 240 next decisions occurred before the previous chosen commitments all resolved, with a median gap of 952 seconds. The median sampled preservation bonus magnitude was 0.03 points compared with 16 points of accumulated raw interval reward. Emergency rewards and overtime were booked once for each committed strict team, with terminal rewards flushed and per-episode accounting matched to independent replay. The code records mean and max TD errors, action counts, reward components, samples of Q-values and signed per-action TD sums.

## Deferral and paired replays

Of 1,600 selected flexible incidents on the eight opportunity-audit days, 1,299 had 600 seconds of post-arrival slack, 1,269 also had 600 seconds of occupation, and 149 met the full rare-skill and near-term replacement rule. Only Medium/Low calls qualify. The single intentional wait lasts at most 120 seconds before the policy reconsiders. Earlier releases, completions or shift events can also dispatch the call, and later ordinary resource competition can still delay it. The eligibility rule uses released incidents and predicted completions of already committed responders.

We replayed the first eligible decision on each of eight predetermined training days with one forced deferral and otherwise strict continuation. All eight deferred targets were timely. Seven branches had identical full-day Critical and total counts. One branch lost four Critical and six timely incidents downstream. These are paired simulated choices with one intervention, not direct estimates of the learned policy's outcome. The raw report also records changes for releases in the following 30 minutes and busy commitments at the end of that window. Paired outcomes were not used as Q-learning training samples.

Frozen deferral reproduced always-defer on selection at all three checkpoints. It intentionally delayed 277 calls, of which five went unhandled. It showed no measurable action-selection advantage. No allocation/deferral combination or second seed was advanced because neither learned family demonstrated a selection advantage under the declared limits.

## Frozen development confirmation

| Policy | Critical | High | Total timely | Common reward | Workload hours | Overtime hours | Operational limits met |
|---|---:|---:|---:|---:|---:|---:|---|
| Strict CSP | 433 | 1,370 | 5,035 | 16,146.17 | 2,141.44 | 87.66 | Yes |
| Fixed scarcity | 453 | 1,362 | 5,050 | 16,354.13 | 2,138.88 | 89.74 | No |
| Fixed spatial scarcity | 456 | 1,367 | 5,044 | 16,386.55 | 2,136.33 | 88.90 | No |
| Fixed deferral | 435 | 1,377 | 5,045 | 16,187.40 | 2,145.28 | 89.21 | Yes |
| Shared allocation, 12 days | 454 | 1,364 | 5,049 | 16,366.23 | 2,136.45 | 89.55 | No |
| Learned deferral, 12 days | 435 | 1,377 | 5,045 | 16,187.40 | 2,145.28 | 89.21 | Yes |

All confirmation policies saw the same 6,460 calls and incurred zero relocation. The shared allocation learner improved Critical counts on 10 days, tied on one and worsened on five. Its mean paired difference was +1.31 Critical calls per day and its median was +1. Fixed spatial scarcity improved on 11 days and worsened on four, and led the learned allocation policy in Critical, High and common reward. The learned deferral policy matched fixed deferral, improving Critical on four days, tying seven and worsening five. It intentionally deferred 298 calls and handled 297 on time. Fixed and learned deferral earned their positive confirmation results after failing selection, so they remain developmental evidence rather than a replacement for the frozen selection. All 240 selection and 96 confirmation rows passed independent plan validation. No held-out scenario was accessed.
