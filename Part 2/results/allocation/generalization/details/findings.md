# Frozen allocation generalization and workload robustness

The fixed checkpoint passed the pre-existing eligibility limits on 64 normal-workload days when pooled, with 73 more Critical, 29 more High and 114 more timely incidents overall than strict CSP. It added 11.51 overtime hours (+2.97%) and reduced workload by 38.12 responder-hours. The Critical gain was concentrated in two seeds. The policy was eligible on two of four seeds individually and on none of the three shifted workloads. Under the reserved holdout it improved timely outcomes and reward but added 15.78% overtime.

## Results at normal workload

| Policy | Critical timely | High timely | Total timely | Reward | Overtime h |
|---|---:|---:|---:|---:|---:|
| Strict CSP | 1,765 | 5,450 | 20,125 | 64,656.41 | 387.19 |
| Fixed scarcity | 1,813 | 5,485 | 20,214 | 65,358.19 | 395.62 |
| Fixed spatial scarcity | 1,808 | 5,495 | 20,211 | 65,324.48 | 391.04 |
| Frozen RL | 1,838 | 5,479 | 20,239 | 65,630.65 | 398.70 |

Each policy saw the same 25,833 incidents. RL gained +1.97, +0.41 and +0.44 percentage points in Critical, High and overall timeliness against strict. Across seeds 3407, 3433, 3461 and 3491, its Critical count differences versus strict were 0, +39, −1 and +35. Total timeliness rose on every seed. Relative to the two fixed policies, RL had higher aggregate Critical timeliness, total timeliness and reward, with lower High timeliness and higher overtime.

| Reference | Critical wins/ties/losses | High wins/ties/losses | Total wins/ties/losses | Reward wins/ties/losses |
|---|---:|---:|---:|---:|
| Strict CSP | 40/5/19 | 29/7/28 | 42/4/18 | 42/0/22 |
| Fixed scarcity | 24/22/18 | 18/25/21 | 27/21/16 | 30/12/22 |
| Fixed spatial scarcity | 20/29/15 | 10/40/14 | 17/36/11 | 22/26/16 |

The median paired Critical gain was +1 against strict and zero against either fixed policy. See the paired summary for mean and median differences, pooled rates, workload and overtime comparisons.

## Workload shifts

| Workload | RL minus strict Critical | High | Total timely | Reward | Overtime change |
|---|---:|---:|---:|---:|---:|
| 0.75 | +13 | −10 | +4 | +114.15 | −5.34% |
| 1.00 | +73 | +29 | +114 | +974.24 | +2.97% |
| 1.25 | −7 | +25 | +33 | +32.74 | +5.66% |
| 1.50 | −23 | +10 | +5 | −205.00 | −4.89% |

The Critical rate changes were +1.85, +1.97, −0.60 and −1.72 percentage points in workload order. These comparisons use each workload's own strict baseline. Normal workload uses 64 days and other workloads use 16. The workload multiplier changes the generated stream even for matching seed/day indices.

## Choices and interventions

At normal workload there were 1,259 genuine choices, with action labels strict/scarce/spatial selected 12/1,110/137 times. Actual batches matched fixed scarcity on 1,120 decisions and spatial on 1,200. Among 198 genuine states where the fixed batches differed, RL matched the spatial batch 139 times and the scarcity batch 59 times. A strict label can coincide with a fixed policy's batch. The strict/scarcity/spatial label proportions stayed near 1%/89%/10% as workload changed. These diagnostics compare candidate batches from identical RL states, including after the separate full-day policy trajectories have diverged.

Within ordinary days, the mean Critical gain against strict was +1.03 in the upper half of the mean busy fraction, versus +1.25 in the lower half. With more last-provider skills it was +0.94 versus +1.34. Under higher forecast concentration it was +1.28 versus +1.00. With more candidate substitutions it was +1.09 versus +1.20. These are exploratory associations measured on decisions the policy actually encountered. They do not establish which states caused the benefit.

* Favorable example, seed 3491 Scenario10 and Medium incident I161 at simulated second 16,797. The strict batch at the same state selected R18/R8. RL selected R12/R8 with the same arrival time, leaving R18 available for Pumping operations and Rescue. Critical I170 was timely with R18/R3 under RL and missed under the single-choice intervention that used the strict team on I161. Subsequent choices in both branches used frozen RL.
* Unfavorable example, seed 3407 Scenario13 and High incident I192 at second 17,276.23. The strict batch at the same state selected R22/R8. RL selected R22/R3 with the same arrival time, leaving R8 available for CPR, First aid and Medical emergency. Restoring the strict team just at that decision made later Critical I245 timely with R4. It was missed in the unmodified RL trajectory. The preserved responder need not appear directly in a later incident for a team substitution to change the trajectory.

The examples were retrospectively chosen from favorable and unfavorable days and do not estimate the average causal effect. Fifteen interventions were independently validated. Twelve changed at least one incident's timeliness. Later shifts in decisions can amplify a one-choice intervention.

## Reserved holdout, evaluated after freezing

| Policy | Critical timely | High timely | Total timely | Reward | Overtime h |
|---|---:|---:|---:|---:|---:|
| Strict CSP | 215 | 670 | 2,457 | 7,880.90 | 46.19 |
| Fixed scarcity | 215 | 703 | 2,483 | 8,003.27 | 51.46 |
| Fixed spatial scarcity | 219 | 697 | 2,481 | 8,024.95 | 54.10 |
| Frozen RL | 224 | 694 | 2,479 | 8,069.26 | 53.48 |

The eight reserved days contained 3,233 calls. Compared with strict, RL gained nine Critical, 24 High and 22 timely overall, and gained 1.93 percentage points in pooled Critical timeliness. Its Critical count won six days, tied one and lost one. RL led both fixed policies in Critical timeliness and reward, while both fixed policies led it in High and total timeliness. All challengers exceeded the 5% overtime limit. The overtime increase occurred on each held-out day for RL versus strict. These eight days provide separate evidence for a Critical benefit with a resource trade-off. The high-load losses and seed variation leave strict CSP as the robustness default.

## Verification

The 112 non-reserved scenarios and eight holdout scenarios yielded 480 independent plan validations. Every scenario used identical fingerprints and priority counts across its policies. The frozen weights were checked after every learned run and the generator hashes matched before and after the evaluation. The eight-worker evaluation took 128.5 seconds, with a cold four-policy day benchmark of 5.26 seconds. All 184 Part 2 tests passed. The main and paired CSVs use raw seconds and explicitly named rate fields. Figures are under the sibling figures directory.
