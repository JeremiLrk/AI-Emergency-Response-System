# Experiment 9A — Operational bottlenecks

## Evidence and decision

We replayed all four Experiment 8 policies on the eight development days from seeds 1993 and 2081. Their 32 independently validated runs matched the archived deterministic metrics checked, including on-time and unhandled counts, relocation travel and distance, occupied time, emergency overtime and reward. The archived results contain per-day statistics. Detailed decision observations were collected on replays. The forecasts, generator and policy settings were preserved.

The evidence does not justify implementing Experiment 9B on these trajectories. The release-time audit found four policy–incident cases where a diversion could supply a new timely complete team. All four incidents were eventually on time already. The later-decision audit found three additional earlier-team cases, with no previously unhandled incident gaining a new timely team in the local probe. This is a gate on these development runs and these policies. Different relocation policies, staffing or incident streams could create different opportunities. The diagnostic freezes resources snapshot by snapshot, so it cannot estimate changes that would propagate through an altered dispatch trajectory.

## Why strict CSP missed calls

| Priority | Unhandled | Busy skill provider at some decision | Actual CSP team at some decision | No actual team, half travel gives a team | No actual team, zero travel gives a team |
|---|---:|---:|---:|---:|---:|
| Critical | 237 | 195 | 3 | 92 | 168 |
| High | 201 | 190 | 48 | 81 | 116 |
| Medium | 173 | 171 | 134 | 29 | 33 |
| Low | 91 | 91 | 90 | 1 | 1 |
| Total | 702 | 647 | 275 | 203 | 318 |

All 702 had at least one decision observed from release through deadline. In 599 cases at least one skill with a free reachable provider arrived too late at some observed opportunity. Busy and geographic flags overlapped for 544 incidents. Two incidents encountered a skill with no on-duty provider at some opportunity. No required skill was absent from the population and no free-provider skill was disconnected at the observed opportunities. A further 109 missed incidents never formed a complete team even at zero travel time under observed resource availability. A complete cover exists when the union of timely, dispatchable skill providers covers the required skills. Inclusion-minimal teams remove redundant members. This allocator has no additional team-size or skill incompatibility constraint that makes a complete union infeasible in isolation.

For the 275 incidents that had an actual CSP candidate, there was an opportunity where every candidate shared at least one responder with a competing selected assignment. The archive replay showed no unproven solver result when these missed incidents had candidates. This is a check on the current solver decisions, not a proof of globally optimal scheduling. Busy and shift flags are skill-level evidence, can overlap with other constraints and can change over time. Zero travel and halved travel are offline diagnostics, not physically executable policies.

## Natural movement

Of 2,857 strict-CSP responder assignments, 1,439 crossed district lines. At incident-release samples, the districts with the most calls in the prior 30 minutes averaged 1.21 responders traveling to them, 4.61 already treating there, and 1.72 immediately available locally. Other districts averaged 0.29, 0.88 and 1.45. Road-accessible availability within five minutes of a district representative was about 3.12 in both groups. Emergency work already draws responders toward active districts. Their treatment commitments absorb most of the extra local presence. These are simultaneous associations on the observed trajectory. The detailed files include responder travel origins, destinations, arrival and completion times, and district samples with entry, exit, completion and skill-provider counts.

## Interruption opportunities

| Policy | Moves | Calls released in transit | Matching mover skill | Earlier complete team at release | New timely team at release | Previously unhandled cases gaining a team |
|---|---:|---:|---:|---:|---:|---:|
| Original heuristic | 58 | 79 | 36 | 2 | 1 | 0 |
| Uniform 3×3 | 68 | 96 | 41 | 6 | 2 | 0 |
| Demand-weighted districts | 55 | 58 | 16 | 2 | 1 | 0 |

One earlier-team case at release was Critical, under the uniform grid. The mean potential complete-team savings against finishing the planned relocation first were 23, 44 and 23 seconds among the respective release-time earlier-team cases with a finite comparator. The waits and diversions use shortest directed-road travel on the Bayesian graph and assume the currently dispatchable responders remain available. The final plan would still depend on the HMM path preference, competing incidents, team selection and future availability. The audits also record incidents lying on the remaining route. End-of-shift cases exclude emergency route departures outside an active shift.

## Current movement and what a future implementation would require

- `simulation_models.py` stores a responder's current known node, status, next availability and assignment. At relocation departure, `simulation.py::_relocate` records the full frozen route, marks the mover relocating, clears their stored node and schedules the destination arrival. `_apply` sets their location on arrival and starts cooldown. No intermediate node events are scheduled. Road IDs and graph edge seconds suffice to derive exact next-node times. During a trip the policy has no continuous position to route from.
- Emergency releases enter the event heap. Same-time releases, arrivals and availability changes are applied before allocation. `build_team_candidates` considers dispatchable on-duty responders, gets graph-valid paths with a deadline budget, and constructs complete teams. HMM exposure can affect which feasible route is preferred. The directed road costs and arrival checks determine physical time. CSP chooses disjoint teams by its existing priority and response objectives. A responder marked relocating is excluded.
- Independent validation replays directed edges, timing, duty and workloads. Its version-one sidecar represents full trips to staging sites. Emergency members must depart together in the current plan schema. Its overtime accounting starts emergency work at the recorded departure time and relocation workload uses the actual complete route in the record.
- A physically consistent interruption would let CSP reserve the responder at decision time with an emergency route beginning at the next node and with the current segment remainder included in the team's predicted arrival. A versioned sidecar would link the traversed relocation prefix and diversion time to the emergency assignment, allowing that member to depart from the next node later than other team members. The original destination event would carry a move identity and be ignored if the move had been replaced. Counting the complete prefix through the next node as relocation, and emergency travel from that node onward, avoids duplicate cost and workload. The incident's response clock still starts at release. Continuous diversion would require modeling legal positions and turns within a road, for which the current directed-node router has no interface.

Given the available evidence, prioritize the interaction of scarce on-duty capacity, long travel and competing incidents before using a new RL run. The substantial static travel bound shows that positioning can matter for Critical incidents. It does not show that these specific move policies target those opportunities or that interrupting their existing trips will capture them.
