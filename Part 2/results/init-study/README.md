# Paired initialization study

The comparison uses 16 training days and four validation days at normal demand, generator seed 137, and learner seeds 31 and 57. Both arms use the existing reward table, exact on-time batch, three actions, learning rate 0.003, constant epsilon 0.35, ordered ties, and 0.03 optional solver allowance. Optimism adds one normalized unit to each optional action bias. The study uses only training and validation.

Each fit loads one allocation episode at a time using the production simulator. Each training plan passes the runner's independent replay before its metrics are retained. The validation runner may reuse a validated trace only if the model selects the same greedy action at every decision. A divergent policy runs a complete simulation and exports a new plan. The trace cache is a generated intermediate under `Part 2/Generated/`.

## Reproduce from the repository root

Use the environment from the project README. If the generated inputs are absent, create them with the supplied generator. Use a fresh output directory for reproduction.

```powershell
python "Part 2/Generator/incident_generator.py" --seed 137 --training 16 --validation 4 --output "Part 2/Generated/InitStudy"

$studyOutput = "Part 2/results/init-study-reproduction"
$common = @(
  "--days", "Part 2/Generated/InitStudy",
  "--output", $studyOutput,
  "--cache", "Part 2/Generated/InitStudyCache"
)
python study_dispatch.py @common reference
foreach ($seed in 31, 57) {
  foreach ($initial in "zero", "optimistic") {
    python study_dispatch.py @common fit --seed $seed --initial $initial --round 1
  }
}
python study_dispatch.py @common validate
foreach ($seed in 31, 57) {
  foreach ($initial in "zero", "optimistic") {
    python study_dispatch.py @common fit --seed $seed --initial $initial --round 2
  }
  python study_dispatch.py @common validate
  if ($seed -eq 31) {
    Copy-Item -LiteralPath "$studyOutput/comparison-after-round-2.json" -Destination "$studyOutput/comparison-seed31-continuation.json"
  }
}
```

The round artifacts record both RNG seeds. The day-order seed is the specified learner seed plus twice the number of completed training rounds. The next integer is reserved for exploration. The second round carries forward the previous weights and starts each day with a fresh simulator. Both initializations use the same day order and random seeds.

## Artifacts

- [First-round comparison](comparison-after-round-1.json), [seed-31 continuation](comparison-seed31-continuation.json), and [final comparison](comparison.json) contain the per-day priority outcomes, rewards, action counts, validation Q summaries, and checkpoint eligibility.
- `zero-31/`, `zero-57/`, `optimistic-31/`, and `optimistic-57/` contain the training configuration, input fingerprints, weights and full training diagnostics for each run.
- [Primary selection](primary_model.json) follows the Critical floor. [Best eligible trained checkpoint](best_eligible_trained.json) and [best trained by reward](reward_best_trained.json) exclude the untrained preserve checkpoint. Exact ties between configurations use the earlier round, then zero initialization, then the smaller learner seed.
- `reference/` contains the three matched fixed-policy exports and measurements. Replay any saved plan with `python validate_plan.py --config "<path to config.json>"` after generating the inputs above.
- `candidate-plans/` contains the live second-round validation runs. [Verification](verification.txt) lists each independent CLI replay. `recommended-validation/` contains a fresh validation run of the saved recommendation on Scenario20.

## Selected checkpoints

Use [the best eligible trained checkpoint](best_eligible_trained.json) for a future frozen comparison. It is the zero-start seed-31 model from the first training round. On validation it matched preserve's 88 on-time Critical cases and 3,899 points. The existing primary rule kept preserve.

[The best reward-only trained checkpoint](reward_best_trained.json) is the same fit after the second training round. Its 4,041.50 points and 201 unhandled calls compare with 3,899 points and 358 unhandled for preserve, while its count of on-time Critical cases fell to 86. Keep its result separate from the primary criterion.
