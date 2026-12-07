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

## Output locations

- Generated scenarios in `Part 2/Generated/` and ordinary outputs under `Part 2/results/` are ignored by Git.
- Selected results under `Part 2/results/evaluation/` and artifacts under `Part 2/models/` can be committed later.
- For repeated experiments, use separate output directories and retain the generated source scenarios or their exact generation commands. A rerun in the same directory replaces its outputs.
- Explicit runs may use `--deterministic-work-limit` to change the team solver budget and `--reporting summary` to keep aggregate reporting without retaining detailed decision histories.
