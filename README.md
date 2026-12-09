# AI Emergency Response System

[GitHub repository](https://github.com/JeremiLrk/AI-Emergency-Response-System) · [Experiment guide](experiments/README.md) · [Assignment 2 LLM disclosure](LLM_NOTES_2.md)

Assignment 1 combines UCS and A*, Bayesian road inference, HMM traffic estimates, and CP-SAT dispatch. Assignment 2 adds multi-skill incidents and inclusion-minimal teams, tracks free and on-duty status separately, releases generated incidents during simulation, and independently validates exported plans.

**Recommended default:** adapted strict CSP. **Selected learned reference:** [learned-shared-common-12.json](<Part 2/results/allocation/final-study/models/learned-shared-common-12.json>). The learner chooses among feasible team substitutions. Its normal-load aggregate gains varied across days and workloads. It did not consistently outperform both deterministic heuristics or satisfy every operational limit.

## Installation and application

Run these commands from the repository root with Python 3.12. On Windows, create the environment with `py -3.12 -m venv .venv` and use `.venv/Scripts/python.exe` in place of `.venv/bin/python`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

The menu opens either assignment. The scripts use the shared virtual environment and Bash. The full frozen report also uses Gnuplot for figures.

## Generate a scenario and compare both Assignment 2 policies

Choose a new output directory for each run.

```bash
.venv/bin/python "Part 2/Generator/incident_generator.py" --seed 101 --split training --day 1 --output "Part 2/Generated/Demo"
.venv/bin/python run.py "Part 2/Generated/Demo" --part2 --routing-policy bayesian --block-threshold .2 --traffic-policy hmm-bounded --max-extra-fraction .05 --min-exposure-reduction .10 --output-dir "Part 2/Generated/DemoStrict" > "Part 2/Generated/DemoStrict.json"
.venv/bin/python validate_plan.py --config "Part 2/Generated/DemoStrict/config.json"
.venv/bin/python -m experiments.allocation.reference evaluate --scenario "Part 2/Generated/Demo" --output "Part 2/Generated/DemoFrozen"
```

The baseline exports a plan and routing configuration for independent replay. The frozen command restores its training-only preprocessing inputs from tracked manifests, verifies their fingerprints and the checkpoint hash, and writes an independently validated plan and metrics.

## Reproduce the selected checkpoint and primary evaluation

```bash
.venv/bin/python -m experiments.allocation.reference reproduce --output "Part 2/Generated/RebuiltCheckpoint"
bash experiments/allocation/run.sh --generalization --workers 4 --reproduce
```

The first command trains only the retained 12-day prefix of the planned 96-day run and checks the rebuilt checkpoint byte-for-byte. The second reproduces the four-policy comparison on 112 normal and shifted-workload days and the separate eight-day seed-73 archive cohort. Seed 73 has already been evaluated. The reproduction writes a new results directory.

## Tests and evidence

```bash
.venv/bin/python -B -m unittest discover -s "Part 1/tests" -q
.venv/bin/python -B -m unittest discover -s "Part 2/tests" -q
```

- [Assignment 1 materials and original scenarios](<Part 1/README.md>)
- [Assignment 2 incident generator](<Part 2/Generator/README.md>)
- [Exact allocation RL derivation](experiments/README.md#retained-allocation-model)
- [Primary generalization results](<Part 2/results/allocation/generalization/summary.csv>) and [fresh robustness confirmation](<Part 2/results/allocation/robustness/summary.csv>)
- Historical results and checkpoints for [late admission](<Part 2/results/late_admission/>), [relocation](<Part 2/results/relocation/>) and [allocation](<Part 2/results/allocation/>)
- [Assignment 1 LLM disclosure](<Part 1/LLM_NOTES.md>) and [Assignment 2 LLM disclosure](LLM_NOTES_2.md)

The separate Assignment 2 report is limited to four content pages, with an additional LLM disclosure page permitted. Put the GitHub link prominently in the report.
