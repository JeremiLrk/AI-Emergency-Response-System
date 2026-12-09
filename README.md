# AI Emergency Response System

The simulator dispatches emergency responders on a city road network. Assignment 1 combines UCS and A*, Bayesian inference for road conditions, an HMM for traffic estimates, and CP-SAT for allocation. Assignment 2 adds multi-skill incidents, responder teams, shifts, dynamic incident releases, overtime, and reproducible incident days. Part 2 supports late-admission learning and a separate proactive responder relocation strategy.

## Set up and run

Python 3.12 is the reference environment. Install the pinned OR-Tools dependency in a virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

On Linux, use `python3.12 -m venv .venv` and `.venv/bin/python`. The interactive menu opens either assignment. The Part 2 recommended settings use strict arrival deadlines, Bayesian roads with a 20% blockage cutoff, and HMM route preferences with up to 5% extra travel for at least 10% lower estimated traffic exposure. Team CP-SAT uses a deterministic work budget of 1.0 per decision. Choose **Customize** or **Allow late** in the menu to change the run.

For a reproducible Part 2 baseline, run the following from the root with the project environment active.

```powershell
python "Part 2/Generator/incident_generator.py" --seed 101 --split training --day 1 --output "Part 2/Generated/Day1"
python run.py "Part 2/Generated/Day1" --part2 --routing-policy bayesian --block-threshold .2 --traffic-policy hmm-bounded --max-extra-fraction .05 --min-exposure-reduction .10 --output-dir "Part 2/results/Day1/strict"
python run.py "Part 2/Generated/Day1" --part2 --routing-policy bayesian --block-threshold .2 --traffic-policy hmm-bounded --max-extra-fraction .05 --min-exposure-reduction .10 --allow-late --output-dir "Part 2/results/Day1/allow-late"
python validate_plan.py --config "Part 2/results/Day1/strict/config.json"
python validate_plan.py --config "Part 2/results/Day1/allow-late/config.json"
```

Each run exports `plan.json`, `statistics.txt` and `config.json` after independent replay. A valid allow-late plan can include missed deadlines. Output configs retain the relevant scenario, routing and deadline settings. Keep the generation command for days generated outside the menu.

## Where to look

| Topic | Location |
| --- | --- |
| Application and validation | [run.py](run.py) and [validate_plan.py](validate_plan.py) |
| Search, Bayesian inference and HMM | [search.py](emergency_response/search.py), [bayesian.py](emergency_response/bayesian.py), [hmm.py](emergency_response/hmm.py), and the routing modules under `emergency_response/` |
| Teams, event simulation and CSP | [team_generation.py](emergency_response/team_generation.py), [simulation.py](emergency_response/simulation.py), [allocation.py](emergency_response/allocation.py), [statistics.py](emergency_response/statistics.py), and [plan_validation.py](emergency_response/plan_validation.py) |
| Late-admission RL | [Strategy package](emergency_response/learning/late_admission/). `allocator.py` offers feasible batches, `learner.py` implements the 61-feature policy, and `training.py` fits or evaluates a checkpoint. |
| Capability allocation study | [Allocation package](emergency_response/learning/allocation/) and [experiment guide](experiments/README.md#capability-allocation). Tests team substitutions without altering strict CSP defaults. |
| Final allocation learning study | [Final study guide](experiments/README.md#final-allocation-learning-study) and [results](<Part 2/results/allocation/final-study/>), including the incremental learning curve and bounded deferral. |
| Allocation RL workload optimization | [Study guide](experiments/README.md#allocation-rl-seed-and-workload-optimization) and [results](<Part 2/results/allocation/robustness/>). |
| Proactive relocation | [Relocation package](emergency_response/learning/relocation/). Strict CSP still handles emergencies. See the [experiment guide](experiments/README.md#proactive-responder-relocation) for the pilot and training gate. |
| Assignment 1 submission | [Part 1](<Part 1/README.md>) contains the report, design and testing notes, original scenarios, and saved results. The historical source is on the `Assignment-1` branch. The current shared source also runs Part 1. |
| Assignment 2 inputs | [Generator instructions and supplied city](<Part 2/Generator/README.md>). Generated copies go under `Part 2/Generated/`. |
| Experiments and results | [Experiment guide](experiments/README.md) lists the commands. [Summaries](<Part 2/results/late_admission/summaries/>), [models](<Part 2/results/late_admission/models/>) and [details](<Part 2/results/late_admission/details/>) contain the saved evidence. |
| LLM disclosure | [Assignment 1](<Part 1/LLM_NOTES.md>) and [Assignment 2](LLM_NOTES_2.md) |

## Tests

From the repository root with the project environment active:

```powershell
python -B -m unittest discover -s "Part 1/tests" -q
python -B -m unittest discover -s "Part 2/tests" -q
```

Part 2 includes lightweight experiment-reporting and checkpoint checks. The experiment scripts also accept `--dry-run` to show the planned work.
