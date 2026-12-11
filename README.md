# AI Emergency Response System

[GitHub](https://github.com/JeremiLrk/AI-Emergency-Response-System) · [Offline experiment overview](docs/experiments/index.html) · [Experiment guide](experiments/README.md) · [Assignment 2 LLM notes](docs/llm/LLM_NOTES_2.md)

Assignment 1 combines UCS and A*, Bayesian road inference, HMM traffic estimates and CP-SAT dispatch. Assignment 2 adds multi-skill incidents and inclusion-minimal teams, tracks free and on-duty status separately, releases generated incidents during simulation and independently validates exported plans.

The selected Assignment 2 learning component is [shared-feature approximate Q-learning](<Part 2/results/allocation/final-study/models/learned-shared-common-12.json>). It chooses among the original strict CSP batch and two feasible team substitutions that preserve scarce skills or spatial coverage. All three alternatives serve the same current incidents within their deadlines. Strict CSP and the two fixed policies are comparison methods. The learner's aggregate gains vary by day and demand, and some cohorts exceed the overtime limit.

## Install and open the menu

Run commands from the repository root with Python 3.12. On Windows, use `py -3.12 -m venv .venv` and replace `.venv/bin/python` with `.venv/Scripts/python.exe`. The experiment launchers use Bash or Git Bash. Gnuplot is needed only for reports that regenerate figures.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

## How to run with the interactive menu

Run `.venv/bin/python run.py` from the repository root. At **Choose assignment**, enter **1** for Part 1, **2** for Part 2, or **0** to exit. When a prompt shows a default in brackets, press **Enter** to accept it. Follow the label next to **0** at each menu. In the Part 2 chooser it usually means **Back**, while in the baseline settings it exits.

### Part 1 — Run one of the supplied scenarios

Choose **1**, **2**, or **3** to open the corresponding scenario under `Part 1/Scenarios/`. Then choose the **Deadline mode** and **AI settings** described below. Once those choices are set, the simulation runs and the program exits. Results are saved under `Part 1/results/menu/ScenarioN/`, with a separate `allow-late/` subdirectory for late mode.

### Part 2 — Generate, run, compare, or view results

| Key | Menu choice | What happens |
|---|---|---|
| **g** | Quick simulation | Enter a generator seed and a zero-based training day index. The defaults are seed `42` and day `0` at normal demand `1.0`. The program reuses that day if it already exists, or generates it, then asks for the baseline settings and runs once. This is the default Part 2 choice. |
| **1** | Load a day and run the baseline | Browse previously generated days, then choose the baseline settings. |
| **2** | Generate a new day | Choose **Training**, **Validation**, or **Evaluation**, then enter a seed, zero-based day index, and demand multiplier between `0.25` and `2.0`. The defaults are training, seed `42`, day `0`, and normal demand `1.0`. This creates scenario files under `Part 2/Generated/Interactive/` and returns to the menu. The split selects the generator’s random stream. It does not start training or evaluation. |
| **3** | Run or compare allocation methods on one day | Choose a scenario source and one or all of the four allocation methods described below. |
| **4** | View saved experiment results | Choose **1** for the report’s 64-day normal-demand comparison, **2** for the different demand levels and the previously evaluated seed-73 cohort, or **3** for the additional robustness confirmation. The table shows absolute timely incident counts and overtime in responder-hours. This reads saved CSVs and returns to the menu. |
| **p** | Load a scenario directory with baseline settings | Enter a path to the folder containing the scenario files, including `incidents.csv` and `shifts.csv`. Then select the baseline settings. |
| **0** | Return to assignment menu | Go back to the Part 1 and Part 2 choice. |

**Browse generated days.** Choose a dataset group and optionally type a filter such as `3433`, `validation`, or `load-1.00`. Select a matching batch and enter its folder number, for example **1** for `Scenario1`. The folder number starts at one. The generator day index starts at zero within each split. Small sets of standalone days are listed directly. You can also choose **Enter a scenario directory** when offered. On a fresh checkout, use **2** to create a day if none exist locally.

**Run or compare allocation methods (option 3).** At **Scenario source**, choose **1** to browse generated days, **2** to enter a scenario directory, or **3** to generate a day and immediately use it. Then choose the method:

| Key | Method | Allocation |
|---|---|---|
| **1** | Strict CSP | Uses the original team allocator and only dispatches teams that can meet the deadline. |
| **2** | Fixed scarcity | Can substitute a feasible team to preserve responders who provide rare skills. |
| **3** | Fixed spatial | Can substitute a feasible team to preserve scarce skills and access to likely Critical calls. |
| **4** | RL | Uses the saved learner to choose among the available strict, scarcity, and spatial alternatives. The weights stay frozen. |
| **5** | Compare all four | Runs all four independently on the same day with the study settings and prints their results together. This is the default method choice. |

Option **3** uses strict deadlines and the recorded study settings for every method. Each run writes an independently validated plan per method and a `metrics.json` file in a new directory under `Part 2/Generated/InteractiveRuns/`, then returns to the Part 2 menu.

**Example from a fresh checkout.** To compare all four methods on a new day, select **2** for Part 2, **3** to compare, and **3** to generate the scenario. Press **Enter** at the four generation prompts to use the defaults, then choose **5** to compare. To read the published table without running a simulation, select **2 → 4 → 1** from the assignment menu. The [offline experiment overview](docs/experiments/index.html) shows the report tables and model weights. Under [Saved CSV tables](docs/experiments/index.html#tables), all 68 saved Part 2 result tables are organized by experiment family. Choose a table to browse it page by page or open its original file. Open the HTML directly from your local checkout.

### Baseline settings — Part 1 and Part 2 options g, 1, and p

1. **Deadline mode.** Choose **1 (Strict)** to assign only when the responder or complete team can reach the incident by its deadline. Choose **2 (Allow late)** to permit feasible assignments after the deadline and report them as late.
2. **AI settings.** Choose **1 (Recommended settings)** to use Bayesian road estimates with a `0.20` blockage cutoff and bounded HMM detours. A detour can add up to `0.05` (5%) travel time and must reduce estimated traffic exposure by at least `0.10` (10%). The allocator is CP-SAT with a `2.0`-second solver limit in Part 1 and a `1.0` deterministic work allowance in Part 2. Choose **2 (Customize)** to set the options below.

| Custom prompt | Choices |
|---|---|
| **Road estimates** | **1 (Bayesian)** estimates road status and asks for a blockage cutoff between `0` and `1`. Roads at or above the cutoff are excluded. **2 (All-open baseline)** uses the original road travel times and skips the Bayesian and traffic prompts. |
| **Traffic preference** (Bayesian only) | **1 (HMM with bounded detours)** asks for maximum extra travel and minimum exposure reduction as fractions between `0` and `1`. **2 (HMM for equal-time routes)** uses traffic exposure to break ties between routes with the same estimated travel time. **3 (Shortest estimated route)** uses Bayesian travel times alone. |
| **Allocator** (Part 1 only) | **1 (CP-SAT)** asks for the solver time limit in seconds. **2 (Nearest responder)** greedily assigns the shortest-travel feasible responder–incident pairs. |
| **Team CP-SAT deterministic work allowance** (Part 2 only) | Set the solver’s work budget per decision. The default is `1.0` work units. This is a solver budget measured in work units. |

The Part 2 baseline saves results under `Part 2/results/<scenario path>/strict/` or `allow-late/` and prints the output location. For a scenario outside `Part 2/Generated/`, it uses the scenario folder name in that path. After a baseline run, the program exits.

## Run Assignment 2 from the command line

Generate one day, simulate the adapted strict baseline, validate its exported plan and run the retained frozen learner. Choose new output paths for repeated runs.

```bash
.venv/bin/python "Part 2/Generator/incident_generator.py" --seed 101 --split training --day 1 --demand-scale 1.0 --output "Part 2/Generated/Demo"
.venv/bin/python run.py "Part 2/Generated/Demo" --part2 --routing-policy bayesian --block-threshold .2 --traffic-policy hmm-bounded --max-extra-fraction .05 --min-exposure-reduction .10 --output-dir "Part 2/Generated/DemoStrict"
.venv/bin/python validate_plan.py --config "Part 2/Generated/DemoStrict/config.json"
.venv/bin/python -m experiments.allocation.reference evaluate --scenario "Part 2/Generated/Demo" --output "Part 2/Generated/DemoFrozen"
```

The frozen command restores the training-only preprocessing inputs from tracked manifests and verifies the checkpoint hash before evaluating. The [primary 64-day evaluation](docs/experiments/index.html#final) shows the timely Critical, High and total incident counts and overtime for all four methods.

## Reproduce the selected model and evaluation

```bash
.venv/bin/python -m experiments.allocation.reference reproduce --output "Part 2/Generated/RebuiltCheckpoint"
bash experiments/allocation/run.sh --generalization --workers 4 --reproduce
```

The first command rebuilds the retained 12-day checkpoint and verifies the exact saved bytes. The second runs the full four-policy comparison on 112 normal and shifted-demand days and separately replays the eight previously evaluated seed-73 days. Both commands keep the historical evidence. See the [experiment guide](experiments/README.md) for all historical commands, cohorts and settings.

## Tests and source

```bash
.venv/bin/python -B -m unittest discover -s "Part 1/tests" -q
.venv/bin/python -B -m unittest discover -s "Part 2/tests" -q
```

| Location | Contents |
|---|---|
| [Part 1](<Part 1/README.md>) | Original scenarios, design guide and tests |
| [Part 2 generator](<Part 2/Generator/README.md>) | Fixed city and reproducible incident generation |
| [emergency_response](emergency_response/) | Routing, inference, allocation, simulation, independent replay and learners |
| [Retained model derivation](experiments/README.md#retained-allocation-model) | Ten feature definitions, learning equations, exact settings and fitting manifest |
| [Experiment archives](<Part 2/results/>) | Historical CSVs, models, figures and validation evidence |
| [LLM collaboration notes](docs/llm/) | [Assignment 1](docs/llm/LLM_NOTES.md) and [Assignment 2](docs/llm/LLM_NOTES_2.md) |
