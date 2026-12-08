# Emergency Response System

The project combines Bayesian road estimates, historical HMM traffic estimates, directed route search, and CP-SAT dispatch in a shared simulation engine. The assignments use the same Python code and keep their inputs and outputs separate.

| Location | Contents |
|---|---|
| [Part 1](<Part 1/README.md>) | Original scenarios, saved results, examples, submitted report, and documentation |
| [Part 2](<Part 2/README.md>) | Team baseline and its generator, commands, and validation workflow |
| [Part 2 generator](<Part 2/Generator/README.md>) | Supplied generator and fixed city inputs |
| `Part 2/Generated/` | Local generated incident days, created on demand |
| `Part 2/results/` | Local baseline outputs. Selected results may be kept under `Part 2/results/evaluation/`. |

## Setup

From the repository root, create a Python environment and install the pinned requirements. For example, in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

In the examples below, `python` means the interpreter from that environment.

## Testing

Run either suite from the repository root with the environment active.

```console
python -m unittest discover -s "Part 1/tests" -q
python -m unittest discover -s "Part 2/tests" -q
```

Part 1 covers the original scenarios and single-responder workflow. Part 2 covers skill and shift loading, team dispatch, independent team replay, reporting, the Part 2 CLI, and late admission.

## Part 1

Run `python run.py` and choose **Part 1**, then one of the original scenarios. Press Enter to use strict deadlines and the recommended AI settings, or customize them. The menu saves runs under `Part 1/results/menu/`. Explicit executions default to `Part 1/results/runs/<scenario>/<deadline-mode>/`; pass `--output-dir` to choose another destination. The [Part 1 guide](<Part 1/README.md>) has the original experiments and validation commands.

## Part 2

Run `python run.py` and choose **Part 2**. Select an existing generated day, generate one from a seed, or enter a scenario directory. Each execution saves `plan.json`, `statistics.txt`, and `config.json`. Pass the saved configuration to `python validate_plan.py --config "<path to config.json>"` to replay the plan independently. See the [Part 2 guide](<Part 2/README.md>) for defaults and explicit commands for automated experiments.

The [RL experiment workflow](experiments/README.md) provides one Bash entry point per experiment. Run `bash experiments/experiment6_policy_comparison.sh` to compare the saved models and fixed policies on development validation.

See [LLM_NOTES_2.md](LLM_NOTES_2.md) for the Part 2 implementation decisions and measured results.
