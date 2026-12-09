"""Independently validate an assignment-format plan against original scenario files."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from emergency_response.loaders import load_scenario
from emergency_response.plan_validation import load_plan, validate_plan
from emergency_response.relocation import RelocationSettings


def main():
    """Read original scenario and strict JSON, report independent replay and exit.

    Parameters: CLI scenario/plan paths, original routing-policy/threshold, and
        --allow-late only for explicitly permitted experimental late plans.
        --config reads the saved run settings; positional paths may override its defaults.
    Preconditions: readable original inputs; use the same travel assumptions as
        generation (printed in statistics.txt). No OR-Tools dependency is needed.
    Postconditions: prints JSON validation report, exits0 for policy-valid,1 for
        invalid plan,2 for file/configuration errors. Never writes/replans anything.
        Validity is separate from deadlines/coverage/performance/actual road truth.
    """
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?")
    parser.add_argument("plan", nargs="?")
    parser.add_argument("--part2", action="store_true", help="Validate a synchronized team plan")
    parser.add_argument("--config", type=Path, help="Read settings from an exported config.json")
    parser.add_argument("--routing-policy",choices=("baseline","bayesian"))
    parser.add_argument("--block-threshold",type=float)
    parser.add_argument("--allow-late",action="store_true")
    args=parser.parse_args()
    try:
        settings = sidecar = None
        if args.config is None:
            if args.scenario is None or args.plan is None:
                parser.error("Provide scenario and plan paths, or --config")
            directory, plan_path = args.scenario, args.plan
            part2, strict = args.part2, not args.allow_late
            routing, cutoff = args.routing_policy or "baseline", args.block_threshold
        else:
            if args.part2 or args.routing_policy is not None or args.block_threshold is not None or args.allow_late:
                parser.error("--config already specifies the assignment, routing and deadline settings")
            saved = load_plan(args.config)
            if not isinstance(saved, dict):
                raise ValueError("config.json must contain a JSON object")
            part = saved.get("assignment_part")
            reference = saved.get("scenario_directory")
            strict = saved.get("strict_deadlines")
            routing = saved.get("routing_policy")
            if (type(part) is not int or part not in (1, 2)
                    or not isinstance(reference, str) or not reference.strip()
                    or not isinstance(strict, bool) or routing not in ("baseline", "bayesian")):
                raise ValueError("config.json is missing valid assignment, scenario, routing or deadline settings")
            part2 = part == 2
            cutoff = saved.get("blocked_threshold")
            directory = args.scenario or args.config.parent / reference
            plan_path = args.plan or args.config.with_name("plan.json")
            if "relocation" in saved:
                settings = RelocationSettings(**saved["relocation"])
                sidecar = load_plan(args.config.with_name("relocations.json"))
        report = validate_plan(load_scenario(directory, part2=part2), load_plan(plan_path),
                               routing_policy=routing, blocked_threshold=cutoff,
                               strict_deadlines=strict, team_plan=part2, relocation_settings=settings, relocations=sidecar)
    except (OSError,ValueError,TypeError) as error:
        parser.error(str(error))
    print(json.dumps(asdict(report),indent=2,allow_nan=False))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
