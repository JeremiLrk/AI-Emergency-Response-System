"""Verify the Part 2 command line, menu and saved run configuration."""

import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run
from emergency_response import cli_menu
from emergency_response.project_paths import PART1_SCENARIOS, PART2_GENERATOR, PROJECT_ROOT


def command(script, *args, **options):
    return subprocess.run([sys.executable, "-B", str(PROJECT_ROOT / script), *map(str, args)],
                          cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60, **options)


def fingerprint(directory):
    return {path.relative_to(directory): sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file() and "__pycache__" not in path.parts}


def controlled_day(destination):
    # Both responders start at the incident. Only their combined skills can
    # cover the call, so there is no plausible singleton replacement.
    shutil.copytree(PART1_SCENARIOS / "Scenario1", destination)
    (destination / "incidents.csv").write_text(
        "incident_id,location,priority,deadline,required_capability,timestamp,time_required\n"
        "I1,N1,Critical,10,First aid;Rescue,0,5\n", encoding="utf-8")
    (destination / "responders.csv").write_text(
        "responder_id,type,start_location,capabilities,availability,time_until_available\n"
        "R1,Ambulance,N1,First aid,Available,0\n"
        "R2,FireTruck,N1,Rescue,Available,0\n", encoding="utf-8")
    (destination / "shifts.csv").write_text(
        "responder_id,shift_start,shift_end\nR1,0,60\nR2,0,60\n", encoding="utf-8")
    return destination


class Part2CLITests(unittest.TestCase):
    def test_complete_generated_day_in_both_deadline_modes(self):
        # Generate once and use the same CSVs for both full runs. Re-open each
        # plan separately with both saved config and explicit replay options.
        """Generate a complete day, run it in strict and allow-late modes, and validate both exported plans."""
        original = fingerprint(PART2_GENERATOR.parent)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            day = root / "day"
            command(PART2_GENERATOR, "--seed", 101, "--day", 1, "--output", day, check=True)
            before = fingerprint(day)
            routing = ["--routing-policy", "bayesian", "--block-threshold", ".2"]
            options = ["--part2", *routing, "--traffic-policy", "hmm-bounded",
                       "--max-extra-fraction", ".05", "--min-exposure-reduction", ".10"]
            totals = {}
            for mode, flags in (("strict", []), ("late", ["--allow-late"])):
                with self.subTest(mode=mode):
                    out = root / mode
                    result = json.loads(command("run.py", day, *options, *flags,
                                                "--output-dir", out, check=True).stdout)
                    config = json.loads((out / "config.json").read_text())
                    self.assertEqual(config["assignment_part"], 2)
                    self.assertEqual(config["deterministic_work_limit"], 1)
                    self.assertEqual(config["strict_deadlines"], mode == "strict")
                    self.assertEqual(config["traffic_policy"], "hmm-bounded")
                    self.assertEqual(config["max_extra_fraction"], .05)
                    self.assertEqual(config["blocked_threshold"], .2)
                    self.assertEqual((out / config["scenario_directory"]).resolve(), day.resolve())
                    saved = json.loads(command("validate_plan.py", "--config",
                                               out / "config.json", check=True).stdout)
                    explicit = json.loads(command("validate_plan.py", day, out / "plan.json",
                                                   "--part2", *routing, *flags, check=True).stdout)
                    self.assertTrue(saved["valid"])
                    self.assertEqual(saved, explicit)
                    self.assertEqual(saved["statistics"], result["statistics"])
                    self.assertEqual(saved["statistics"]["total_incidents"], 369)
                    self.assertEqual(saved["statistics"]["unhandled"], len(saved["unhandled_incident_ids"]))
                    self.assertTrue((out / "statistics.txt").is_file())
                    totals[mode] = saved["statistics"]
            self.assertEqual(totals["strict"]["handled"], totals["strict"]["deadlines_met"])
            self.assertGreater(totals["late"]["handled"], totals["late"]["deadlines_met"])
            repeat = root / "repeat"
            command("run.py", day, *options, "--reporting", "summary",
                    "--output-dir", repeat, check=True)
            self.assertEqual((repeat / "plan.json").read_bytes(), (root / "strict/plan.json").read_bytes())
            self.assertEqual(fingerprint(day), before)
        self.assertEqual(fingerprint(PART2_GENERATOR.parent), original)

    def test_validator_rejects_an_incomplete_guaranteed_team(self):
        # This fixture necessarily exports two member rows. Removing just one
        # must fail independent replay, rather than count as an omitted call.
        """Check that validator rejects an incomplete guaranteed team."""
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            day = controlled_day(root / "day")
            out = root / "run"
            command("run.py", day, "--part2", "--output-dir", out, check=True)
            rows = json.loads((out / "plan.json").read_text())
            self.assertEqual({row["responder_id"] for row in rows}, {"R1", "R2"})
            self.assertEqual(len(rows), 2)
            damaged = root / "incomplete.json"
            damaged.write_text(json.dumps(rows[:1]), encoding="utf-8")
            invalid = command("validate_plan.py", day, damaged, "--config", out / "config.json")
            self.assertEqual(invalid.returncode, 1, invalid.stderr)
            self.assertEqual([issue["code"] for issue in json.loads(invalid.stdout)["errors"]],
                             ["capability"])

    def test_zero_scheduled_duty_exports_a_valid_empty_plan(self):
        # The CLI must report undefined utilization, not 0% or divide by zero.
        """Check that zero scheduled duty exports a valid empty plan."""
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            day = controlled_day(root / "day")
            (day / "shifts.csv").write_text("responder_id,shift_start,shift_end\n", encoding="utf-8")
            out = root / "run"
            result = json.loads(command("run.py", day, "--part2", "--output-dir", out, check=True).stdout)
            self.assertEqual(json.loads((out / "plan.json").read_text()), [])
            self.assertIsNone(result["statistics"]["workload"]["utilization_percent"])
            self.assertEqual(result["statistics"]["unhandled"], 1)
            self.assertIn("Scheduled-duty utilization: N/A", (out / "statistics.txt").read_text())
            command("validate_plan.py", "--config", out / "config.json", check=True)

    def test_cli_rejects_missing_rosters_and_conflicting_settings(self):
        # Explicit modes must reject unsupported switches, and saved config
        # cannot silently mix with manually supplied replay settings.
        """Check that command line rejects missing rosters and conflicting settings."""
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            day = controlled_day(root / "day")
            out = root / "run"
            command("run.py", day, "--part2", "--output-dir", out, check=True)
            bad = command("validate_plan.py", "--config", out / "config.json", "--allow-late")
            self.assertEqual(bad.returncode, 2)
            self.assertIn("already specifies", bad.stderr)
            bad = command("run.py", day, "--part2", "--allocator", "nearest")
            self.assertEqual(bad.returncode, 2)
            self.assertIn("team CP-SAT", bad.stderr)
            (day / "shifts.csv").unlink()
            bad_run = command("run.py", day, "--part2", "--output-dir", root / "bad")
            bad_replay = command("validate_plan.py", "--config", out / "config.json")
            self.assertEqual((bad_run.returncode, bad_replay.returncode), (2, 2))
            self.assertIn("shifts.csv", bad_run.stderr)
            self.assertIn("shifts.csv", bad_replay.stderr)
            self.assertFalse((root / "bad/plan.json").exists())

    def test_interactive_menu_selects_existing_day_and_custom_settings(self):
        # Exercise the menu with an existing generated-style folder. The saved
        # config should reflect custom choices, including the late deadline mode.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            generated, results = root / "generated", root / "results"
            controlled_day(generated / "fixture")
            with (
                patch("sys.argv", ["run.py"]),
                patch("builtins.input", side_effect=["2", "1", "2", "2", "2", "0.75"]),
                patch.object(cli_menu, "PART2_GENERATED", generated),
                patch.object(run, "PART2_GENERATED", generated),
                patch.object(run, "PART2_RESULTS", results),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                run.main()
            config = json.loads((results / "fixture/allow-late/config.json").read_text())
            self.assertFalse(config["strict_deadlines"])
            self.assertEqual(config["routing_policy"], "baseline")
            self.assertEqual(config["deterministic_work_limit"], .75)
            self.assertIn("Finished 1 of 1 incidents", stdout.getvalue())

    def test_interactive_menu_generates_a_day_with_recommended_defaults(self):
        # The menu calls the supplied generator. Its defaults produce a runnable
        # scenario and the generation settings are saved with the run.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            generated, results = root / "generated", root / "results"
            with (
                patch("sys.argv", ["run.py"]),
                patch("builtins.input", side_effect=["2", "", "", "", "", ""]),
                patch.object(cli_menu, "PART2_GENERATED", generated),
                patch.object(run, "PART2_GENERATED", generated),
                patch.object(run, "PART2_RESULTS", results),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run.main()
            day = "training-seed42-day0"
            self.assertTrue((generated / day / "incidents.csv").is_file())
            config = json.loads((results / day / "strict/config.json").read_text())
            self.assertEqual(config["generation"], {"seed": 42, "day": 0, "split": "training", "demand_scale": 1.0})
            self.assertEqual(config["routing_policy"], "bayesian")
            self.assertEqual(config["traffic_policy"], "hmm-bounded")
            self.assertTrue(config["strict_deadlines"])
