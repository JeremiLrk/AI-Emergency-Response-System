"""Test Assignment 2 skill parsing and shift inputs."""

from math import inf, nextafter
from pathlib import Path
import shutil
import tempfile
import unittest

from emergency_response.loaders import load_scenario
from emergency_response.models import Incident, Shift
from emergency_response.project_paths import PART1_SCENARIOS as SCENARIOS


class Part2LoadingTests(unittest.TestCase):
    def setUp(self):
        # Give each test its own scenario copy so fixture edits stay isolated.
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "scenario"
        shutil.copytree(SCENARIOS / "Scenario1", self.directory)
        self.write_shifts("R1,0,20\nR2,0,20\n")

    def write_shifts(self, rows):
        # Keep the real CSV schema and let each test supply its own roster rows.
        (self.directory / "shifts.csv").write_text(
            "responder_id,shift_start,shift_end\n" + rows, encoding="utf-8"
        )

    def write_incident_skills(self, skills):
        # Hold all other fields fixed so only the skill list changes.
        (self.directory / "incidents.csv").write_text(
            "incident_id,location,priority,deadline,required_capability,timestamp,time_required\n"
            f"I1,N4,High,80,{skills},0,10\n",
            encoding="utf-8",
        )

    def test_direct_incident_skill_view_trims_whitespace_and_ignores_order(self):
        # Direct construction bypasses the CSV loader. The skill view still normalizes
        # whitespace and order without changing the original stored string.
        """Check that direct incident skill view trims whitespace and ignores order."""
        for value in (" Rescue ; First aid ", "First aid;Rescue"):
            with self.subTest(value=value):
                incident = Incident("I1", "N4", "High", 80.0, value, 0.0, 10.0)
                self.assertEqual(incident.required_capabilities, frozenset({"Rescue", "First aid"}))
                self.assertEqual(incident.required_capability, value)

    def test_skill_parsing_preserves_order_in_the_string_and_supports_collective_coverage(self):
        # CSV parsing keeps token order in the normalized string. The roster covers
        # both skills collectively, so the loader should accept the call without
        # claiming that any single responder can handle it.
        """Check that skill parsing preserves order in the string and supports collective coverage."""
        for value, normalized in (
            (" Rescue ; First aid ", "Rescue;First aid"),
            ("First aid; Rescue", "First aid;Rescue"),
        ):
            with self.subTest(value=value):
                self.write_incident_skills(value)
                scenario = load_scenario(self.directory, part2=True)
                incident = scenario.incidents[0]
                self.assertEqual(incident.required_capability, normalized)
                self.assertEqual(incident.required_capabilities, frozenset({"Rescue", "First aid"}))
                self.assertFalse(any(incident.required_capabilities <= r.capabilities
                                     for r in scenario.responders))
                self.assertFalse(any(warning.startswith("I1:") for warning in scenario.warnings))

    def test_part2_responder_skills_are_authoritative_across_vehicle_types(self):
        # Part 2 accepts Rescue explicitly listed for an ambulance and adds no
        # default skills based on vehicle type.
        """Part 2 uses the skills listed for each responder, including skills outside that vehicle's usual set."""
        path = self.directory / "responders.csv"
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("Medical emergency;First aid", " Rescue ; First aid ", 1),
                        encoding="utf-8")
        responder = next(r for r in load_scenario(self.directory, part2=True).responders
                         if r.id == "R2")
        self.assertEqual(responder.capabilities, frozenset({"Rescue", "First aid"}))

    def test_invalid_incident_skills(self):
        # Reject empty, repeated and unknown tokens with the incident row in the error.
        """Reject malformed or unknown required skills in an incident row."""
        for value, expected in (("", "empty skill"), ("Rescue;;First aid", "empty skill"),
                                ("Rescue; Rescue ", "duplicate skill"), ("Rescue;Flying", "Flying")):
            with self.subTest(value=value):
                self.write_incident_skills(value)
                with self.assertRaisesRegex(ValueError, f"incidents.csv record 2.*{expected}"):
                    load_scenario(self.directory, part2=True)

    def test_unknown_responder_skill_is_rejected(self):
        # Explicit responder skills can cross vehicle types but must still be known.
        """Reject a responder roster that names an unknown skill."""
        path = self.directory / "responders.csv"
        path.write_text(path.read_text(encoding="utf-8").replace("Fire suppression;Rescue",
                                                                 "Fire suppression;Flying", 1),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "responders.csv record 2.*Flying"):
            load_scenario(self.directory, part2=True)

    def test_roster_warning_depends_on_skill_presence_alone(self):
        # R3 contributes Security to the declared skill pool despite having no shifts.
        # Only CPR is missing. The missing shift is reported separately.
        """Check that shift roster warning depends on skill presence alone."""
        self.write_incident_skills("Security;CPR")
        scenario = load_scenario(self.directory, part2=True)
        self.assertIn("I1: skills absent from responder roster: CPR", scenario.warnings)
        self.assertIn("R3: no shifts in shifts.csv; off duty throughout", scenario.warnings)
        self.assertIn("I1: skills held only by responders with no scheduled shifts: Security",
                      scenario.warnings)

    def test_skill_with_any_scheduled_holder_has_no_roster_warning(self):
        # A late shift establishes that the skill is scheduled somewhere. The
        # loader leaves arrival and deadline feasibility to the simulation.
        """Check that skill with any scheduled holder has no shift roster warning."""
        self.write_shifts("R3,100,200\n")
        self.write_incident_skills("Security")
        scenario = load_scenario(self.directory, part2=True)
        self.assertFalse(any(warning.startswith("I1:") for warning in scenario.warnings))

    def test_shift_order_gaps_and_exact_boundaries(self):
        # An unsorted roster should load in order and preserve fractions, adjacent
        # intervals and gaps. nextafter checks the instant immediately before a
        # boundary so only the exact shift start is included and the end is excluded.
        """Check sorted shifts, gaps between shifts, and duty status at their exact endpoints."""
        self.write_shifts("R2,1.25,2.5\nR1,21,30\nR1,0,10.5\nR1,10.5,20\n")
        scenario = load_scenario(self.directory, part2=True)
        self.assertEqual(scenario.shifts, (Shift("R1", 0.0, 10.5), Shift("R1", 10.5, 20.0),
                                          Shift("R1", 21.0, 30.0), Shift("R2", 1.25, 2.5)))
        first, adjacent, after_gap, fractional = scenario.shifts
        self.assertIsInstance(fractional.start, float)
        self.assertFalse(fractional.contains(nextafter(1.25, -inf)))
        self.assertTrue(fractional.contains(1.25))
        self.assertTrue(first.contains(nextafter(10.5, -inf)))
        self.assertFalse(first.contains(10.5))
        self.assertTrue(adjacent.contains(10.5))
        self.assertFalse(any(shift.contains(20.0) for shift in (first, adjacent, after_gap)))
        self.assertTrue(after_gap.contains(21.0))

    def test_shift_loading_does_not_change_initial_availability(self):
        # Being on duty at time zero does not make an initially busy responder free.
        """Check that shift loading does not change initial availability."""
        self.write_shifts("R4,0,20\n")
        scenario = load_scenario(self.directory, part2=True)
        responder = next(r for r in scenario.responders if r.id == "R4")
        self.assertTrue(scenario.shifts[0].contains(0))
        self.assertEqual((responder.availability, responder.initial_ready_at), ("Busy", 10.0))

    def test_header_only_shift_file_means_everyone_is_off_duty(self):
        # A roster with valid headers and no rows explicitly schedules nobody.
        """Check that header only shift file means everyone is off duty."""
        self.write_shifts("")
        scenario = load_scenario(self.directory, part2=True)
        self.assertEqual(scenario.shifts, ())
        for responder in scenario.responders:
            self.assertIn(f"{responder.id}: no shifts in shifts.csv; off duty throughout",
                          scenario.warnings)

    def test_invalid_shift_rows(self):
        # Cover unknown IDs, invalid times, reversed or zero-length intervals,
        # overlaps in unsorted input and duplicate intervals.
        """Reject malformed shift rows and invalid duty intervals."""
        for rows, expected in (
            ("Unknown,0,10\n", "Unknown"),
            ("R1,-1,10\n", "shift_start"),
            ("R1,0,-1\n", "shift_end"),
            ("R1,,10\n", "shift_start"),
            ("R1,NaN,10\n", "shift_start"),
            ("R1,0,inf\n", "shift_end"),
            ("R1,10,10\n", "greater than"),
            ("R1,10,9\n", "greater than"),
            ("R1,3,7\nR1,0,10\n", "overlapping shifts"),
            ("R1,0,10\nR1,0,10\n", "overlapping shifts"),
        ):
            with self.subTest(rows=rows):
                self.write_shifts(rows)
                with self.assertRaisesRegex(ValueError, f"shifts.csv.*{expected}"):
                    load_scenario(self.directory, part2=True)

    def test_empty_shift_file_without_headers_is_invalid(self):
        # A blank file lacks the schema required even when no shifts are scheduled.
        """Check that empty shift file without headers is invalid."""
        (self.directory / "shifts.csv").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "shifts.csv.*nonempty, unique column names"):
            load_scenario(self.directory, part2=True)

    def test_part2_mode_requires_a_roster_and_legacy_mode_does_not_ignore_one(self):
        # Part 2 requires a roster. Legacy mode can load the original files after
        # the roster is removed, but must reject a roster it cannot enforce.
        """Require shifts in Part 2 and reject accidentally loading a shift-based day as Part 1."""
        with self.assertRaisesRegex(ValueError, "shifts.csv.*part2=True"):
            load_scenario(self.directory)
        (self.directory / "shifts.csv").unlink()
        self.assertIsNone(load_scenario(self.directory).shifts)
        with self.assertRaisesRegex(FileNotFoundError, "shifts.csv"):
            load_scenario(self.directory, part2=True)
