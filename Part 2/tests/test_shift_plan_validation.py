"""Test independent single-responder replay with an explicit roster."""

from dataclasses import replace
import unittest

from emergency_response.models import Shift
from emergency_response.plan_validation import validate_plan
from fixtures import entry, fixture, incident


class ShiftPlanValidationTests(unittest.TestCase):
    def setUp(self):
        self.scenario, _ = fixture([incident(deadline=5)])

    def test_roster_validates_duty_at_dispatch_and_allows_work_after_shift_end(self):
        # Dispatch at the start is valid even when both arrival and completion
        # occur after shift end. Before start and at end are off duty.
        """Check that shift roster validates duty at dispatch and allows work after shift end."""
        scenario = replace(self.scenario, incidents=(incident(deadline=100),),
                           shifts=(Shift("R", 2, 4),))
        report = validate_plan(scenario, [entry(time=2)])
        self.assertTrue(report.valid)
        self.assertEqual((report.assignments[0].arrival_time, report.assignments[0].completion_time),
                         (7, 9))
        for time in (1, 4):
            with self.subTest(time=time):
                rejected = validate_plan(scenario, [entry(time=time)])
                self.assertEqual({issue.code for issue in rejected.errors}, {"off_duty"})

    def test_empty_roster_disallows_exported_dispatches(self):
        # A supplied empty roster differs from a legacy scenario with no roster.
        """Check that empty shift roster disallows exported dispatches."""
        report = validate_plan(replace(self.scenario, shifts=()), [entry()])
        self.assertEqual({issue.code for issue in report.errors}, {"off_duty"})
