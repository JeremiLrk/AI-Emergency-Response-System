"""Portable archive, seed provenance and clean-checkout dataset checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.late_admission import common


class SubmissionReproducibilityTests(unittest.TestCase):
    def test_receipt_accepts_newline_conversion_and_rejects_changed_value(self):
        """Accept Windows line endings in an archived receipt and still detect an altered value."""
        with TemporaryDirectory() as work:
            path = Path(work) / "summary.csv"
            lf = b"score\n123\n"
            crlf = lf.replace(b"\n", b"\r\n")
            for on_disk, original in ((lf, crlf), (crlf, lf)):
                path.write_bytes(on_disk)
                self.assertTrue(common.matches_text_receipt(path, common.digest(original)))
            path.write_bytes(b"score\n124\n")
            self.assertFalse(common.matches_text_receipt(path, common.digest(lf)))

    def test_stale_generation_log_is_preserved(self):
        """Check that stale generation log is preserved."""
        with TemporaryDirectory() as work:
            parent = Path(work)
            logs = parent / "logs"
            logs.mkdir()
            archived = logs / "generate-seed-311-training.log"
            archived.write_text("original evidence", encoding="utf-8")
            generated = parent / "seed-311-training"
            days = common.ensure_dataset(generated, 311, {"training": 1}, 1.0, logs)
            self.assertEqual(len(days), 1)
            self.assertEqual(archived.read_text(encoding="utf-8"), "original evidence")
            self.assertEqual(len(list(logs.glob("*.log"))), 2)

    def test_manifest_records_overlap_without_generated_files(self):
        """Detect an already used seed and scenario stream using only the tracked manifest."""
        with TemporaryDirectory() as work:
            root = Path(work)
            manifest = root / "results/allocation/generalization/inputs.json"
            common.save_json(manifest, [{"cohort": "held-out", "workload": 1.0,
                                        "days": [{"seed": 73, "split": "evaluation", "day": 0}]}])
            common.save_json(manifest.parent / "other-inputs.json", [
                {"workload": 1.50, "days": [{"seed": 85, "split": "evaluation", "day": 1}]}])
            with patch.object(common, "ROOT", root), patch.object(common, "PART", root), patch.object(
                    common, "OUTPUT", root / "results/late_admission"):
                known = common.known_streams((root / "Generated",))
            self.assertIn((85, "evaluation", 1, 1.50), known[1])
            self.assertIn("recorded stream", common.overlap(73, "evaluation", 8, 1.0, known))
            self.assertNotIn((73, "evaluation", 0, 1.25), known[1])

    def test_manifest_restore_checks_fingerprints_and_preserves_order(self):
        """Regenerate missing days, reject changed inputs and keep the recorded day order."""
        with TemporaryDirectory() as work:
            root = Path(work)
            folder = root / "Generated/demo"
            days = common.ensure_dataset(folder, 311, {"training": 2}, 1.0, root / "logs")
            records = [{"path": d.path.relative_to(root).as_posix(), "seed": d.seed, "split": d.split,
                        "day": d.index, "fingerprint": d.input_signature} for d in reversed(days)]
            with patch.object(common, "ROOT", root), patch.object(common, "PART", root):
                self.assertEqual(common.ensure_recorded_datasets(records, root / "logs"), list(reversed(days)))
                records[0]["fingerprint"] = "wrong"
                with self.assertRaisesRegex(ValueError, "tracked manifest"):
                    common.ensure_recorded_datasets(records, root / "logs")
