import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from acceptance import (
    BASELINE, NO_FLAGS, export_predictions, load_export, ranking_metrics,
    render_report, select_threshold, threshold_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.output = self.folder / "predictions.csv"
        export_predictions(FIXTURES / "reference.csv", FIXTURES / "scores.csv", self.output)
        self.rows = load_export(self.output)

    def changed_input(self, file, before, after):
        output = self.folder / file
        original = (FIXTURES / file).read_text()
        self.assertIn(before, original)
        output.write_text(original.replace(before, after, 1))
        return output

    def test_export_matches_shuffled_scores_by_key(self):
        for row in self.rows:
            if row["example_id"] == "development-image-01":
                self.assertEqual((row["reference_label"], row["score"]), ("0", "0.94"))
            if row["example_id"] == "test-image-02":
                self.assertEqual((row["reference_label"], row["score"]), ("1", "0.92"))
        self.assertEqual(len(self.rows), 24)

    def test_export_rejects_missing_and_extra_keys(self):
        scores = self.changed_input("scores.csv", "test-image-12", "unexpected-id")
        with self.assertRaisesRegex(ValueError, "1 missing, 1 extra"):
            export_predictions(FIXTURES / "reference.csv", scores, self.output)

    def test_export_rejects_duplicate_keys(self):
        scores = self.changed_input("scores.csv", "test-image-12", "test-image-11")
        with self.assertRaisesRegex(ValueError, "duplicate example_id"):
            export_predictions(FIXTURES / "reference.csv", scores, self.output)

    def test_export_rejects_patient_overlap(self):
        reference = self.changed_input("reference.csv", "test-patient-01", "development-patient-01")
        with self.assertRaisesRegex(ValueError, "Patient overlap"):
            export_predictions(reference, FIXTURES / "scores.csv", self.output)

    def test_export_rejects_uncertain_labels_and_nonfinite_scores(self):
        reference = self.changed_input("reference.csv", ",0,development", ",-1,development")
        with self.assertRaisesRegex(ValueError, "reference_label must be 0 or 1"):
            export_predictions(reference, FIXTURES / "scores.csv", self.output)
        scores = self.changed_input("scores.csv", ",0.1\n", ",nan\n")
        with self.assertRaisesRegex(ValueError, "finite score"):
            export_predictions(FIXTURES / "reference.csv", scores, self.output)

    def test_threshold_boundary_and_ties(self):
        self.assertEqual(threshold_metrics([(0.5, 1), (0.499, 1)], BASELINE)["tp"], 1)
        lock = select_threshold(self.rows, 250)
        self.assertEqual((lock["threshold"], lock["development_flags"]), (0.78, 3))
        self.assertEqual(select_threshold(self.rows, 0)["threshold"], NO_FLAGS)
        self.assertEqual(threshold_metrics([(1, 1)], NO_FLAGS)["tp"], 0)

    def test_threshold_selection_ignores_test_scores_and_labels(self):
        lock = select_threshold(self.rows, 250)
        for row in self.rows:
            if row["split"] == "test":
                row.update(score="1", reference_label="0")
        self.assertEqual(lock, select_threshold(self.rows, 250))

    def test_undefined_metrics_and_ranking_ties(self):
        self.assertIsNone(threshold_metrics([(0.1, 0)], BASELINE)["sensitivity"])
        self.assertIsNone(threshold_metrics([(0.1, 0)], BASELINE)["ppv"])
        self.assertIsNone(threshold_metrics([(0.1, 1)], BASELINE)["specificity"])
        self.assertEqual(ranking_metrics([(0.1, 0)]), {"auroc": None, "ap": None})
        self.assertEqual(ranking_metrics([(0.5, 1), (0.5, 0)]), {"auroc": .5, "ap": .5})

    def test_documented_evaluation_requires_textual_independence_evidence(self):
        lock = select_threshold(self.rows, 250)
        provenance = json.loads((FIXTURES / "provenance.json").read_text())
        provenance["status"] = "documented"
        for evidence in (None, False, 42, "  "):
            with self.subTest(evidence=evidence):
                provenance["independence_evidence"] = evidence
                with self.assertRaisesRegex(ValueError, "independence evidence"):
                    render_report(self.rows, lock, provenance)

    def test_report_is_reproducible_and_confusion_counts_reconcile(self):
        lock = select_threshold(self.rows, 250)
        provenance = json.loads((FIXTURES / "provenance.json").read_text())
        report = render_report(self.rows, lock, provenance, replicates=100, seed=42)
        self.assertEqual(report, render_report(self.rows, lock, provenance, replicates=100, seed=42))
        self.assertIn("Synthetic fixture only", report)
        baseline = []
        selected = []
        for key in ("TP", "FP", "TN", "FN"):
            line = next(line for line in report.splitlines() if line.startswith(f"| {key} |"))
            _, left, right = line.strip("|").strip().split("|")
            baseline.append(int(left))
            selected.append(int(right))
        self.assertEqual(baseline, [3, 4, 3, 2])
        self.assertEqual(selected, [2, 1, 6, 3])
        self.assertEqual(sum(baseline), sum(selected))
        self.assertEqual(sum(baseline), 12)
        lock["threshold"] = 0.9
        with self.assertRaisesRegex(ValueError, "Threshold lock"):
            render_report(self.rows, lock, provenance)


if __name__ == "__main__":
    unittest.main()
