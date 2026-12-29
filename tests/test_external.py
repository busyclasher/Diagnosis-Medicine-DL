import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from acceptance import FINDING
from build_mimic_cohort import construct
from external_eval import digest, main


class ExternalEvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def csv(self, name, header, rows):
        path = self.folder / name
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def test_complete_image_index_controls_eligibility(self):
        ids = [
            ("a", "100", "1", "validate", "AP"),
            ("b", "101", "2", "validate", "PA"),
            ("c", "101", "2", "validate", "LATERAL"),
            ("d", "200", "3", "test", "PA"),
            ("e", "201", "4", "test", "AP"),
        ]
        split = self.csv("split.csv", ("dicom_id", "subject_id", "study_id", "split"),
                         [row[:4] for row in ids])
        metadata = self.csv("metadata.csv", ("dicom_id", "ViewPosition"), [(r[0], r[4]) for r in ids])
        label = self.csv("labels.csv", ("subject_id", "study_id", FINDING),
                         [("100", "1", "0.0"), ("101", "2", 1), ("200", "3", "1.0"), ("201", "4", -1)])
        filenames = self.folder / "IMAGE_FILENAMES"
        filenames.write_text("".join(f"files/p{p[:2]}/p{p}/s{s}/{i}.jpg\n" for i,p,s,_,_ in ids))
        manifests, flow = construct(metadata, split, label, filenames)
        self.assertEqual([row["example_id"] for row in manifests["development"]], ["a"])
        self.assertEqual([row["example_id"] for row in manifests["test"]], ["d"])
        self.assertEqual(flow["development"]["excluded_multiple_images"], 2)
        self.assertEqual(flow["test"]["excluded_uncertain"], 1)
        self.assertEqual(flow["test"]["positive_patients"], 1)
        split.write_text(split.read_text().replace("d,200,3", "d,100,3"))
        with self.assertRaisesRegex(ValueError, "multiple official splits"):
            construct(metadata, split, label, filenames)

    def write_json(self, name, data):
        path = self.folder / name
        path.write_text(json.dumps(data))
        return path

    def run_args(self, command, **args):
        return main([command, *[arg for k, v in args.items() for arg in ("--" + k.replace("_", "-"), str(v))]])

    def export(self, split):
        ref = self.csv(f"{split}-ref.csv", ("example_id", "patient_id", "finding", "reference_label", "split"),
                       [(f"{split}-{n}", f"{split}-patient-{n}", FINDING, n % 2, split) for n in range(4)])
        scores = self.csv(f"{split}-scores.csv", ("example_id", "finding", "score"),
                          [(f"{split}-{n}", FINDING, score) for n, score in reversed(list(enumerate((.2, .9, .8, .4))))])
        scorer = self.write_json(f"{split}-scorer.json", {
            "dataset": "synthetic", "label_source": "invented",
            "checkpoint": "fixture", "checkpoint_sha256": "a" * 64,
            "preprocessing": "none", "score_semantics": "invented", "runtime": "fixture",
            "split": split, "scores_sha256": digest(scores), "reference_sha256": digest(ref),
        })
        output, run = self.folder / f"{split}.csv", self.folder / f"{split}-run.json"
        self.assertEqual(self.run_args("export", split=split, reference=ref, scores=scores,
                                      scoring_metadata=scorer, output=output, run_output=run), 0)
        return output, run

    def test_freeze_without_test_and_generate_aggregate_report(self):
        dev, dev_run = self.export("development")
        protocol = self.write_json("protocol.json", {
            "dataset": "synthetic", "status": "synthetic",
            "training_exposure": "no training", "exclusions": "none",
        })
        lock = self.folder / "lock.json"
        self.assertEqual(self.run_args("select", run=dev_run, predictions=dev, protocol=protocol,
                                      budget=250, bootstrap=100, output=lock), 0)
        self.assertEqual(json.loads(lock.read_text())["selection"]["threshold"], .9)
        test, test_run = self.export("test")
        out = self.folder / "report.md"
        args = dict(development=dev, development_run=dev_run, test=test, test_run=test_run,
                    protocol=protocol, threshold_lock=lock, output=out)
        self.assertEqual(self.run_args("report", **args), 0)
        result = out.read_text()
        self.assertIn("Synthetic fixture only", result)
        self.assertIn("| FN | 1 | 1 |", result)
        self.assertNotIn("Selected-threshold error examples", result)
        self.assertNotIn("test-patient", result)
        self.assertNotIn("Scored test rows SHA-256", result)
        test.write_text(test.read_text().replace("0.9", "0.1"))
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(self.run_args("report", **args), 1)
        self.assertIn("does not match its run metadata", error.getvalue())

    def test_documented_protocol_requires_adequacy_counts_and_rejects_changes(self):
        dev, dev_run = self.export("development")
        test, test_run = self.export("test")
        info = {
            "dataset": "synthetic", "status": "documented",
            "independence_evidence": "fixture-only example",
            "training_exposure": "no training", "exclusions": "none",
        }
        protocol = self.write_json("protocol.json", info)
        lock = self.folder / "lock.json"
        freeze = dict(run=dev_run, predictions=dev, protocol=protocol,
                      budget=250, bootstrap=100, output=lock)
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(self.run_args("select", **freeze), 1)
        self.assertIn("minimum_positive_patients", error.getvalue())
        info.update(minimum_positive_patients=3, minimum_negative_patients=2)
        self.write_json("protocol.json", info)
        self.assertEqual(self.run_args("select", **freeze), 0)
        args = dict(development=dev, development_run=dev_run, test=test, test_run=test_run,
                    protocol=protocol, threshold_lock=lock, output=self.folder / "report.md")
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(self.run_args("report", **args), 1)
        self.assertIn("prespecified positive patient minimum", error.getvalue())
        self.write_json("protocol.json", {**info, "minimum_positive_patients": 2})
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(self.run_args("report", **args), 1)
        self.assertIn("Protocol differs from frozen protocol", error.getvalue())

    def test_rejects_checkpoint_mismatch_even_with_valid_score_digest(self):
        dev, dev_run = self.export("development")
        test, test_run = self.export("test")
        protocol = self.write_json("protocol.json", {
            "dataset": "synthetic", "status": "synthetic",
            "training_exposure": "no training", "exclusions": "none",
        })
        lock = self.folder / "lock.json"
        self.assertEqual(self.run_args("select", run=dev_run, predictions=dev, protocol=protocol,
                                      budget=250, bootstrap=100, output=lock), 0)
        metadata = json.loads(test_run.read_text())
        metadata["checkpoint_sha256"] = "b" * 64
        test_run.write_text(json.dumps(metadata))
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(self.run_args(
                "report", development=dev, development_run=dev_run, test=test, test_run=test_run,
                protocol=protocol, threshold_lock=lock, output=self.folder / "report.md"), 1)
        self.assertIn("identity differs from the lock", error.getvalue())


if __name__ == "__main__":
    unittest.main()
