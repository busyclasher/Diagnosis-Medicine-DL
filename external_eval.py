"""Evaluate separate development and test score files with a frozen model identity."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

from acceptance import export_predictions, load_export, render_report, select_threshold, validate_cohort, write_text

RUN_FIELDS = ("dataset", "label_source", "checkpoint", "checkpoint_sha256", "preprocessing", "score_semantics", "runtime")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def load_run(sidecar, predictions, split):
    metadata = load_json(sidecar)
    if metadata.get("split") != split or metadata.get("predictions_sha256") != digest(predictions):
        raise ValueError(f"{split} prediction export does not match its run metadata")
    for field in RUN_FIELDS:
        if not isinstance(metadata.get(field), str) or not metadata[field].strip():
            raise ValueError(f"Run metadata requires {field}")
    if not re.fullmatch("[0-9a-f]{64}", metadata["checkpoint_sha256"]):
        raise ValueError("Expected a lowercase checkpoint SHA-256")
    return metadata, load_export(predictions, (split,))


def protocol(metadata_path):
    info = load_json(metadata_path)
    if info.get("status") not in ("synthetic", "documented", "exploratory"):
        raise ValueError("Protocol status must be synthetic, documented, or exploratory")
    evidence = info.get("independence_evidence")
    if info["status"] == "documented":
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Documented status requires checkpoint independence evidence")
        for key in ("minimum_positive_patients", "minimum_negative_patients"):
            if type(info.get(key)) is not int or info[key] < 2:
                raise ValueError(f"Documented status requires a prespecified {key} (integer >= 2)")
    return info


def bind_export(args):
    scorer = load_json(args.scoring_metadata)
    if scorer.get("split") != args.split or scorer.get("scores_sha256") != digest(args.scores):
        raise ValueError("Score file and scoring metadata do not match")
    if scorer.get("reference_sha256") != digest(args.reference):
        raise ValueError("Reference differs from the manifest used during scoring")
    export_predictions(args.reference, args.scores, args.output, (args.split,))
    metadata = {
        **scorer, "reference_sha256": digest(args.reference),
        "predictions_sha256": digest(args.output),
    }
    write_text(args.run_output, json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def freeze(args):
    development, rows = load_run(args.run, args.predictions, "development")
    info = protocol(args.protocol)
    lock = {
        "selection": select_threshold(rows, args.budget),
        "run_identity": {field: development[field] for field in RUN_FIELDS},
        "development_file_sha256": development["predictions_sha256"],
        "protocol_sha256": digest(args.protocol),
        "bootstrap": args.bootstrap, "seed": args.seed,
    }
    if info.get("dataset") != development["dataset"] or args.bootstrap < 100:
        raise ValueError("Protocol dataset must match and at least 100 bootstrap draws are required")
    write_text(args.output, json.dumps(lock, indent=2, sort_keys=True) + "\n")


def report(args):
    development, dev_rows = load_run(args.development_run, args.development, "development")
    test, test_rows = load_run(args.test_run, args.test, "test")
    lock = load_json(args.threshold_lock)
    info = protocol(args.protocol)
    if digest(args.protocol) != lock["protocol_sha256"]:
        raise ValueError("Protocol differs from frozen protocol")
    if development["predictions_sha256"] != lock["development_file_sha256"]:
        raise ValueError("Development export differs from frozen export")
    for run in (development, test):
        if {field: run[field] for field in RUN_FIELDS} != lock["run_identity"]:
            raise ValueError("Checkpoint, preprocessing, scores, or dataset identity differs from the lock")
    rows = {row["example_id"]: row for row in dev_rows + test_rows}
    if len(rows) != len(dev_rows) + len(test_rows):
        raise ValueError("Example appears in both development and test")
    validate_cohort(rows)
    if info["status"] == "documented":
        for label, name in (("1", "positive"), ("0", "negative")):
            minimum = info[f"minimum_{name}_patients"]
            for split_rows in (dev_rows, test_rows):
                patients = {row["patient_id"] for row in split_rows if row["reference_label"] == label}
                if len(patients) < minimum:
                    raise ValueError(f"{split_rows[0]['split']} fails the prespecified {name} patient minimum")
    provenance = {**info, **{field: test[field] for field in RUN_FIELDS}}
    provenance["preprocessing"] += f" Score semantics: {test['score_semantics']}."
    provenance["checkpoint"] += f" (SHA-256 {test['checkpoint_sha256']})"
    result = render_report(list(rows.values()), lock["selection"], provenance,
                           lock["bootstrap"], lock["seed"], aggregate_only=True)
    write_text(args.output, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--split", choices=("development", "test"), required=True)
    select = commands.add_parser("select")
    select.add_argument("--budget", type=float, required=True)
    select.add_argument("--bootstrap", type=int, default=1000)
    select.add_argument("--seed", type=int, default=42)
    generate = commands.add_parser("report")
    for sub, fields in (
        (export, ("reference", "scores", "scoring-metadata", "output", "run-output")),
        (select, ("run", "predictions", "protocol", "output")),
        (generate, ("development", "development-run", "test", "test-run", "protocol", "threshold-lock", "output")),
    ):
        for field in fields:
            sub.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        paths = [path.resolve() for path in vars(args).values() if isinstance(path, Path)]
        if len(paths) != len(set(paths)):
            raise ValueError("Use distinct paths for command inputs and outputs")
        {"export": bind_export, "select": freeze, "report": report}[args.command](args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
