"""Keyed, patient-grouped evaluation of one chest radiograph finding."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path
import random
import sys

FINDING = "Pneumothorax"
BASELINE = 0.5
NO_FLAGS = math.nextafter(1.0, math.inf)
REFERENCE = ("example_id", "patient_id", "finding", "reference_label", "split")
SCORES = ("example_id", "finding", "score")
EXPORT = (*REFERENCE, "score")
RATE_METRICS = {
    "sensitivity": "Sensitivity", "specificity": "Specificity", "ppv": "PPV",
    "flags": "Flags / 1,000", "misses": "Missed positives / 1,000",
}
RANK_METRICS = {"auroc": "AUROC", "ap": "Average precision"}


def read_csv(path, required):
    """Read a table with unique, nonblank example keys."""
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not set(required) <= set(header):
            raise ValueError(f"{path}: expected unique columns including {', '.join(required)}")
        rows = {}
        for row in reader:
            if None in row or any(row[field] is None for field in required):
                raise ValueError(f"{path}:{reader.line_num}: malformed CSV row")
            key = row["example_id"]
            if not key or key != key.strip() or key in rows:
                raise ValueError(f"{path}:{reader.line_num}: blank, untrimmed, or duplicate example_id {key!r}")
            rows[key] = {field: row[field] for field in required}
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def validate_cohort(rows, required_splits=("development", "test")):
    patients = defaultdict(set)
    for row in rows.values():
        patient = row["patient_id"]
        if not patient or patient != patient.strip():
            raise ValueError(f"{row['example_id']}: patient_id must be nonblank and trimmed")
        if row["split"] not in ("development", "test") or row["finding"] != FINDING:
            raise ValueError(f"{row['example_id']}: expected development or test split and finding {FINDING}")
        if row["reference_label"] not in ("0", "1"):
            raise ValueError(f"{row['example_id']}: reference_label must be 0 or 1; document and exclude uncertain labels first")
        patients[row["split"]].add(patient)
    if set(patients) != set(required_splits):
        raise ValueError(f"Expected eligible images for exactly these splits: {', '.join(required_splits)}")
    overlap = patients["development"] & patients["test"]
    if overlap:
        raise ValueError(f"Patient overlap between development and test: {len(overlap)} patient(s)")
    return patients


def validate_scores(rows):
    for row in rows.values():
        try:
            score = float(row["score"])
        except ValueError:
            raise ValueError(f"{row['example_id']}: invalid score") from None
        if not math.isfinite(score) or not 0 <= score <= 1 or row["finding"] != FINDING:
            raise ValueError(f"{row['example_id']}: expected finite score in [0, 1] for {FINDING}")


def export_predictions(reference, scores, output, required_splits=("development", "test")):
    references = read_csv(reference, REFERENCE)
    predictions = read_csv(scores, SCORES)
    validate_cohort(references, required_splits)
    validate_scores(predictions)
    if references.keys() != predictions.keys():
        missing = len(references.keys() - predictions.keys())
        extra = len(predictions.keys() - references.keys())
        raise ValueError(f"Prediction/reference key mismatch: {missing} missing, {extra} extra")
    output = Path(output)
    if output.resolve() in {Path(reference).resolve(), Path(scores).resolve()}:
        raise ValueError("Export must be written to a separate file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EXPORT)
        writer.writeheader()
        for key, row in sorted(references.items()):
            writer.writerow({**row, "score": predictions[key]["score"]})


def load_export(path, required_splits=("development", "test")):
    rows = read_csv(path, EXPORT)
    validate_cohort(rows, required_splits)
    validate_scores(rows)
    return list(sorted(rows.values(), key=lambda row: row["example_id"]))


def select_threshold(rows, budget):
    if not math.isfinite(budget) or not 0 <= budget <= 1000:
        raise ValueError("Budget must be flags per 1,000 in [0, 1000]")
    development = [row for row in rows if row["split"] == "development"]
    score_counts = Counter(float(row["score"]) for row in development)
    threshold = NO_FLAGS
    flagged = 0
    for score in sorted(score_counts, reverse=True):
        candidate = flagged + score_counts[score]
        if 1000 * candidate > budget * len(development):
            break
        flagged = candidate
        threshold = score
    canonical = json.dumps(development, sort_keys=True, separators=(",", ":")).encode()
    return {
        "finding": FINDING, "baseline_threshold": BASELINE, "budget_per_1000": budget,
        "threshold": threshold, "development_flags": flagged,
        "development_images": len(development),
        "development_sha256": sha256(canonical).hexdigest(),
        "rule": "Maximize development flags within budget; keep tied scores together; score >= threshold.",
    }


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def threshold_metrics(points, threshold):
    counts = Counter((label, score >= threshold) for score, label in points)
    tp, fp = counts[1, True], counts[0, True]
    tn, fn = counts[0, False], counts[1, False]
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp), "flags": ratio(1000 * (tp + fp), len(points)),
        "misses": ratio(1000 * fn, len(points)),
    }


def ranking_metrics(points):
    positives = sum(label for _, label in points)
    negatives = len(points) - positives
    if not positives or not negatives:
        return dict.fromkeys(RANK_METRICS)
    tp = fp = 0
    concordant_twice = 0
    weighted_precision = 0.0
    for _, tied in groupby(sorted(points, reverse=True), key=lambda point: point[0]):
        labels = [label for _, label in tied]
        added_tp = sum(labels)
        added_fp = len(labels) - added_tp
        concordant_twice += added_tp * (2 * (negatives - fp - added_fp) + added_fp)
        tp += added_tp
        fp += added_fp
        weighted_precision += added_tp * tp / (tp + fp)
    return {"auroc": concordant_twice / (2 * positives * negatives),
            "ap": weighted_precision / positives}


def percentile(ordered, fraction):
    position = fraction * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def bootstrap(test, threshold, replicates, seed):
    clusters = defaultdict(list)
    for row in test:
        clusters[row["patient_id"]].append((float(row["score"]), int(row["reference_label"])))
    patients = sorted(clusters)
    observed = defaultdict(list)
    randomizer = random.Random(seed)
    if len(patients) >= 2:
        for _ in range(replicates):
            points = [point for patient in randomizer.choices(patients, k=len(patients))
                      for point in clusters[patient]]
            add = {
                "baseline": threshold_metrics(points, BASELINE),
                "selected": threshold_metrics(points, threshold),
                "ranking": ranking_metrics(points),
            }
            for group, metrics in add.items():
                for metric in (RANK_METRICS if group == "ranking" else RATE_METRICS):
                    if metrics[metric] is not None:
                        observed[group, metric].append(metrics[metric])
            for metric in ("flags", "misses"):
                observed["paired", metric].append(add["selected"][metric] - add["baseline"][metric])
    return observed


def pretty(value):
    return "NA" if value is None else f"{value:.3f}"


def metric_cell(value, values, replicates):
    if value is None or 5 * len(values) < 4 * replicates:
        interval = "CI unavailable"
    else:
        ordered = sorted(values)
        interval = f"95% CI {pretty(percentile(ordered, .025))} to {pretty(percentile(ordered, .975))}"
    return f"{pretty(value)} ({interval}; {len(values)}/{replicates} valid)"


def markdown(value):
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def render_report(rows, lock, provenance, replicates=500, seed=42, show_ids=False, *, aggregate_only=False):
    if not isinstance(lock, dict) or lock != select_threshold(rows, lock["budget_per_1000"]):
        raise ValueError("Threshold lock does not match the development rows or selection rule")
    if replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    if not isinstance(provenance, dict):
        raise ValueError("Provenance must be a JSON object")
    fields = ("dataset", "label_source", "checkpoint", "preprocessing",
              "training_exposure", "exclusions")
    for field in fields:
        if not isinstance(provenance.get(field), str) or not provenance[field].strip():
            raise ValueError(f"Provenance requires a nonblank {field}")
    status = provenance.get("status")
    if status not in ("synthetic", "exploratory", "documented"):
        raise ValueError("Provenance status must be synthetic, exploratory, or documented")
    evidence = provenance.get("independence_evidence")
    if status == "documented" and (not isinstance(evidence, str) or not evidence.strip()):
        raise ValueError("Documented status requires checkpoint independence evidence")
    show_ids = show_ids and status != "synthetic"
    test = [row for row in rows if row["split"] == "test"]
    points = [(float(row["score"]), int(row["reference_label"])) for row in test]
    selected = lock["threshold"]
    observed = bootstrap(test, selected, replicates, seed)
    baseline_metrics = threshold_metrics(points, BASELINE)
    selected_metrics = threshold_metrics(points, selected)
    heading = {
        "synthetic": "Synthetic fixture only. No radiographs, checkpoint, or model performance.",
        "exploratory": "Exploratory retrospective evaluation. Checkpoint independence is unverified.",
        "documented": "Retrospective evaluation with supplied checkpoint independence evidence.",
    }[status]
    lines = ["# Pneumothorax threshold evaluation", "", f"**{heading}**", "",
             "The evaluation unit is one image. Patient IDs group repeat images for split checks and uncertainty.",
             "", "## Provenance", ""]
    lines.extend(f"- **{field.replace('_', ' ').capitalize()}** {markdown(provenance[field])}"
                 for field in fields)
    if status == "documented":
        lines.append(f"- **Independence evidence** {markdown(provenance['independence_evidence'])}")
    test_digest = sha256(json.dumps(test, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if not aggregate_only:
        lines += [f"- **Frozen development rows SHA-256** `{lock['development_sha256']}`",
                  f"- **Scored test rows SHA-256** `{test_digest}`"]
    lines += ["", "## Cohort", "", "| Split | Images | Patients | Positives | Prevalence |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for split in ("development", "test"):
        subset = [row for row in rows if row["split"] == split]
        positives = sum(int(row["reference_label"]) for row in subset)
        patients = len({row["patient_id"] for row in subset})
        lines.append(f"| {split} | {len(subset)} | {patients} | {positives} | {positives / len(subset):.1%} |")
    lines += ["", "## Threshold comparison", "",
              f"The development review budget is {lock['budget_per_1000']:g} flags per 1,000 images.",
              f"The selected threshold flagged {lock['development_flags']} of {lock['development_images']} development images.",
              f"{lock['rule']} If no score group fits, the rule selects no flags.",
              "", f"| Test metric | Default ({BASELINE:g}) | Selected ({selected!r}) |",
              "| --- | ---: | ---: |"]
    for key in ("tp", "fp", "tn", "fn"):
        lines.append(f"| {key.upper()} | {baseline_metrics[key]} | {selected_metrics[key]} |")
    for key, label in RATE_METRICS.items():
        left = metric_cell(baseline_metrics[key], observed["baseline", key], replicates)
        right = metric_cell(selected_metrics[key], observed["selected", key], replicates)
        lines.append(f"| {label} | {left} | {right} |")
    lines += ["", "## Ranking metrics", "", "| Test metric | Estimate |", "| --- | ---: |"]
    for key, value in ranking_metrics(points).items():
        lines.append(f"| {RANK_METRICS[key]} | {metric_cell(value, observed['ranking', key], replicates)} |")
    lines += ["", f"Percentile intervals resample whole test patients with replacement ({replicates} draws, seed {seed}).",
              "Thresholds stay fixed in every draw. Zero denominators are NA. Ranking metrics require both labels.",
              "Intervals need at least two test patients and 80% valid draws.", ""]
    if aggregate_only:
        lines += ["## Error summary", "",
                  "False positives and missed reference-positive images are reported in the confusion table.",
                  "The reference is derived from radiology reports. Discordance can reflect model error or reference error.",
                  "", "This report does not measure clinical workflow outcomes.", ""]
        return "\n".join(lines)
    lines += ["## Selected-threshold error examples", "",
              "| Error | Example | Reference | Score |", "| --- | --- | ---: | ---: |"]
    for label, name in ((0, "False positive"), (1, "False negative")):
        errors = [row for row in test if int(row["reference_label"]) == label
                  and (float(row["score"]) >= selected) != bool(label)]
        errors.sort(key=lambda row: (-1 if label == 0 else 1) * float(row["score"]))
        for index, row in enumerate(errors[:2], start=1):
            example = markdown(row["example_id"]) if show_ids else f"{name} {index}"
            lines.append(f"| {name} | {example} | {label} | {float(row['score']):.3f} |")
        if not errors:
            lines.append(f"| {name} | None among eligible test images | {label} | NA |")
    lines += ["", "This report does not measure clinical workflow outcomes.", ""]
    return "\n".join(lines)


def write_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Join independent references and scores by example ID")
    for name in ("reference", "scores", "output"):
        export.add_argument(f"--{name}", type=Path, required=True)
    select = sub.add_parser("select", help="Freeze a threshold from development scores")
    select.add_argument("--budget", type=float, required=True)
    report = sub.add_parser("report", help="Generate a held-out threshold comparison")
    report.add_argument("--threshold-lock", type=Path, required=True)
    report.add_argument("--provenance", type=Path, required=True)
    report.add_argument("--bootstrap", type=int, default=500)
    report.add_argument("--seed", type=int, default=42)
    report.add_argument("--show-example-ids", action="store_true", help="Only for authorized private reports")
    for command in (select, report):
        command.add_argument("--predictions", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            export_predictions(args.reference, args.scores, args.output)
            return 0
        inputs = [args.predictions]
        if args.command == "report":
            inputs.extend([args.threshold_lock, args.provenance])
        if args.output.resolve() in {path.resolve() for path in inputs}:
            raise ValueError("Output must be written to a separate file")
        rows = load_export(args.predictions)
        if args.command == "select":
            lock = select_threshold(rows, args.budget)
            write_text(args.output, json.dumps(lock, indent=2) + "\n")
        else:
            lock = json.loads(args.threshold_lock.read_text(encoding="utf-8"))
            provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
            report_text = render_report(rows, lock, provenance, args.bootstrap, args.seed, args.show_example_ids)
            write_text(args.output, report_text)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
