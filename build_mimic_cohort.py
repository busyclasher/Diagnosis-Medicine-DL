"""Build private single-frontal-image pneumothorax manifests for MIMIC-CXR-JPG."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path, PurePosixPath
import sys

from acceptance import FINDING, REFERENCE


def indexed_csv(path, columns, keys):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not set(columns) <= set(header):
            raise ValueError(f"{path.name}: missing or duplicate columns")
        result = {}
        for row in reader:
            if None in row or any(row[field] is None for field in columns):
                raise ValueError(f"{path.name}:{reader.line_num}: malformed row")
            key = tuple(row[field] for field in keys)
            if any(not value or value != value.strip() for value in key) or key in result:
                raise ValueError(f"{path.name}:{reader.line_num}: blank, untrimmed, or duplicate key")
            result[key] = row
    if not result:
        raise ValueError(f"{path.name}: empty table")
    return result


def image_index(path):
    images = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            value = line.strip()
            file = PurePosixPath(value)
            if (len(file.parts) != 5 or file.parts[0] != "files" or ".." in file.parts
                    or file.suffix.lower() != ".jpg" or file.stem in images):
                raise ValueError(f"{path.name}:{line_number}: invalid or duplicate JPG path")
            images[file.stem] = file
    return images


def construct(metadata, split, labels, filenames):
    by_image = indexed_csv(split, ("dicom_id", "subject_id", "study_id", "split"), ("dicom_id",))
    views = indexed_csv(metadata, ("dicom_id", "ViewPosition"), ("dicom_id",))
    reference = indexed_csv(labels, ("subject_id", "study_id", FINDING), ("subject_id", "study_id"))
    images = image_index(filenames)
    if by_image.keys() != views.keys() or {key[0] for key in by_image} != images.keys():
        raise ValueError("Image metadata, split table, and complete filename index must cover the same images")

    study_counts = Counter()
    study_subjects = {}
    patient_splits = {}
    for row in by_image.values():
        subject, study, split_name = row["subject_id"], row["study_id"], row["split"]
        if not subject.isascii() or not subject.isdecimal() or not study.isascii() or not study.isdecimal():
            raise ValueError("Expected numeric subject_id and study_id")
        if split_name not in ("train", "validate", "test"):
            raise ValueError("Unexpected official split")
        if patient_splits.setdefault(subject, split_name) != split_name:
            raise ValueError("Patient appears in multiple official splits")
        if study_subjects.setdefault(study, subject) != subject:
            raise ValueError("Study maps to multiple patients")
        file = images[row["dicom_id"]]
        if file.parts[1:4] != (f"p{subject[:2]}", f"p{subject}", f"s{study}"):
            raise ValueError("Image path does not match its patient and study")
        study_counts[subject, study] += 1
    for subject, study in reference:
        if study_subjects.get(study) != subject:
            raise ValueError("Reference label has no matching patient and study")

    manifests = {"development": [], "test": []}
    flow = {"development": Counter(), "test": Counter()}
    for (image,), row in sorted(by_image.items()):
        if row["split"] == "train":
            continue
        target = "development" if row["split"] == "validate" else "test"
        counts = flow[target]
        counts["indexed_images"] += 1
        subject, study = row["subject_id"], row["study_id"]
        if study_counts[subject, study] != 1:
            counts["excluded_multiple_images"] += 1
            continue
        if views[image,]["ViewPosition"].strip().upper() not in ("AP", "PA"):
            counts["excluded_nonfrontal_or_unknown"] += 1
            continue
        raw = reference.get((subject, study), {}).get(FINDING, "").strip()
        if raw in ("", "-1", "-1.0"):
            counts["excluded_uncertain" if raw else "excluded_missing_label"] += 1
            continue
        if raw not in ("0", "0.0", "1", "1.0"):
            raise ValueError("Unexpected pneumothorax reference value")
        counts["eligible_images"] += 1
        manifests[target].append({
            "example_id": image, "patient_id": subject, "finding": FINDING,
            "reference_label": raw[0], "split": target, "image_path": str(images[image]),
        })
    for key, rows in manifests.items():
        counts = flow[key]
        counts["eligible_patients"] = len({row["patient_id"] for row in rows})
        for flag, label in (("positive", "1"), ("negative", "0")):
            matching = [row for row in rows if row["reference_label"] == label]
            counts[f"{flag}_images"] = len(matching)
            counts[f"{flag}_patients"] = len({row["patient_id"] for row in matching})
    return manifests, flow


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "split", "labels", "filenames", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifests, flow = construct(args.metadata, args.split, args.labels, args.filenames)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for split, rows in manifests.items():
            with (args.output_dir / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=(*REFERENCE, "image_path"))
                writer.writeheader()
                writer.writerows(rows)
        (args.output_dir / "cohort-flow.json").write_text(
            json.dumps(flow, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
