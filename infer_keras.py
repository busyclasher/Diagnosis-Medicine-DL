"""Score pneumothorax with the C1W1 DenseNet121 checkpoint."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import random
import sys

from acceptance import FINDING, REFERENCE, SCORES, read_csv, validate_cohort, write_text

# The checkpoint's sigmoid head uses C1W1's label order.
LABELS = (
    "Cardiomegaly", "Emphysema", "Effusion", "Hernia", "Infiltration",
    "Mass", "Nodule", "Atelectasis", "Pneumothorax", "Pleural_Thickening",
    "Pneumonia", "Fibrosis", "Edema", "Consolidation",
)


def image_path(root, relative):
    path = (root / relative).resolve()
    if not relative or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Image is missing or outside the declared image directory: {relative!r}")
    return path


def training_ids(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if "patient_id" not in (reader.fieldnames or ()):
            raise ValueError("Training manifest requires patient_id")
        patients = {row["patient_id"] for row in reader}
    if not patients or any(not p or p != p.strip() for p in patients):
        raise ValueError("Training manifest has no patients or contains blank or untrimmed IDs")
    return patients


def infer(args):
    manifest = read_csv(args.reference, (*REFERENCE, "image_path"))
    cohorts = validate_cohort(manifest)
    evaluation_patients = cohorts["development"] | cohorts["test"]
    normalization = read_csv(args.normalization, ("example_id", "patient_id", "image_path"))
    normalization_patients = {row["patient_id"] for row in normalization.values()}
    if any(not p or p != p.strip() for p in normalization_patients):
        raise ValueError("Normalization manifest contains blank or untrimmed patient IDs")
    if evaluation_patients & normalization_patients:
        raise ValueError("Normalization and evaluation share patients")
    overlap = manifest.keys() & normalization.keys()
    if overlap:
        raise ValueError("Normalization and evaluation share image keys")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    for field in ("dataset", "label_source", "exclusions"):
        if not isinstance(metadata.get(field), str) or not metadata[field].strip():
            raise ValueError(f"Metadata requires a nonblank {field}")
    status = "exploratory"
    exposure = "Exact checkpoint training patients are unavailable. Independence is unverified."
    if args.training_patients:
        known_patients = training_ids(args.training_patients)
        if evaluation_patients & known_patients:
            raise ValueError("Checkpoint training and evaluation share patients")
        if not normalization_patients <= known_patients:
            raise ValueError("Normalization patients are missing from the checkpoint training manifest")
        if not isinstance(metadata.get("independence_evidence"), str) or not metadata["independence_evidence"].strip():
            raise ValueError("Document the training manifest's origin, completeness, and shared patient ID namespace")
        status = "documented"
        exposure = "No shared IDs in the supplied checkpoint training manifest and evaluation cohorts."
        with args.training_patients.open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
        metadata["independence_evidence"] += f" Training manifest SHA-256 {digest}."
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    root = args.images.resolve()
    sample_keys = random.Random(args.seed).sample(sorted(normalization), min(100, len(normalization)))
    sample_paths = [image_path(root, normalization[key]["image_path"]) for key in sample_keys]
    images = [(key, image_path(root, row["image_path"])) for key, row in sorted(manifest.items())]
    if len(set(path for _, path in images)) != len(images):
        raise ValueError("Evaluation image paths are duplicated")
    if set(sample_paths) & {path for _, path in images}:
        raise ValueError("Normalization sample and evaluation share image paths")
    with args.checkpoint.open("rb") as file:
        checkpoint_digest = file_digest(file, "sha256").hexdigest()

    import numpy as np
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()

    def load(path):
        image = tf.keras.utils.load_img(path, color_mode="rgb", target_size=(320, 320),
                                        interpolation="nearest")
        return tf.keras.utils.img_to_array(image)

    sample = np.stack([load(path) for path in sample_paths])
    mean = sample.mean(axis=(0, 1, 2))
    std = sample.std(axis=(0, 1, 2))
    del sample
    base = tf.keras.applications.DenseNet121(weights=None, include_top=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    model = tf.keras.Model(base.input, tf.keras.layers.Dense(len(LABELS), activation="sigmoid")(features))
    model.load_weights(args.checkpoint)
    scores = []
    for offset in range(0, len(images), args.batch_size):
        batch = images[offset:offset + args.batch_size]
        pixels = np.stack([load(path) for _, path in batch])
        result = model((pixels - mean) / (std + 1e-6), training=False).numpy()
        values = result[:, LABELS.index(FINDING)]
        if len(values) != len(batch) or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Model returned misaligned or invalid Pneumothorax scores")
        for (key, _), value in zip(batch, values, strict=True):
            scores.append({"example_id": key, "finding": FINDING, "score": float(value)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SCORES)
        writer.writeheader()
        writer.writerows(scores)
    metadata.update(
        status=status, training_exposure=exposure,
        checkpoint=f"{args.checkpoint.name} (SHA-256 {checkpoint_digest})",
        preprocessing=f"RGB at 320 × 320, nearest resize; channel mean and SD "
                      f"from {len(sample_paths)} normalization images (seed {args.seed}); "
                      f"mean {mean.tolist()}, SD {std.tolist()}, epsilon 1e-6. TensorFlow {tf.__version__}.",
    )
    write_text(args.provenance, json.dumps(metadata, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "normalization", "images", "checkpoint", "metadata", "output", "provenance"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--training-patients", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    inputs = {path.resolve() for path in (
        args.reference, args.normalization, args.checkpoint, args.metadata, args.training_patients
    ) if path is not None}
    outputs = {args.output.resolve(), args.provenance.resolve()}
    try:
        if len(outputs) != 2 or outputs & inputs:
            raise ValueError("Score and provenance output paths must be distinct from each other and the inputs")
        infer(args)
    except (OSError, ValueError, ImportError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
