"""Train or replay a small pneumothorax CNN and export aggregate ChestMNIST results."""

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import platform
import re
import sys

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn

from acceptance import BASELINE, bootstrap, percentile, ranking_metrics, select_threshold, threshold_metrics

DATASET_SOURCE = "https://doi.org/10.5281/zenodo.10519652"
INDEX_SOURCE = "https://drive.google.com/file/d/1eY4En_i6XYWzwzXxI2JKDsFspW-ho__I/view"
DATASET_MD5 = {28: "02c8a6516a18b556561a56cbdd36c4a8", 64: "9de6cd0b934ebb5b7426cfba5efbae16"}
PATIENT_IMAGE = re.compile(r"([0-9]{8})_[0-9]{3}(?:[.]png)?")
EXPECTED_SPLITS = {"train": 78468, "val": 11219, "test": 22433}
PNEUMOTHORAX = 7
CHECKPOINT_SELECTION = "Highest validation average precision, earliest epoch on ties"


def verified_splits(index_path):
    """Keep all test patients and give validation priority over training."""
    mapping = {split: {} for split in EXPECTED_SPLITS}
    image_ids = set()
    with index_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            split, index, image = row["split"], int(row["index"]), row["image_id"]
            match = PATIENT_IMAGE.fullmatch(image)
            if not match or image in image_ids or split not in mapping or index in mapping[split]:
                raise ValueError("Invalid or duplicate entry in the publisher's image index")
            mapping[split][index] = match[1]
            image_ids.add(image)

    for split, length in EXPECTED_SPLITS.items():
        if set(mapping[split]) != set(range(length)):
            raise ValueError(f"Incomplete index for {split}")

    claimed = set()
    kept = {}
    for split in ("test", "val", "train"):
        cohort = [(index, patient) for index, patient in sorted(mapping[split].items()) if patient not in claimed]
        patients = {patient for _, patient in cohort}
        kept[split] = cohort
        claimed.update(patients)
    return kept


def load_split(archive, split, cohort, resolution):
    pixels = archive[f"{split}_images"]
    labels = archive[f"{split}_labels"]
    size = EXPECTED_SPLITS[split]
    if pixels.shape != (size, resolution, resolution) or pixels.dtype != np.uint8 or labels.shape != (size, 14):
        raise ValueError(f"Unexpected array shape or pixel format for {split}")
    indices, patients = zip(*cohort)
    labels = labels[list(indices), PNEUMOTHORAX]
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"{split} must contain both binary classes")
    return torch.from_numpy(pixels[list(indices)]), torch.from_numpy(labels.astype(np.float32)), patients


def network():
    layers = []
    in_channels = 1
    for channels, kernel in ((16, 5), (32, 3), (64, 3), (96, 3)):
        layers.extend((
            nn.Conv2d(in_channels, channels, kernel, stride=2, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(),
        ))
        in_channels = channels
    layers.extend((nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Dropout(0.15), nn.Linear(96 * 4, 1)))
    return nn.Sequential(*layers)


def batches(data, batch_size, device, order=None):
    images, labels, _ = data
    order = torch.arange(len(images)) if order is None else order
    for index in order.split(batch_size):
        inputs = images[index].to(device, dtype=torch.float32).unsqueeze(1).div_(255)
        yield inputs, labels[index].to(device)


@torch.inference_mode()
def score(model, data, criterion, batch_size, device):
    model.eval()
    losses = []
    probabilities = []
    for images, labels in batches(data, batch_size, device):
        logits = model(images).squeeze(1)
        losses.append(criterion(logits, labels).item() * len(labels))
        probabilities.extend(logits.sigmoid().cpu().tolist())
    return sum(losses) / len(probabilities), probabilities


def split_summary(split, data):
    images, labels, patients = data
    return {
        "split": split,
        "images": len(images),
        "positives": int(labels.sum()),
        "patients": len(set(patients)),
    }


def scored_rows(data, scores, split):
    _, labels, patients = data
    return [
        {"split": split, "patient_id": patient, "reference_label": int(label), "score": value}
        for patient, label, value in zip(patients, labels.tolist(), scores, strict=True)
    ]


def measured(name, value, observed=(), unit="", scale=1, *, max_draws=500):
    metric = {"name": name, "split": "Held-out test", "value": None if value is None else value * scale, "unit": unit}
    if len(observed) * 5 >= max_draws * 4:
        ordered = sorted(observed)
        metric["interval"] = [percentile(ordered, fraction) * scale for fraction in (0.025, 0.975)]
    return metric


def held_out_report(test, scores, loss, lock, draws, seed):
    rows = scored_rows(test, scores, "test")
    points = list(zip(scores, test[1].tolist(), strict=True))
    ranked = ranking_metrics(points)
    print(f"Held-out AUROC {ranked['auroc']:.4f} | average precision {ranked['ap']:.4f}. Bootstrapping by patient.", flush=True)
    observed = bootstrap(rows, lock["threshold"], draws, seed)
    metrics = [
        measured("AUROC", ranked["auroc"], observed["ranking", "auroc"], max_draws=draws),
        measured("Average precision", ranked["ap"], observed["ranking", "ap"], max_draws=draws),
        measured("Weighted BCE loss", loss),
    ]

    thresholds = []
    for key, name, threshold in (("baseline", "Baseline", lock["baseline_threshold"]),
                                 ("selected", "Validation-selected", lock["threshold"])):
        values = threshold_metrics(points, threshold)
        thresholds.append({
            "name": name,
            "threshold": threshold,
            "counts": {count: values[count] for count in ("tp", "fp", "tn", "fn")},
            "metrics": [
                measured(label, values[metric], observed[key, metric], "%", 100, max_draws=draws)
                for metric, label in (("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("ppv", "Positive predictive value"))
            ],
        })

    baseline, selected = (threshold["counts"] for threshold in thresholds)
    added_tp = selected["tp"] - baseline["tp"]
    added_fp = selected["fp"] - baseline["fp"]
    added_fn = selected["fn"] - baseline["fn"]
    paired_changes = {}
    for key, label, count in (("flags", "Change in images flagged", added_tp + added_fp),
                              ("misses", "Change in reference-positive images missed", added_fn)):
        paired_changes[key] = {
            "count": count,
            **measured(label, 1000 * count / len(points), observed["paired", key], "per 1,000 images", max_draws=draws),
        }
    return {"metrics": metrics, "thresholds": thresholds, "pairedChanges": paired_changes}


def file_hash(path, algorithm="sha256"):
    with path.open("rb") as file:
        return file_digest(file, algorithm).hexdigest()


def runtime(device):
    return {
        "device": str(device), "torchVersion": torch.__version__,
        "pythonVersion": platform.python_version(), "threads": torch.get_num_threads(),
        "platform": platform.platform(),
    }


def replay(args, cohorts, device, dataset_hash, index_hash):
    prior, = json.loads(args.replay_summary.read_text(encoding="utf-8"))["runs"]
    provenance = prior["provenance"]
    if (prior["dataset"] != f"ChestMNIST {args.size} × {args.size}"
            or provenance["datasetSha256"] != dataset_hash or provenance["publisherIndexSha256"] != index_hash):
        raise ValueError("Dataset or publisher index differs from the reference summary")
    checkpoint_hash = file_hash(args.checkpoint)
    if provenance.get("checkpointSha256", checkpoint_hash) != checkpoint_hash:
        raise ValueError("Checkpoint differs from the reference summary")
    best = max(prior["history"], key=lambda epoch: (epoch["validationAP"], -epoch["epoch"]))
    if best["epoch"] != prior["selectedEpoch"] or provenance["checkpointSelection"] != CHECKPOINT_SELECTION:
        raise ValueError("Reference summary does not match the checkpoint selection rule")

    model = network().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(provenance["positiveWeight"], device=device))
    batch_size = provenance["batchSize"]
    with np.load(args.dataset, allow_pickle=False) as archive:
        validation = load_split(archive, "val", cohorts["val"], args.size)
        _, validation_scores = score(model, validation, criterion, batch_size, device)
        validation_ap = float(average_precision_score(validation[1].numpy(), validation_scores))
        lock = select_threshold(scored_rows(validation, validation_scores, "development"), prior["budgetPer1000"])
        baseline, selected = prior["thresholds"]
        if (baseline["threshold"] != BASELINE or selected["threshold"] != lock["threshold"]
                or lock["development_flags"] != prior["validationImagesFlagged"]
                or lock != prior.get("thresholdLock", lock) or validation_ap != best["validationAP"]
                or split_summary("Validation", validation) != prior["cohort"][1]):
            raise ValueError("Checkpoint did not reproduce the reference validation result and threshold lock")
        print(f"Verified frozen threshold {lock['threshold']:.6f} before loading test images.", flush=True)
        test = load_split(archive, "test", cohorts["test"], args.size)
        loss, scores = score(model, test, criterion, batch_size, device)

    report = held_out_report(test, scores, loss, lock, prior["bootstrapDraws"], provenance["seed"])
    paired_changes = report["pairedChanges"]
    if (split_summary("Held-out test", test) != prior["cohort"][2]
            or report["metrics"] != prior["metrics"] or report["thresholds"] != prior["thresholds"]
            or paired_changes != prior.get("pairedChanges", paired_changes)):
        raise ValueError("Checkpoint did not reproduce the reference held-out results")
    return {
        **prior, **report, "thresholdLock": lock, "replayRuntime": runtime(device),
        "provenance": {**provenance, "checkpointSha256": checkpoint_hash},
    }


def train(args, cohorts, device, dataset_hash, index_hash):
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    with np.load(args.dataset, allow_pickle=False) as archive:
        training = load_split(archive, "train", cohorts["train"], args.size)
        validation = load_split(archive, "val", cohorts["val"], args.size)
        train_pos = int(training[1].sum())
        weight = (len(training[1]) - train_pos) / train_pos
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
        model = network().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        history = []
        best_ap = -1
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0
            order = torch.randperm(len(training[0]), generator=generator)
            for images, labels in batches(training, args.batch_size, device, order):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images).squeeze(1), labels)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(labels)
            train_loss = loss_sum / len(order)
            val_loss, val_scores = score(model, validation, criterion, args.batch_size, device)
            val_ap = float(average_precision_score(validation[1].numpy(), val_scores))
            history.append({"epoch": epoch, "trainingLoss": train_loss, "validationLoss": val_loss, "validationAP": val_ap})
            if val_ap > best_ap:
                best_ap, best_epoch, best_val_scores = val_ap, epoch, val_scores
                best_state = deepcopy(model.state_dict())
            print(f"Epoch {epoch}/{args.epochs} | train {train_loss:.4f} | validation {val_loss:.4f} | validation AP {val_ap:.4f}", flush=True)

        lock = select_threshold(scored_rows(validation, best_val_scores, "development"), args.budget)
        selected = lock["threshold"]
        model.load_state_dict(best_state)
        print(f"Epoch {best_epoch} and score threshold {selected:.6f} frozen before loading test images.", flush=True)
        test = load_split(archive, "test", cohorts["test"], args.size)
        test_loss, test_scores = score(model, test, criterion, args.batch_size, device)

    report = held_out_report(test, test_scores, test_loss, lock, args.bootstrap, args.seed)
    result = {
        "model": "ChestMNIST CNN",
        "dataset": f"ChestMNIST {args.size} × {args.size}",
        "task": "Pneumothorax classification",
        "source": DATASET_SOURCE,
        "epochs": args.epochs,
        "selectedEpoch": best_epoch,
        "runDate": datetime.now(timezone.utc).date().isoformat(),
        "cohort": [
            split_summary("Training", training), split_summary("Validation", validation),
            split_summary("Held-out test", test),
        ],
        **report,
        "history": history,
        "thresholdLock": lock,
        "bootstrapDraws": args.bootstrap,
        "budgetPer1000": args.budget,
        "validationImagesFlagged": lock["development_flags"],
        "excludedImages": {split: total - len(cohorts[split]) for split, total in EXPECTED_SPLITS.items()},
        "provenance": {
            "datasetSha256": dataset_hash,
            "publisherIndex": INDEX_SOURCE,
            "publisherIndexSha256": index_hash,
            "checkpointSelection": CHECKPOINT_SELECTION,
            "splitPolicy": "Preserve the publisher's test set, then validation, then training. Drop earlier-stage rows for patients appearing in a later stage.",
            "referenceLabels": "Text-mined NIH ChestXray14 labels",
            "inputScaling": "Divide grayscale pixels by 255",
            "optimizer": "AdamW",
            "learningRate": 0.001,
            "positiveWeight": weight,
            "batchSize": args.batch_size,
            "seed": args.seed,
            **runtime(device),
        },
    }
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({name: weight.cpu() for name, weight in best_state.items()}, args.checkpoint)
        result["provenance"]["checkpointSha256"] = file_hash(args.checkpoint)
    return result


def run(args):
    if file_hash(args.dataset, "md5") != DATASET_MD5[args.size]:
        raise ValueError(f"Dataset bytes do not match the publisher's ChestMNIST {args.size} checksum")
    dataset_hash = file_hash(args.dataset)
    index_hash = file_hash(args.index)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.use_deterministic_algorithms(True)
    cohorts = verified_splits(args.index)
    print("Images by split:", {key: len(rows) for key, rows in cohorts.items()}, flush=True)
    action = replay if args.replay_summary else train
    result = action(args, cohorts, device, dataset_hash, index_hash)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": [result]}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Aggregate results written to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Where to save trained weights, or the weights to load for replay")
    parser.add_argument("--replay-summary", type=Path, help="Verify this aggregate using the saved checkpoint and frozen thresholds")
    parser.add_argument("--size", type=int, choices=DATASET_MD5, default=28)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--budget", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.bootstrap) < 1 or not 0 <= args.budget <= 1000:
        parser.error("epochs, batch size, threads and bootstrap draws must be positive and budget must be in [0, 1000]")
    if args.replay_summary and not args.checkpoint:
        parser.error("--replay-summary requires --checkpoint")
    paths = [path.resolve() for path in (args.dataset, args.index, args.output, args.checkpoint, args.replay_summary) if path]
    if len(paths) != len(set(paths)):
        parser.error("dataset, index, output, checkpoint and reference summary must use distinct paths")
    run(args)


if __name__ == "__main__":
    main()
