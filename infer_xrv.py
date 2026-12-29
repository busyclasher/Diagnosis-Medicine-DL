"""Score authorized MIMIC-CXR-JPG images with the pinned NIH TorchXRayVision model."""

import argparse
import csv
import json
from importlib.metadata import version
import math
from pathlib import Path
import re
import sys

from acceptance import FINDING, REFERENCE, SCORES, read_csv, validate_cohort, write_text
from external_eval import digest
from infer_keras import image_path

MODEL = "densenet121-res224-nih"
WEIGHT_NAME = "nih-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"
DATASET = "MIMIC-CXR-JPG v2.1.0"
LABEL_SOURCE = "CheXpert report-derived study labels for single frontal image studies"


def score(args):
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    references = read_csv(args.reference, (*REFERENCE, "image_path"))
    validate_cohort(references, (args.split,))
    checkpoint = args.checkpoint.resolve()
    if (checkpoint.name != WEIGHT_NAME or not re.fullmatch("[0-9a-f]{64}", args.checkpoint_sha256)
            or digest(checkpoint) != args.checkpoint_sha256):
        raise ValueError("Supply the reviewed NIH checkpoint with its upstream filename and verified SHA-256")
    root = args.images.resolve()
    cases = [(key, image_path(root, row["image_path"])) for key, row in sorted(references.items())]
    if len({path for _, path in cases}) != len(cases):
        raise ValueError("Image path appears more than once")

    import skimage.io
    import torch
    import torchxrayvision as xrv

    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    model = xrv.models.DenseNet(weights=MODEL, cache_dir=str(checkpoint.parent)).eval()
    index = model.targets.index(FINDING)
    if model.op_threshs is None or not math.isfinite(float(model.op_threshs[index])):
        raise ValueError("The upstream pneumothorax operating point is unavailable")
    center = xrv.datasets.XRayCenterCrop()
    resize = xrv.datasets.XRayResizer(224)

    def prepare(path):
        pixels = skimage.io.imread(path)
        if pixels.ndim != 2 or pixels.dtype.name != "uint8":
            raise ValueError("Expected an 8-bit grayscale MIMIC-CXR JPG")
        return torch.as_tensor(resize(center(xrv.datasets.normalize(pixels, 255)[None])))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SCORES)
        writer.writeheader()
        for start in range(0, len(cases), args.batch_size):
            batch = cases[start:start + args.batch_size]
            values = model(torch.stack([prepare(path) for _, path in batch]))[:, index].tolist()
            for (key, _), value in zip(batch, values, strict=True):
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Model returned an invalid pneumothorax score")
                writer.writerow({"example_id": key, "finding": FINDING, "score": value})
    metadata = {
        "dataset": DATASET, "label_source": LABEL_SOURCE, "checkpoint": MODEL,
        "checkpoint_sha256": args.checkpoint_sha256, "scores_sha256": digest(args.output),
        "preprocessing": "8-bit grayscale mapped to [-1024, 1024], XRV center crop and resize to 224 pixels",
        "score_semantics": "Upstream operating-point-normalized score; 0.50 is the upstream operating point, not a calibrated probability",
        "split": args.split, "reference_sha256": digest(args.reference),
        "runtime": f"Torch {torch.__version__}; XRV {version('torchxrayvision')}; CPU; batch {args.batch_size}",
    }
    write_text(args.metadata, json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "images", "checkpoint", "output", "metadata"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    try:
        if len({p.resolve() for p in (args.reference, args.checkpoint, args.output, args.metadata)}) != 4:
            raise ValueError("Use distinct paths for inputs and outputs")
        score(args)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
