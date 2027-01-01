# Pneumothorax model evaluation for a local review decision

A radiology informatics reviewer needs to decide whether a chest X-ray model warrants further local evaluation. The reviewer compares the model’s 0.50 baseline with a threshold chosen to fit a prespecified review budget. The question is how many images the second threshold would flag for review and how many reference-positive images it would miss on the same held-out cohort. The scope is retrospective research. The decision is whether to invest in further evaluation. Clinical use and its effects on reading time, diagnosis, and patient outcomes are outside the study’s scope.

## From input records to a locked comparison

1. **Build the cohorts.** Use one reference row per eligible image with an image ID, a patient ID, a binary pneumothorax reference label, and a development or test split. Document the label source and exclusions, including missing or uncertain labels. Join one model score to each reference by image ID. The evaluator checks for matching keys and patient overlap between the splits.
2. **Select and lock the threshold.** Set a budget in flags per 1,000 images before examining test results. Using development scores alone, select the threshold that flags the most development images within budget. An image is flagged when its score meets or exceeds the threshold, so tied scores stay together. The lock records the budget, threshold, rule, and a digest of the development rows.
3. **Evaluate on held-out images.** Verify the lock and apply both thresholds to the same test images. Compare flag volume and missed reference positives alongside the confusion counts and uncertainty intervals. The development budget guides selection. The held-out flag rate shows how much review volume the selected threshold would generate on that cohort.

Each score, flag, and reference label belongs to an image, so the counts are image-level. All images from a patient belong to a single split, preventing repeat images from the same patient from crossing into held-out evaluation. The bootstrap samples whole test patients with replacement and carries all their images into each draw. This accounts for dependence among repeat images while keeping both thresholds fixed and the metrics image-level.

## Worked synthetic example

The fixture uses invented labels and scores. With a development budget of 250 flags per 1,000 images, the procedure selected **0.78**, which flagged 3 of 12 development images. The [verified synthetic report](../reports/synthetic.md) gives the following comparison on the same 12 held-out images from six patients. Five images have positive reference labels.

| Test outcome | Baseline 0.50 | Locked threshold 0.78 | Change in image count |
| --- | ---: | ---: | ---: |
| Images flagged, out of 12 | 7 | 3 | −4 |
| Reference-positive images missed, out of 5 | 2 | 3 | +1 |

The higher threshold removed four flags. Three were on reference-negative images and one was on a reference-positive image, which became an additional miss. This illustrates the trade-off the reviewer would assess with real data. The counts verify the comparison logic using synthetic inputs.

## Evidence needed for real data

Before examining held-out results, record the local review budget, the tolerable miss rate, and the precision needed to judge both. Use authorized images and a documented reference that fits the proposed population and task. Record cohort flow and label exclusions, confirm that development and test patients are disjoint, and review the checkpoint’s training and model-selection history for overlap. Treat results as exploratory where checkpoint independence remains unverified.

| Workflow | Inputs still needed for a real-data run |
| --- | --- |
| NIH lab checkpoint and Keras | Authorized NIH lab images and binary references, patient manifests for development and test, a training-only normalization manifest and images, and the exact `pretrained_model.h5` with its checksum and training provenance. The [NIH/Keras instructions](../README.md#run-on-authorized-data) describe the inputs and scorer. |
| MIMIC-CXR-JPG and TorchXRayVision | Authorized MIMIC-CXR-JPG v2.1.0 images, metadata, official split, report-derived labels, and the complete image filename index. Supply the reviewed `densenet121-res224-nih` checkpoint and its independently checked SHA-256. Document its training and model-selection sources, then lock the protocol and threshold on the official validation split before test scoring. See the [external evaluation runbook](../EXTERNAL_EVALUATION.md). |

For the local review, present aggregate cohort counts, confusion counts, flags and misses per 1,000 images, and patient-bootstrap intervals. Keep images, identifiers, and individual scores private, and review small cells before sharing. Compare both operating points with the prespecified budget and tolerance for misses. Check whether the intervals are precise enough to support a decision and account for uncertainty in the reference labels.

## Reproduce the example

Run from the repository root with Python 3.11 or later.

```sh
python3 -m venv --without-pip .venv
CXR_PYTHON=.venv/bin/python sh scripts/verify-synthetic.sh
```

The [verification script](../scripts/verify-synthetic.sh) runs the tests, rebuilds the report from the committed [reference labels](../fixtures/reference.csv) and [scores](../fixtures/scores.csv), and checks that the result matches the committed report byte for byte. It uses 500 patient-bootstrap draws with seed 42.
