# Pneumothorax model evaluation for a local review decision

A radiology informatics reviewer wants to know whether a pneumothorax model warrants further local evaluation. This retrospective ChestMNIST benchmark compares two thresholds for the same CNN. The reviewer examines how many images each threshold would flag and how many reference-positive images it would miss. Clinical decisions and effects on reading time or patient outcomes are outside the study’s scope.

## How the benchmark was run

1. **Build patient-disjoint cohorts.** Use ChestMNIST 28 × 28 images, their binary pneumothorax labels, and the publisher’s image index to link repeat images to patients. Preserve the full publisher test split, then remove patients already assigned to test from validation and training. Give validation priority over training. This removed three validation images and nine training images.
2. **Freeze the checkpoint and threshold.** Train the CNN using the training cohort. Choose the epoch with the highest validation average precision, taking the earliest epoch in a tie. Epoch 7 of 8 was selected. Set a budget of 250 flags per 1,000 validation images and choose the threshold that flags the most validation images within that budget. Scores meeting or exceeding the threshold are flagged, so tied scores stay together. The lock records the threshold, budget, rule, and digest of the development rows before test scoring.
3. **Compare both thresholds on held-out images.** Apply the 0.50 baseline and the locked threshold to the same test scores. Counts are image-level because each image has its own score, flag, and reference label. Keep a patient’s images together during splitting and resampling to account for correlation among repeat images.

## Held-out ChestMNIST results

The test cohort contains **22,433 images from 6,188 patients**. Of those images, 1,089 (4.85%) have a positive pneumothorax reference label. The validation-selected threshold of **0.629133** flagged 2,804 of 11,216 validation images, exactly 250.0 per 1,000. The rates below use all test images as the denominator. Changes are the selected threshold minus the baseline. [Aggregate benchmark results](../reports/chestmnist.json)

| Held-out outcome | Baseline 0.50 | Selected 0.629133 | Change | Paired 95% interval for change |
| --- | ---: | ---: | ---: | ---: |
| Images flagged | 9,015 | 5,973 | −3,042 | |
| Reference-positive images missed | 324 | 484 | +160 | |
| Flags per 1,000 images | 401.9 | 266.3 | −135.6 | −141.3 to −130.4 |
| Misses per 1,000 images | 14.4 | 21.6 | +7.1 | +5.4 to +8.9 |

The locked threshold removed 3,042 flags, including 160 on images with positive reference labels. It achieved the validation budget but produced 266.3 flags per 1,000 test images. The volume cap determines where to place the threshold on validation scores. A different fraction of test images can score above that same threshold.

The paired percentile intervals come from 500 draws with seed 42. Each draw samples whole test patients with replacement and uses the resulting images for both fixed thresholds. The interval is computed from the differences across draws. It captures test-cohort sampling uncertainty for this checkpoint and these thresholds.

## Reproduce the benchmark

The original aggregate was checked against the saved checkpoint before any retraining. Rescoring reproduced the validation selection and held-out operating points and ranking metrics. The aggregate records the dataset and publisher index digests, the checkpoint selection rule and checksum, the reconstructed threshold lock, the seed, and the replay environment. The historical summary lacked a checkpoint checksum, so the public aggregate records the checksum of the weights that reproduced its metrics.

Use the saved `chestmnist-cnn.pt`, the two public input files, and the pinned training environment. If the saved weights are unavailable, the README gives a fresh training command that produces its own aggregate and checkpoint. Training on a different device or runtime can yield different scores. [Inputs and environment setup](../README.md#train-a-chestmnist-research-baseline)

From the repository root on an Apple Silicon Mac with MPS, replay the recorded run and write an aggregate-only result.

```sh
.venv-training/bin/python train_chestmnist.py \
  --dataset artifacts/chestmnist/chestmnist.npz \
  --index artifacts/chestmnist/chestmnist_split_info.csv \
  --checkpoint artifacts/chestmnist/chestmnist-cnn.pt \
  --replay-summary reports/chestmnist.json \
  --device mps \
  --output artifacts/chestmnist/replayed.json
```

## Synthetic verification

The synthetic fixture checks the evaluator with invented labels and scores. Its locked threshold of 0.78 reduced flags from 7 to 3 and increased misses from 2 to 3 on 12 test images. Run `sh scripts/verify-synthetic.sh` from the repository root with Python 3.11 or later to run the tests and regenerate the committed fixture report. [Synthetic verification report](../reports/synthetic.md)

## Reviewer decision

The selected threshold **missed the held-out review budget** by 16.3 flags per 1,000 images and missed 160 more reference-positive images than the 0.50 baseline. This operating point falls short of the benchmark’s review-volume target. The 28 × 28 images discard detail available in the source images, and the text-mined reference labels can disagree with direct image review. Both limitations affect the relevance of the measured trade-off to a local cohort. [MedMNIST](https://medmnist.com/) · [NIH dataset paper](https://arxiv.org/abs/1705.02315)

Evidence for a further local study would include authorized images representative of the intended population at the intended resolution, a reviewed image-level reference, and patient-disjoint development and test cohorts with documented checkpoint independence. Prespecify the review budget, acceptable miss rate, and precision target before test scoring. Report aggregate counts and patient-level uncertainty for both operating points, and review small cells before sharing.

The authorized MIMIC-CXR-JPG workflow is a separate future evaluation of the TorchXRayVision checkpoint. The NIH lab Keras workflow likewise uses its own checkpoint and input manifests. [External evaluation runbook](../EXTERNAL_EVALUATION.md) · [NIH/Keras instructions](../README.md#run-on-authorized-data)
