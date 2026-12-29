# External pneumothorax evaluation

**Status:** The cohort builder, threshold lock, and aggregate report have synthetic test coverage. Real inference and external performance are blocked pending authorized files and checkpoint review.

## Access and protocol

- Obtain credentialed MIMIC-CXR-JPG v2.1.0 access, complete the required training, and accept the applicable agreement before using the files. Keep metadata, images, path indexes, case identifiers, score tables, and run logs in approved private storage. Commit code and synthetic inputs only. Review aggregate results and small cells before publication. [Dataset files](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) · [Data license](https://physionet.org/content/mimic-cxr-jpg/view-license/2.1.0/)
- The provided scorer targets TorchXRayVision's NIH checkpoint `densenet121-res224-nih`. Review the exact upstream artifact and document training and model-selection sources before treating MIMIC as independent. Supply the official file using its upstream name and an independently checked SHA-256. The package loads a serialized model, so use the reviewed upstream artifact and an isolated environment. The scorer uses each model's published operating point as represented by a normalized score of 0.50. These scores are not calibrated probabilities. The older lab checkpoint is a separate artifact and is outside this runner. [Model configuration and scoring code](https://raw.githubusercontent.com/mlmed/torchxrayvision/1.5.7/torchxrayvision/models.py)
- Make `protocol.json` privately. It must include `dataset` (`MIMIC-CXR-JPG v2.1.0`), `status` (`documented` after owner review, or `exploratory` when independence is unknown), `training_exposure`, and `exclusions`. For documented status, include `independence_evidence` and prespecified integer `minimum_positive_patients` and `minimum_negative_patients` based on a precision target. Check the cohort-flow file before scoring. Review the actual interval widths before making a quantitative claim. The software checks declarations and counts; it cannot independently authenticate the training history.
- Prespecify a review-volume budget before test scoring. Use the official validation split for development and the official test split for evaluation. If either is too sparse, stop and amend the protocol before looking at test outcomes.

## Build and run

Commands assume repository root and an authorized data directory `artifacts/mimic`, or an equivalent private workspace. Use the full metadata, split and path index when building the cohort, even if you acquire only eligible JPGs. The builder selects AP or PA studies containing exactly one image. It keeps explicit binary report-derived labels and counts missing and uncertain labels as exclusions. The output is image-level, grouped by patient.

```sh
python3 build_mimic_cohort.py \
  --metadata artifacts/mimic/mimic-cxr-2.0.0-metadata.csv.gz \
  --split artifacts/mimic/mimic-cxr-2.0.0-split.csv.gz \
  --labels artifacts/mimic/mimic-cxr-2.0.0-chexpert.csv.gz \
  --filenames artifacts/mimic/IMAGE_FILENAMES \
  --output-dir artifacts/external

python3.11 -m venv .venv-external
.venv-external/bin/python -m pip install -r requirements-external-inference.txt
```

Check `artifacts/external/cohort-flow.json`. Use a separate authorized development-only sample for the inference smoke run. The following shell function scores and binds one split to its reference manifest. Set `CXR_WEIGHT_FILE` and `CXR_WEIGHT_SHA256` to the reviewed artifact and checksum, and `CXR_REVIEW_BUDGET` to the approved flags per 1,000 images.

```sh
cxr_score_split() {
  cxr_split=$1
  .venv-external/bin/python infer_xrv.py \
    --split "$cxr_split" --reference "artifacts/external/$cxr_split.csv" \
    --images artifacts/mimic --checkpoint "$CXR_WEIGHT_FILE" \
    --checkpoint-sha256 "$CXR_WEIGHT_SHA256" \
    --output "artifacts/external/$cxr_split-scores.csv" \
    --metadata "artifacts/external/$cxr_split-scorer.json" &&
  python3 external_eval.py export \
    --split "$cxr_split" --reference "artifacts/external/$cxr_split.csv" \
    --scores "artifacts/external/$cxr_split-scores.csv" \
    --scoring-metadata "artifacts/external/$cxr_split-scorer.json" \
    --output "artifacts/external/$cxr_split-predictions.csv" \
    --run-output "artifacts/external/$cxr_split-run.json"
}

cxr_score_split development &&
python3 external_eval.py select \
  --predictions artifacts/external/development-predictions.csv \
  --run artifacts/external/development-run.json \
  --protocol artifacts/external/protocol.json --budget "$CXR_REVIEW_BUDGET" \
  --output artifacts/external/threshold.json
```

Review and freeze the protocol and lock before scoring any test images. Keep the lock and run metadata in the private workspace. Compare both thresholds on the identical test export.

```sh
cxr_score_split test &&
python3 external_eval.py report \
  --development artifacts/external/development-predictions.csv \
  --development-run artifacts/external/development-run.json \
  --test artifacts/external/test-predictions.csv \
  --test-run artifacts/external/test-run.json \
  --protocol artifacts/external/protocol.json \
  --threshold-lock artifacts/external/threshold.json \
  --output artifacts/external/report.md
```

The report rejects changed model identity, preprocessing, protocol, or development input. It reports aggregate confusion counts, operating-point metrics, ranking metrics, and patient-bootstrap intervals without individual error scores or identifiers. Interpret discordance against the report-derived reference. A real release requires an authorized clean-environment rerun, independent metric reconciliation, and owner approval of the publication copy. A passing synthetic run verifies software behavior.
