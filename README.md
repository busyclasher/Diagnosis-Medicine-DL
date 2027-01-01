# Chest X-ray AI Acceptance Testing

A radiology informatics reviewer can use this retrospective workflow to compare two operating points for a pneumothorax model before deciding whether it warrants local testing. The report shows how many images each threshold flags and how many reference-positive images it misses. The evaluation unit is **one chest X-ray image**. Multiple images from the same patient travel together in the cohort split and bootstrap. No exam-level aggregation or clinical workflow outcome is measured.

[Read the pneumothorax use-case study](docs/USE_CASE_STUDY.md) for the reviewer’s decision, the worked synthetic example, and the evidence needed for a local evaluation.

## Results

[Open the synthetic verification report](reports/synthetic.md). It tests the wiring and metric calculations with invented labels and scores. A real-data result is pending the checkpoint, images, and patient manifests.

| Synthetic test result | Default threshold 0.50 | Development-selected threshold 0.78 |
| --- | ---: | ---: |
| Images flagged, out of 12 | 7 | 3 |
| Positive images missed, out of 5 | 2 | 3 |

The [inference notebook](01-ai-for-medical-diagnosis/C1W1_Assignment.ipynb) exports predictions and the [evaluation notebook](01-ai-for-medical-diagnosis/C1W2_Assignment.ipynb) reads them. Both call the same scripts used below. Run the portfolio section at the top of each notebook. The original lab cells below it still have their own dependencies. [Brain MRI segmentation](01-ai-for-medical-diagnosis/C1W3_Assignment.ipynb) is an optional appendix.

## Provenance and open inputs

- **Development and test cohorts.** The original notebook references NIH chest images and a lab-provided DenseNet121 checkpoint with a 14-label sigmoid head. Pneumothorax is the ninth output in the notebook's label order. The saved notebook reports training/validation patient overlap and no overlap with the supplied test split. The exact checkpoint training cohort and actual evaluation patient IDs were unavailable for this implementation. The NIH data release describes the source dataset, and the original paper describes its report-derived labels. [NIH Clinical Center dataset release](https://www.cc.nih.gov/news/2017/octnov2017/story-octnov-05-mm) · [Original dataset paper](https://arxiv.org/abs/1705.02315)
- **Checkpoint.** Obtain the exact lab file `models/nih/pretrained_model.h5` through your authorized workspace. The scoring script records its SHA-256, the TensorFlow version, and the normalization parameters. The standalone scorer recreates the model architecture and loads the full task checkpoint.
- **Images and labels.** Supply authorized images and an image-level binary reference for the same observation. For the original lab, the relevant assets are `data/nih/images-small/`, `train-small.csv`, `valid-small.csv`, and `test.csv` under `data/nih/`. Rebuild patient-disjoint development and test inputs before threshold selection. If evaluating another authorized cohort, document its label source and its relationship to checkpoint training. [Stanford CheXpert](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) is a candidate for a separate-cohort study subject to access terms, suitable pneumothorax references, and evidence of checkpoint independence. No cohort from that release was used here.
- **Preprocessing.** RGB, nearest-neighbor resize to 320 × 320, then channel-wise centering and scaling using up to 100 normalization images. The scorer makes that sample deterministic. This mirrors the notebook's evaluation preprocessing recipe with explicit sampling. Equivalence to the original saved scores is unverified.

### Input contracts

| File | Required fields |
| --- | --- |
| `artifacts/reference.csv` | `example_id,patient_id,finding,reference_label,split,image_path`. Use `Pneumothorax`, `0` or `1`, and `development` or `test`. |
| `artifacts/normalization.csv` | `example_id,patient_id,image_path`. Use a training-only source, disjoint from development and test. Image paths in both files are relative to `artifacts/images/`. |
| `artifacts/metadata.json` | Nonempty `dataset`, `label_source`, and `exclusions` strings. Record the cohort versions, label mapping, and uncertain or missing labels excluded before export, with exclusion counts by split. |
| Optional checkpoint training manifest | `patient_id` in the same verified namespace as evaluation and normalization. Add `independence_evidence` to metadata describing provenance and completeness. Use `--training-patients artifacts/training_patients.csv` to check for overlap. Without it, the inference output is labeled exploratory. |

The export rejects uncertain labels rather than silently treating them as negative. It also checks uniqueness, exact prediction/reference key agreement, scores in `[0,1]`, and patient separation between development and test. If you already have authorized scores for this exact checkpoint and cohort, the scorer's output format is `example_id,finding,score`. Supply matching provenance with `status`, `dataset`, `label_source`, `checkpoint`, `preprocessing`, `training_exposure`, and `exclusions`. Use `exploratory` when checkpoint independence is unknown. A `documented` report requires `independence_evidence`; the report records that evidence, and the reviewer must assess it.

## Reproduce the synthetic report

The evaluator and tests need Python 3.11 or later and use the standard library. Run from the repository root.

```sh
python3 -m venv --without-pip .venv
CXR_PYTHON=.venv/bin/python sh scripts/verify-synthetic.sh
```

The verification script runs the unit tests, regenerates the report in a temporary directory, and fails if it differs byte for byte from the checked-in report. The [GitHub Actions workflow](.github/workflows/synthetic.yml) runs the same check on Python 3.11 and 3.14 without lab assets or inference dependencies.

## External cohort extension

The [external evaluation runbook](EXTERNAL_EVALUATION.md) covers a MIMIC-CXR-JPG cohort, separate development and test scoring, and an aggregate-only report. The external workflow is exercised with synthetic test inputs. No external model performance is reported.

## Run on authorized data

For scoring, use Python 3.11 on a platform with a compatible TensorFlow 2.15.1 CPU wheel. Install the separate inference requirements. The real-data path is implemented and awaits the assets listed above. The example budget of 250 flags per 1,000 images is a portfolio assumption. Set and record a budget on development data before opening the test results.

```sh
python3.11 -m venv .venv-inference
.venv-inference/bin/python -m pip install -r requirements-inference.txt
.venv-inference/bin/python infer_keras.py --reference artifacts/reference.csv --normalization artifacts/normalization.csv --images artifacts/images --checkpoint artifacts/pretrained_model.h5 --metadata artifacts/metadata.json --output artifacts/scores.csv --provenance artifacts/provenance.json
.venv-inference/bin/python acceptance.py export --reference artifacts/reference.csv --scores artifacts/scores.csv --output artifacts/predictions.csv
.venv-inference/bin/python acceptance.py select --predictions artifacts/predictions.csv --budget 250 --output artifacts/threshold.json
.venv-inference/bin/python acceptance.py report --predictions artifacts/predictions.csv --threshold-lock artifacts/threshold.json --provenance artifacts/provenance.json --bootstrap 500 --seed 42 --output artifacts/report.md
```

Add the optional training-manifest flag to the inference command when the manifest is available. The selection step uses development scores only. It selects the largest flag count within budget, keeps ties together, and stores the rule, threshold, and development digest. The report checks the lock against the development rows. It uses a fixed baseline of 0.50, computes both operating points on the same test records, and shows patient-cluster bootstrap intervals. Undefined estimates are reported as NA. Intervals need at least two test patients and 80% valid draws.

Reports default to anonymous error examples. The optional `--show-example-ids` flag is for authorized private review and helps trace error rows back to the exported scores. Keep restricted images, weights, predictions, and identifiers in the ignored `artifacts/` directory.
