# Pneumothorax threshold evaluation

**Synthetic fixture only. No radiographs, checkpoint, or model performance.**

The evaluation unit is one image. Patient IDs group repeat images for split checks and uncertainty.

## Provenance

- **Dataset** 24 invented image records representing 12 invented patients
- **Label source** Hand-authored binary test labels
- **Checkpoint** None. Input scores were authored for the fixture.
- **Preprocessing** None. No images were used.
- **Training exposure** Not applicable to authored scores.
- **Exclusions** None.
- **Frozen development rows SHA-256** `97f1739fb6ba09c42ef6c8788117b568e20c5494ddf7a6cbd21c60b6ae6027d8`
- **Scored test rows SHA-256** `d16d649a8d29d0da7ce25db11769b776ba1f857886e9b46283520cab3861e164`

## Cohort

| Split | Images | Patients | Positives | Prevalence |
| --- | ---: | ---: | ---: | ---: |
| development | 12 | 6 | 5 | 41.7% |
| test | 12 | 6 | 5 | 41.7% |

## Threshold comparison

The development review budget is 250 flags per 1,000 images.
The selected threshold flagged 3 of 12 development images.
Maximize development flags within budget; keep tied scores together; score >= threshold. If no score group fits, the rule selects no flags.

| Test metric | Default (0.5) | Selected (0.78) |
| --- | ---: | ---: |
| TP | 3 | 2 |
| FP | 4 | 1 |
| TN | 3 | 6 |
| FN | 2 | 3 |
| Sensitivity | 0.600 (95% CI 0.200 to 1.000; 500/500 valid) | 0.400 (95% CI 0.000 to 0.833; 500/500 valid) |
| Specificity | 0.429 (95% CI 0.000 to 0.778; 500/500 valid) | 0.857 (95% CI 0.571 to 1.000; 500/500 valid) |
| PPV | 0.429 (95% CI 0.250 to 0.500; 499/500 valid) | 0.667 (95% CI 0.500 to 1.000; 461/500 valid) |
| Flags / 1,000 | 583.333 (95% CI 250.000 to 916.667; 500/500 valid) | 250.000 (95% CI 0.000 to 500.000; 500/500 valid) |
| Missed positives / 1,000 | 166.667 (95% CI 0.000 to 333.333; 500/500 valid) | 250.000 (95% CI 83.333 to 416.667; 500/500 valid) |

## Ranking metrics

| Test metric | Estimate |
| --- | ---: |
| AUROC | 0.657 (95% CI 0.389 to 0.887; 500/500 valid) |
| Average precision | 0.564 (95% CI 0.513 to 0.833; 500/500 valid) |

Percentile intervals resample whole test patients with replacement (500 draws, seed 42).
Thresholds stay fixed in every draw. Zero denominators are NA. Ranking metrics require both labels.
Intervals need at least two test patients and 80% valid draws.

## Selected-threshold error examples

| Error | Example | Reference | Score |
| --- | --- | ---: | ---: |
| False positive | False positive 1 | 0 | 0.950 |
| False negative | False negative 1 | 1 | 0.410 |
| False negative | False negative 2 | 1 | 0.480 |

This report does not measure clinical workflow outcomes.
