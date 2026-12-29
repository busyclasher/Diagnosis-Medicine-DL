#!/bin/sh
# Run from the repository root. No dependencies beyond Python and shell utilities.
set -eu

cxr_python=${CXR_PYTHON:-python3}
cxr_run_dir=$(mktemp -d)
trap 'rm -r "$cxr_run_dir"' EXIT

"$cxr_python" -m unittest discover -s tests -v
"$cxr_python" acceptance.py export \
  --reference fixtures/reference.csv --scores fixtures/scores.csv \
  --output "$cxr_run_dir/predictions.csv"
"$cxr_python" acceptance.py select \
  --predictions "$cxr_run_dir/predictions.csv" --budget 250 \
  --output "$cxr_run_dir/threshold.json"
"$cxr_python" acceptance.py report \
  --predictions "$cxr_run_dir/predictions.csv" \
  --threshold-lock "$cxr_run_dir/threshold.json" \
  --provenance fixtures/provenance.json --bootstrap 500 --seed 42 \
  --output "$cxr_run_dir/report.md"

if ! cmp -s reports/synthetic.md "$cxr_run_dir/report.md"; then
  diff -u reports/synthetic.md "$cxr_run_dir/report.md" >&2 || true
  exit 1
fi
printf '%s\n' 'Synthetic report matches the committed report byte for byte.'
