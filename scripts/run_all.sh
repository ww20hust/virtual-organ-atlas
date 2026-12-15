#!/usr/bin/env bash
# Re-run the verifier-gated RSI loop for all eight virtual organs, then rebuild
# the web data used by docs/index.html.
#
# Usage: bash scripts/run_all.sh
# Each organ's run_rsi.py loads its cached perturbation library from data/*.npy
# when present; delete a cache file to regenerate it from the simulator.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi

for d in 01_virtual_cardiomyocyte \
         02_virtual_hepatocyte \
         03_virtual_tumor_immune \
         04_virtual_gut_epithelium \
         05_virtual_alveolus \
         06_virtual_beta_cell \
         07_virtual_oocyte \
         08_virtual_neural_stem_cell; do
  echo "=== ${d} ==="
  "$PY" "${d}/run_rsi.py"
done

echo "=== export web data ==="
"$PY" scripts/export_web_data.py
