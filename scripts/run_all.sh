#!/usr/bin/env bash
# Re-run the verifier-gated RSI loop for all 31 virtual organs, then rebuild
# the web data used by docs/index.html.
#
# Usage: bash scripts/run_all.sh
# Each organ's run_rsi.py loads its cached perturbation library from data/*.npy
# when present; delete a cache file to regenerate it from the simulator.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
if [ -x ".venv/bin/python" ]; then PY=".venv/bin/python"; fi

for d in [0-9][0-9]_*; do
  [ -d "$d" ] || continue
  echo "=== ${d} ==="
  "$PY" "${d}/run_rsi.py"
done

echo "=== export web data ==="
"$PY" scripts/export_web_data.py
