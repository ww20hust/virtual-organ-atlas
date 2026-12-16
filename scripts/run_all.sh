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

# Frozen benchmark suites (data/benchmark_suite.npz, benchmark_gold.npz, benchmark_meta.json):
# build them only if missing -- they are pre-registered and must not be regenerated silently.
if [ ! -f "09_virtual_kidney_nephron/data/benchmark_suite.npz" ]; then
  echo "=== build frozen benchmark suites ==="
  "$PY" scripts/build_benchmarks.py --all
fi

for d in [0-9][0-9]_*; do
  [ -d "$d" ] || continue
  echo "=== ${d} ==="
  "$PY" "${d}/run_rsi.py"
done

echo "=== benchmark manifest ==="
"$PY" scripts/summarize_benchmarks.py || true

echo "=== export web data ==="
"$PY" scripts/export_web_data.py
