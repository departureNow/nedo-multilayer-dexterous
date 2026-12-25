#!/usr/bin/env bash
set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"

echo "=== Full 6-Category x 10-Garment Zero-Tuning Regression (Stage 25 Champion) ==="
echo "Tip: pass --only 01_crew_tnlc042,07_trousers_pl001 --no-usd for a fast 15s smoke check."
"$PY" "$BUNDLE_DIR/nedo-rigid-elastic/bench_multi_garment_fold.py" "$@"
