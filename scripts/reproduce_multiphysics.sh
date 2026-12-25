#!/usr/bin/env bash
set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"

echo "=== [1/3] Unified Rigid+Soft+Cloth Single-GNN Multiphysics (458 Hz) ==="
"$PY" "$BUNDLE_DIR/nedo-rigid-elastic/run_unified_multiphysics.py"

echo ""
echo "=== [2/3] Sealed Pressurized Airbag + Soft Bunny + 5-Finger Hand ==="
"$PY" "$BUNDLE_DIR/nedo-rigid-elastic/run_sealed_airbag_bunny.py"

echo ""
echo "=== [3/3] 100:1 Mass-Ratio AVBD-NeDO Hydraulic Press Showcase ==="
"$PY" "$BUNDLE_DIR/nedo-rigid-elastic/run_avbd_nedo_demo.py"
