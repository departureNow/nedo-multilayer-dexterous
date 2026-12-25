#!/usr/bin/env bash
set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"

echo "=== [1/2] Multi-Layer Cloth Grasping Benchmark (Standard 65N: 2,4,8,12 layers) ==="
"$PY" "$BUNDLE_DIR/nedo-rigid-elastic/bench_max_layers_pinch.py" \
  --layers 2,4,8,12 --fn-limit 65 --save-rollout

echo ""
echo "=== [2/2] High-Force & Physical Jaw Limit Benchmark (95N: 14,18 layers) ==="
"$PY" "$BUNDLE_DIR/nedo-rigid-elastic/bench_max_layers_pinch.py" \
  --layers 14,18 --fn-limit 95 --save-rollout
