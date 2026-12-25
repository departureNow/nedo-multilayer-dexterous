#!/usr/bin/env bash
set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-python3}"

echo "=== 9-Cone Sharp-Tip Cloth Drop A/B Benchmark (1-Way vs 2-Way Reverse BV-CF) ==="
if command -v xvfb-run >/dev/null 2>&1; then
  xvfb-run -a -s "-screen 0 1280x1024x24" "$PY" "$BUNDLE_DIR/nedo-rigid-elastic/bench_cloth_cone_tips.py"
else
  "$PY" "$BUNDLE_DIR/nedo-rigid-elastic/bench_cloth_cone_tips.py"
fi
