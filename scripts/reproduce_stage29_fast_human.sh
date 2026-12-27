#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${BUNDLE_ROOT}/nedo-rigid-elastic"

echo "=== Running Stage 29 Unified A/B Suite (Comoving Frame + Non-Tearing BodyDAT + Decoupled Sliding) ==="
python bench_fast_human_and_crumple.py --part stage29 "$@"
