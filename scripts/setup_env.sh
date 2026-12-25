#!/usr/bin/env bash
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${1:-$BUNDLE_DIR/.venv}"
CUDA_TAG="${CUDA_TAG:-cu128}"
TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"

echo "=== Setting up NeDO Improved Reproduction Environment ==="
echo "Bundle root : $BUNDLE_DIR"
echo "Target venv : $VENV_DIR"
echo "PyTorch CUDA: $CUDA_TAG ($TORCH_INDEX)"

python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

pip install --upgrade pip wheel setuptools
pip install torch torchvision --index-url "$TORCH_INDEX"
pip install -r "$BUNDLE_DIR/requirements.txt"
pip install --no-deps -e "$BUNDLE_DIR/nedo-core"

echo ""
echo "=== Running quick self-check ==="
python "$BUNDLE_DIR/scripts/verify_env.py"
echo ""
echo "Done! Activate anytime with: source $VENV_DIR/bin/activate"
