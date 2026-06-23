#!/usr/bin/env bash
# Full reproducibility script for hott-nesy-learning (Phase A: learning-time orbit-averaging).
# Reproduces both experiments end-to-end:
#   - rs_mixed  : MNIST mixed-identifiability (digits {0..5}, G = Z/2 x S3)
#   - rs_cards  : single playing-card, prodsum (reasoning shortcuts) vs sum (control)
#
# Requirements:
#   - uv               https://docs.astral.sh/uv/  (provisions Python + deps)
#   - a GPU is used automatically if available (CPU works, just slower)
#   - the CARD experiment needs Kaggle API credentials at ~/.kaggle/kaggle.json
#     (get one at https://www.kaggle.com/settings -> "Create New Token")
set -euo pipefail
cd "$(dirname "$0")/method"

# 1. Environment ------------------------------------------------------------
uv venv --python 3.12
# torch must match your CUDA driver. cu121 works for driver CUDA >= 12.1 (e.g. 12.2);
# for a different driver pick the matching index URL from https://pytorch.org .
uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install numpy pillow kaggle

# 2. Data -------------------------------------------------------------------
# MNIST (rs_mixed) auto-downloads on first run to ~/.cache/hott-nesy/mnist.
# Playing cards (rs_cards) come from the Kaggle 53-class set (joker dropped -> 52):
export CARDS_ROOT="${CARDS_ROOT:-$HOME/.cache/hott-nesy/cards-kaggle}"
if [ ! -d "$CARDS_ROOT/train" ]; then
  mkdir -p "$CARDS_ROOT"
  chmod 600 ~/.kaggle/kaggle.json
  uv run kaggle datasets download -d gpiosenka/cards-image-datasetclassification \
      -p "$CARDS_ROOT" --unzip
fi

# 3. Experiments ------------------------------------------------------------
uv run rs_mixed.py --base_seeds 8 --bears_k 5 --epochs 4 --orbit_lambda 1.0 \
    --out results_mixed.json

uv run rs_cards.py --value_map prodsum --seeds 3 --epochs 25 --out results_cards_prodsum.json
uv run rs_cards.py --value_map sum     --seeds 3 --epochs 25 --out results_cards_sum.json

echo
echo "Done. Results written to method/:"
echo "  results_mixed.json  results_cards_prodsum.json  results_cards_sum.json"
