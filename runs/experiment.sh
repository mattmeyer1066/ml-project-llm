#!/bin/bash
# =============================================================================
# runs/experiment.sh: our experiment runner. It rebuilds the submitted model from scratch, from the repository root:
#   NPROC=1 bash runs/experiment.sh
# Data (configs/data/final.json) -> fixed tokenizer -> pretraining with mixture D on 94.7% of B (runs/final_pretrain.sh)
# -> SFT with recipe N, evaluation and packaging in submission/ (runs/final_post.sh).
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
PY="$PWD/.venv/bin/python"

# Step 1: data (every source of the final config; sources already built are skipped)
"$PY" -m scripts.prepare_data --config configs/data/final.json
# Step 2: tokenizer (fixed)
"$PY" -m scripts.tok_train
# Step 3: pretraining (d12, mixture D, 7000 steps)
bash runs/final_pretrain.sh
# Steps 4-6: SFT (recipe N), evaluation, packaging
bash runs/final_post.sh