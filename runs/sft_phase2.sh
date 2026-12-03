#!/bin/bash
# =============================================================================
# Phase 2 (post-training): SFT variants on the pretrained base of run D (d12_mixD).
# Same base model, same SFT settings, same evaluation as run D: ONLY the SFT mixture changes.
# Reference: run D with the baseline SFT "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" (S = 14.57).
#
#   bash runs/sft_phase2.sh <output_tag> <sft_mixture>
#   bash runs/sft_phase2.sh d12_mixD_sftT "gsm8k:4,mbpp:8,tinygsm100k:1,smoltalk:1"          # T: more TinyGSM
#   bash runs/sft_phase2.sh d12_mixD_sftM "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,magicoder:1"  # M: + Magicoder
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
BASE_TAG="d12_mixD"
TAG="$1"
MIX="$2"
[ -n "$TAG" ] && [ -n "$MIX" ] || { echo "usage: bash runs/sft_phase2.sh <output_tag> <sft_mixture>"; exit 1; }
echo "=== SFT $TAG on base $BASE_TAG | mixture $MIX | NPROC=$NPROC | $(hostname) | start $(date)"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
# Use the project's Python explicitly (not whatever "python" is on the node, e.g. the system Python 3.9)
PY="$PWD/.venv/bin/python"
"$PY" --version

if [ "$NPROC" -gt 1 ]; then LAUNCH="$PWD/.venv/bin/torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="$PY -m"; SEP=""; fi

# Data: build only the new SFT sources (the others are already built and are not touched)
"$PY" -m scripts.prepare_data --config configs/data/phase2.json --only tinygsm100k,magicoder

# SFT on the pretrained base of run D, saved under a NEW tag (the SFT model of run D is kept)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$BASE_TAG --output-tag=$TAG \
    --mixture="$MIX" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# Evaluation on the validation suite + per-problem outputs for error analysis
mkdir -p results
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output results/${TAG}.json --save-outputs results/${TAG}_outputs.jsonl
echo "=== end $(date)"