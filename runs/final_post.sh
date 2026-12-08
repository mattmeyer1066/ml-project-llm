#!/bin/bash
# =============================================================================
# Final run, stage 2: post-training of the final pretrained model (d12_final, from runs/final_pretrain.sh)
# with the SFT recipe chosen on the base of run D: recipe N = GSM8K x4, MBPP x8, TinyGSM 100K, no SmolTalk.
# Then: evaluation on the validation suite, error counts, and packaging of the submission.
#
#   bash runs/final_post.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
BASE_TAG="d12_final"
SFT_TAG="d12_final_sftN"
MIX="gsm8k:4,mbpp:8,tinygsm100k:1"
echo "=== final post-training $SFT_TAG on base $BASE_TAG | mixture $MIX | NPROC=$NPROC | $(hostname) | start $(date)"

# Python environment (uv), with the project's Python called explicitly
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
PY="$PWD/.venv/bin/python"
"$PY" --version
if [ "$NPROC" -gt 1 ]; then LAUNCH="$PWD/.venv/bin/torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="$PY -m"; SEP=""; fi

# Data: the SFT sources of recipe N (skipped if already built)
"$PY" -m scripts.prepare_data --config configs/data/final.json --only gsm8k,mbpp,tinygsm100k

# SFT with recipe N
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$BASE_TAG --output-tag=$SFT_TAG \
    --mixture="$MIX" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# Evaluation on the validation suite + per-problem outputs + error counts (analysis/count_errors.py)
mkdir -p results
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json --save-outputs results/${SFT_TAG}_outputs.jsonl
"$PY" -m analysis.count_errors "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG" results/${SFT_TAG}_outputs.jsonl results/${SFT_TAG}_error_counts.jsonl

# Packaging of the submission, then the graders' check (must end with "OK, within budget")
"$PY" -m scripts.make_submission --model sft:$SFT_TAG --runner runs/experiment.sh --out submission/
"$PY" -m scripts.evaluate --submission submission/
echo "=== end $(date)"