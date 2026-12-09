#!/bin/bash
# =============================================================================
# SFT ablation on the final pretrained model (d12_final): recipe N + GSM8K solutions with ONE calculator call.
# Error analysis of d12_final_sftN (logs/d12_final_sftN_answers_arith40.txt): in 18 of 28 wrong arithmetic answers,
# the first calculator result is right but the model keeps inventing steps. GSM8K solutions almost always have
# several steps; gsm8k1 (404 of 7473 GSM8K train solutions have exactly one call) shows "compute once, ####, stop".
# Two weights of gsm8k1, everything else as recipe N:
#   d12_final_sftS8  = gsm8k:4, mbpp:8, tinygsm100k:1, gsm8k1:8
#   d12_final_sftS24 = gsm8k:4, mbpp:8, tinygsm100k:1, gsm8k1:24
# Reference: d12_final_sftN (S = 25.75). New tags: the submitted model is not touched.
#
#   bash runs/sft_short.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
BASE_TAG="d12_final"
echo "=== SFT short-solution ablation on base $BASE_TAG | NPROC=$NPROC | $(hostname) | start $(date)"

# Python environment (uv), with the project's Python called explicitly
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
PY="$PWD/.venv/bin/python"
if [ "$NPROC" -gt 1 ]; then LAUNCH="$PWD/.venv/bin/torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="$PY -m"; SEP=""; fi
mkdir -p results

# Data: the new filtered source only (the other sources are already built and are not touched)
"$PY" -m scripts.prepare_data --config configs/data/final.json --only gsm8k1

for W in 8 24; do
    SFT_TAG="d12_final_sftS$W"
    MIX="gsm8k:4,mbpp:8,tinygsm100k:1,gsm8k1:$W"
    echo "=== SFT $SFT_TAG | mixture $MIX | $(date)"
    $LAUNCH scripts.chat_sft $SEP \
        --model-tag=$BASE_TAG --output-tag=$SFT_TAG \
        --mixture="$MIX" \
        --device-batch-size=32 \
        --val-every=0 --save-every=25 \
        --run=$WANDB_RUN
    $LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json --save-outputs results/${SFT_TAG}_outputs.jsonl
    "$PY" -m analysis.count_errors "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG" results/${SFT_TAG}_outputs.jsonl results/${SFT_TAG}_error_counts.jsonl
done
echo "=== end $(date)"
