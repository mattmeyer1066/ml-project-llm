#!/bin/bash
# =============================================================================
# Phase 1 (pretraining-mixture ablation): identical to runs/baseline.sh EXCEPT the pretraining mixture.
# Same model (d12), same schedule (2520 steps = 1.32B tokens), same SFT data and mixture, same evaluation.
#
#   bash runs/mixed.sh <tag> <mixture>
#   bash runs/mixed.sh d12_mixB "fineweb:0.5,finemath:0.3,codeparrot:0.2"     # run B (default)
#   bash runs/mixed.sh d12_mixC "fineweb:0.3,finemath:0.45,codeparrot:0.25"   # run C
#   bash runs/mixed.sh d12_mixD "fineweb:0.15,finemath:0.55,codeparrot:0.3"   # run D
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${1:-d12_mixB}"
MIX="${2:-fineweb:0.5,finemath:0.3,codeparrot:0.2}"
mkdir -p "$NANOCHAT_BASE_DIR"
echo "=== run $TAG | mixture $MIX | NPROC=$NPROC | $(hostname) | start $(date)"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# Data: baseline data + FineMath + CodeParrot (built once, reused by runs B, C, D)
python -m scripts.prepare_data --config configs/data/phase1.json

# Tokenizer: the fixed one (same for every team)
python -m scripts.tok_train

# Pretraining: same as the baseline, only --mixture changes
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture="$MIX" \
    --num-iterations=2520 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

# SFT: identical to the baseline
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# Evaluation on the validation suite + per-problem outputs for error analysis
mkdir -p results
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output results/${TAG}.json --save-outputs results/${TAG}_outputs.jsonl
echo "=== end $(date)"