#!/bin/bash
# =============================================================================
# Final run, stage 1: pretraining with the mixture of run D on (almost) the whole budget.
# Same model (d12) and mixture weights as run D (fineweb 0.15 / finemath 0.55 / codeparrot 0.3), but:
#   - 7000 steps = 3.67e9 tokens = 2.84e18 FLOPs = 94.7% of B (python -m scripts.plan_budget --depth 12 --pretrain-tokens 3670016000)
#   - 32 FineMath shards instead of 8: in run D, one pass over 8 shards lasted 1906 steps, so 32 shards (~7600 steps) avoid repetition
# The post-training (SFT recipe) is chosen on the base of run D and applied to this model afterwards.
#
#   bash runs/final_pretrain.sh
#   If the job stops: rerun with RESUME=<last saved step>, e.g. RESUME=3500 bash runs/final_pretrain.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
RESUME="${RESUME:--1}"
TAG="d12_final"
MIX="fineweb:0.15,finemath32:0.55,codeparrot:0.3"
echo "=== final pretraining $TAG | mixture $MIX | NPROC=$NPROC | resume $RESUME | $(hostname) | start $(date)"

# Python environment (uv), with the project's Python called explicitly
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
PY="$PWD/.venv/bin/python"
"$PY" --version
if [ "$NPROC" -gt 1 ]; then LAUNCH="$PWD/.venv/bin/torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="$PY -m"; SEP=""; fi

# Data: build only the new source (the other sources are already built and are not touched)
"$PY" -m scripts.prepare_data --config configs/data/final.json --only finemath32

# Tokenizer: the fixed one, already trained in $NANOCHAT_BASE_DIR by the earlier runs (not retrained here)

# Pretraining, with a checkpoint every 500 steps so that a stopped job can be resumed
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture="$MIX" \
    --num-iterations=7000 \
    --device-batch-size=32 \
    --save-every=500 --resume-from-step=$RESUME \
    --model-tag=$TAG --run=$WANDB_RUN
echo "=== end $(date)"