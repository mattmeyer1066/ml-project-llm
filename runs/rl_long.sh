#!/bin/bash
# =============================================================================
# Long RL on the final model: 5e7 math + 5e7 code tokens (1e8 in all).
# The RL test (2e7 tokens from d12_final_sftN, logs/rl_test-5245386.out) raised S from 25.75 to 34.15 for 0.70% of B.
# Budget: SFT models end at ~95.5% of B; 1e8 RL tokens cost ~3.5% (README: 2.1e16 FLOPs per 2e7 tokens) -> ~99%.
# A checkpoint is saved every 100 RL steps; the intermediate ones (every 500 steps) are evaluated too, to pick the best.
#
#   SFT_TAG=d12_final_sftN bash runs/rl_long.sh      (SFT_TAG: the SFT model to start from)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
SFT_TAG="${SFT_TAG:-d12_final_sftN}"
RL_TAG="${SFT_TAG}_rl100M"
echo "=== long RL $RL_TAG from sft:$SFT_TAG | NPROC=$NPROC | $(hostname) | start $(date)"

# Python environment (uv), with the project's Python called explicitly
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
PY="$PWD/.venv/bin/python"
if [ "$NPROC" -gt 1 ]; then LAUNCH="$PWD/.venv/bin/torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="$PY -m"; SEP=""; fi
mkdir -p results

# Planned budget (pretraining + RL; the SFT cost is in the ledger of the SFT checkpoint)
"$PY" -m scripts.plan_budget --depth 12 --pretrain-tokens 3670016000 --rl-math-tokens 5e7 --rl-code-tokens 5e7

# RL problems (already built by the RL test: skipped), then RL from the last SFT checkpoint
"$PY" -m scripts.prepare_data --rl
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=5e7 --code-tokens=5e7 \
    --run=$WANDB_RUN

# Intermediate RL checkpoints, every 500 steps (official evaluation, scores and budget)
for STEP in 500 1000 1500 2000; do
    if ls "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG/model_$(printf '%06d' $STEP).pt" &> /dev/null; then
        echo "=== evaluation rl:$RL_TAG:$STEP"
        $LAUNCH scripts.evaluate $SEP --model rl:$RL_TAG:$STEP --output results/${RL_TAG}_step${STEP}.json
    fi
done

# Last RL checkpoint: evaluation + per-problem outputs + error counts (analysis/count_errors.py)
$LAUNCH scripts.evaluate $SEP --model rl:$RL_TAG --output results/${RL_TAG}.json --save-outputs results/${RL_TAG}_outputs.jsonl
"$PY" -m analysis.count_errors "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG" results/${RL_TAG}_outputs.jsonl results/${RL_TAG}_error_counts.jsonl
echo "=== end $(date)"
