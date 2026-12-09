#!/bin/bash
# =============================================================================
# After the final run: two cheap ways to improve the submitted model (d12_final_sftN, S = 25.75).
#   1. Evaluate the intermediate SFT checkpoints (steps 25 and 50, already saved): no training, no budget.
#   2. RL test on the final SFT model: 1e7 math + 1e7 code tokens (README: about 2.1e16 FLOPs = 0.7% of B).
#      The RL tag is new (d12_final_rl20M): the SFT model and the submission are not touched.
#
#   bash runs/rl_test.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
SFT_TAG="d12_final_sftN"
RL_TAG="d12_final_rl20M"
echo "=== RL test $RL_TAG from sft:$SFT_TAG | NPROC=$NPROC | $(hostname) | start $(date)"

# Python environment (uv), with the project's Python called explicitly
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
PY="$PWD/.venv/bin/python"
if [ "$NPROC" -gt 1 ]; then LAUNCH="$PWD/.venv/bin/torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="$PY -m"; SEP=""; fi
mkdir -p results

# 1. Intermediate SFT checkpoints (official evaluation, same settings as the submission)
for STEP in 25 50; do
    echo "=== evaluation sft:$SFT_TAG:$STEP"
    $LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG:$STEP --output results/${SFT_TAG}_step${STEP}.json
done

# 2. RL: the fixed RL problems (built once), then 1e7 math + 1e7 code tokens from the last SFT checkpoint
"$PY" -m scripts.plan_budget --depth 12 --pretrain-tokens 3670016000 --rl-math-tokens 1e7 --rl-code-tokens 1e7
"$PY" -m scripts.prepare_data --rl
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=1e7 --code-tokens=1e7 \
    --run=$WANDB_RUN

# Evaluation of the RL model + per-problem outputs + error counts (analysis/count_errors.py)
$LAUNCH scripts.evaluate $SEP --model rl:$RL_TAG --output results/${RL_TAG}.json --save-outputs results/${RL_TAG}_outputs.jsonl
"$PY" -m analysis.count_errors "$NANOCHAT_BASE_DIR/chatrl_checkpoints/$RL_TAG" results/${RL_TAG}_outputs.jsonl results/${RL_TAG}_error_counts.jsonl
echo "=== end $(date)"
