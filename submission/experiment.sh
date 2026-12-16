#!/bin/bash
# =============================================================================
# runs/experiment.sh: our experiment runner. It rebuilds the submitted model from scratch, from the repository root:
#   NPROC=1 bash runs/experiment.sh
# Data (configs/data/final.json + fixed RL problems) -> fixed tokenizer -> pretraining with mixture D on 94.7% of B
# -> SFT with recipe N -> RL with 1e7 math + 1e7 code tokens -> evaluation -> packaging in submission/.
# Same commands and arguments as the runs of the submitted model:
#   runs/final_pretrain.sh (pretraining), runs/final_post.sh (SFT), runs/rl_test.sh (RL).
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
PY="$PWD/.venv/bin/python"
if [ "$NPROC" -gt 1 ]; then LAUNCH="$PWD/.venv/bin/torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="$PY -m"; SEP=""; fi

# Step 1: data (every source of the final config, then the fixed RL problems)
"$PY" -m scripts.prepare_data --config configs/data/final.json
"$PY" -m scripts.prepare_data --rl

# Step 2: tokenizer (fixed)
"$PY" -m scripts.tok_train

# Step 3: pretraining (d12, mixture D, 7000 steps = 2.84e18 FLOPs = 94.7% of B, 32 FineMath shards)
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture="fineweb:0.15,finemath32:0.55,codeparrot:0.3" \
    --num-iterations=7000 \
    --device-batch-size=32 \
    --save-every=500 \
    --model-tag=d12_final --run=$WANDB_RUN

# Step 4: SFT with recipe N (GSM8K x4, MBPP x8, TinyGSM 100K, no SmolTalk)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=d12_final --output-tag=d12_final_sftN \
    --mixture="gsm8k:4,mbpp:8,tinygsm100k:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# Step 5: RL (fixed pipeline) from the last SFT checkpoint: 1e7 math + 1e7 code tokens (0.70% of B)
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=d12_final_sftN --output-tag=d12_final_rl20M \
    --math-tokens=1e7 --code-tokens=1e7 \
    --run=$WANDB_RUN

# Step 6: evaluation on the validation suite
mkdir -p results
$LAUNCH scripts.evaluate $SEP --model rl:d12_final_rl20M --output results/d12_final_rl20M.json \
    --save-outputs results/d12_final_rl20M_outputs.jsonl

# Step 7: packaging (with our data card), then the graders' check (must end with "OK, within budget")
"$PY" -m scripts.make_submission --model rl:d12_final_rl20M --runner runs/experiment.sh \
    --data-card configs/data_card.json --out submission/
"$PY" -m scripts.evaluate --submission submission/
