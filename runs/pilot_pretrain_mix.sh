#!/bin/bash
set -euo pipefail

# Slurm invokes this via Bash from the clone, or directly via sbatch from its root.
if [[ -n "${SLURM_SUBMIT_DIR:-}" && ! -f "${BASH_SOURCE[0]%/*}/../pyproject.toml" ]]; then
    cd "$SLURM_SUBMIT_DIR"
else
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
fi

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-${SCRATCH:-$HOME/.cache}/ml-project-llm/nanochat}"
export PYTHONUNBUFFERED=1
NPROC="${NPROC:-1}"

uv sync --extra gpu
source .venv/bin/activate

python -c 'import torch; assert torch.cuda.is_available(), "Le pilote nécessite un GPU CUDA"'
mkdir -p results

time python -m scripts.prepare_data --config configs/data/phase1.json \
    --only fineweb,finemath,gsm8k,mbpp,tinygsm,smoltalk
time python -m scripts.tok_train

launch() {
    local module="$1"
    shift
    if (( NPROC > 1 )); then
        torchrun --standalone --nproc_per_node="$NPROC" -m "$module" -- "$@"
    else
        python -m "$module" "$@"
    fi
}

run_trial() {
    local tag="$1" mixture="$2"

    time launch scripts.base_train \
        --device-type=cuda --depth=12 --max-seq-len=1024 --window-pattern=L \
        --batch-size=512 --device-batch-size=32 --num-iterations=250 \
        --mixture="$mixture" --model-tag="$tag"

    time launch scripts.chat_sft \
        --device-type=cuda --model-tag="$tag" --device-batch-size=32 \
        --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" --val-every=-1

    time launch scripts.evaluate --model "sft:$tag" \
        --output "results/${tag}.json" --save-outputs "results/${tag}_outputs.jsonl"
}

run_trial d12_pilot_web "fineweb:1"
run_trial d12_pilot_math30 "fineweb:0.7,finemath:0.3"
