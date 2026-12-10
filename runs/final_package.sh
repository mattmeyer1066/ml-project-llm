#!/bin/bash
# =============================================================================
# Package the submitted model: rl:d12_final_rl20M (SFT recipe N + RL 1e7 math + 1e7 code tokens, S = 34.15 on val).
# Uses the updated runner (runs/experiment.sh, with the RL step) and our data card (configs/data_card.json).
# Then the graders' check: the output must end with "OK, within budget".
#
#   bash runs/final_package.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
PY="$PWD/.venv/bin/python"
echo "=== packaging rl:d12_final_rl20M | $(hostname) | start $(date)"
"$PY" -m scripts.make_submission --model rl:d12_final_rl20M --runner runs/experiment.sh \
    --data-card configs/data_card.json --out submission/
"$PY" -m scripts.evaluate --submission submission/
cp submission/data_card.json submission/data_manifest.json submission/submission.json logs/ 2>/dev/null || true
echo "=== end $(date)"
