"""Show the full answers of a model on a few validation problems (error analysis).

The official solver keeps only the final number for math ("#### 42"); this script
prints everything the model writes, including calculator calls. Same generation
as the official solver: chat prompt, greedy decoding, at most 512 new tokens.

Usage (from the repo root):
    uv run python -m analysis.show_answers <checkpoint_dir> <subset> [n] [outputs.jsonl]

    <checkpoint_dir>  folder with model_XXXXXX.pt, meta_XXXXXX.json and tokenizer/
    <subset>          arithmetic | gsm8k_easy | python_math | mbpp_easy
    [n]               number of problems (default 10, the first ones of the suite)
    [outputs.jsonl]   optional: the eval outputs, to compare with the official result
"""
import json
import sys

import torch

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import autodetect_device_type, compute_init
from nanochat.inference import MeteredLM, item_seed
from tasks.eval_suite import extract_math_answer, load_suite

checkpoint_dir, subset = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
official = {}
if len(sys.argv) > 4:
    with open(sys.argv[4]) as f:
        official = {r["id"]: r for r in map(json.loads, f)}

_, _, _, _, device = compute_init(autodetect_device_type())
model, tokenizer, _ = load_model_spec(checkpoint_dir, device)
lm = MeteredLM(model, tokenizer)
items = [item for item in load_suite("data/val") if item["subset"] == subset][:n]

with torch.inference_mode():
    for item in items:
        lm.reset()
        prompt = lm.render_chat(item["question"])
        completion = lm.generate(prompt, num_samples=1, max_tokens=512, temperature=0.0,
                                 top_k=50, seed=item_seed(item["id"]))[0]
        text = lm.decode(completion)
        print("QUESTION :", item["question"])
        if item["family"] == "math":
            line = f"ATTENDU : {item['answer']} | EXTRAIT ICI : {extract_math_answer(text)}"
            if item["id"] in official:
                line += f" | EXTRAIT A L'EVAL : {official[item['id']]['extracted']}"
            print(line)
        print(f"REPONSE COMPLETE ({len(completion)} tokens) :")
        print(text)
        print("=" * 70)