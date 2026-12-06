"""Count error types of a model on the validation suite (error analysis).

Math (arithmetic, gsm8k_easy): the official outputs only keep "#### n", so the answers are
generated again here, exactly like the official solver (chat prompt, greedy, 512 tokens,
calculator). On a Mac the model runs in float32 instead of bf16, so a few answers differ:
"same_as_official" counts how many give the same number as the official evaluation.
Code (python_math, mbpp_easy): the official outputs keep the full program, so we use them
directly (no generation) and "correct_official" is the official result.
"""
import json, sys, torch
from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import autodetect_device_type, compute_init
from nanochat.inference import MeteredLM, item_seed
from tasks.eval_suite import (extract_math_answer, load_suite, math_answers_match,
                              run_tests, run_visible_tests)

checkpoint_dir, official_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
with open(official_path) as f:
    official = {r["id"]: r for r in map(json.loads, f)}

_, _, _, _, device = compute_init(autodetect_device_type())
model, tokenizer, _ = load_model_spec(checkpoint_dir, device)
lm = MeteredLM(model, tokenizer)
items = load_suite("data/val")
# optional 4th argument: keep only the first n problems of each subset (to test the script)
if len(sys.argv) > 4:
    limit, kept, seen = int(sys.argv[4]), [], {}
    for item in items:
        seen[item["subset"]] = seen.get(item["subset"], 0) + 1
        if seen[item["subset"]] <= limit:
            kept.append(item)
    items = kept


def math_record(item):
    lm.reset()
    prompt = lm.render_chat(item["question"])
    completion = lm.generate(prompt, num_samples=1, max_tokens=512, temperature=0.0,
                             top_k=50, seed=item_seed(item["id"]))[0]
    text = lm.decode(completion)
    pred = extract_math_answer(text)
    negative = str(item["answer"]).strip().startswith("-")
    return {
        "correct_local": math_answers_match(pred, item["answer"]),
        "same_as_official": pred == official[item["id"]]["extracted"],
        "calculator": "<|python_start|>" in text,
        "ends_with_####": "####" in text,
        "hit_512": len(completion) >= 512,
        "negative_expected": negative,
        "sign_lost": (not (pred or "").startswith("-")) if negative else None,
    }


def code_record(item):
    r = official[item["id"]]
    code = r["extracted"]
    try:
        compile(code, "<model>", "exec")   # only checks the syntax, runs nothing
        syntax_ok = True
    except Exception:
        syntax_ok = False
    generated = r["tokens"] - len(lm.render_chat(item["question"]))
    is_mbpp = item["subset"] == "mbpp_easy"
    return {
        "correct_official": r["correct"],
        "syntax_ok": syntax_ok,
        "has_function": f"def {item['entry_point']}(" in code,
        # mbpp: does it pass the test shown in the question? (the official score uses more tests)
        "passes_visible_test": (syntax_ok and run_visible_tests(item, code)) if is_mbpp else None,
        # python_math: does solution() run without crashing? (whatever number it returns)
        "solution_runs": None if is_mbpp else (syntax_ok and run_tests(item, code, "solution()")),
        "hit_512": generated >= 512,
    }


records = []
with torch.inference_mode():
    for i, item in enumerate(items):
        rec = math_record(item) if item["family"] == "math" else code_record(item)
        rec.update(id=item["id"], subset=item["subset"])
        records.append(rec)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(items)} problemes traites", flush=True)

with open(out_path, "w") as f:
    for rec in records:
        f.write(json.dumps(rec) + "\n")

for subset in ["arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]:
    recs = [r for r in records if r["subset"] == subset]
    print(f"\n{subset} ({len(recs)} problemes)")
    for key in recs[0]:
        if key in ("id", "subset"):
            continue
        values = [r[key] for r in recs if r[key] is not None]
        if values:
            print(f"  {key}: {sum(values)}/{len(values)}")