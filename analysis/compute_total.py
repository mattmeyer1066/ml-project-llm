"""Total training compute of every run of the project (appendix of the report: exploration compute).

Each run is counted once: an SFT trained on an existing pretrained model adds only its SFT FLOPs,
an RL run adds only its RL FLOPs. FLOPs come from the compute ledger that every evaluation prints
(logs/<run>.json, field "budget"; run C only has its .out log). Evaluations and inference are not
training compute and are not counted (rules of the project); smoke tests (~2e13 FLOPs) are negligible.

Usage (from the repo root):  python3 analysis/compute_total.py
"""
import json
import re

B = 3e18
RUNS = [
    # (group, run, file, stages counted, part of the submitted model?)
    ("Pretraining mixtures A-D (35% scale)", "A (baseline)", "logs/d12_baseline.json", ("pretrain", "sft"), False),
    ("Pretraining mixtures A-D (35% scale)", "B", "logs/d12_mixB.json", ("pretrain", "sft"), False),
    ("Pretraining mixtures A-D (35% scale)", "C", "logs/mixC-5134353.out", ("pretrain", "sft"), False),
    ("Pretraining mixtures A-D (35% scale)", "D", "logs/d12_mixD.json", ("pretrain", "sft"), False),
    ("SFT ablations on D", "T", "logs/d12_mixD_sftT.json", ("sft",), False),
    ("SFT ablations on D", "M", "logs/d12_mixD_sftM.json", ("sft",), False),
    ("SFT ablations on D", "N", "logs/d12_mixD_sftN.json", ("sft",), False),
    ("SFT ablations on D", "N21", "logs/d12_mixD_sftN21.json", ("sft",), False),
    ("SFT ablations on D", "G", "logs/d12_mixD_sftG.json", ("sft",), False),
    ("Final pretraining + SFT N", "F", "logs/d12_final_sftN.json", ("pretrain", "sft"), True),
    ("RL 1e7 + 1e7 tokens", "F + RL 2e7", "logs/d12_final_rl20M.json", ("rl",), True),
    ("Other SFT variants of the final model", "S8", "logs/d12_final_sftS8.json", ("sft",), False),
    ("Other SFT variants of the final model", "S24", "logs/d12_final_sftS24.json", ("sft",), False),
    ("RL 5e7 + 5e7 tokens", "F + RL 1e8", "logs/d12_final_sftN_rl100M.json", ("rl",), False),
    ("Reproducibility re-run", "repro", "logs/repro-5262723.out", ("pretrain", "sft", "rl"), False),
]


def ledger(path):
    """{"pretrain": FLOPs, "sft": FLOPs, "rl": FLOPs} of one run."""
    if path.endswith(".json"):
        b = json.load(open(path))["budget"]
        return {"pretrain": b["pretrain_flops"], "sft": b["sft_flops"], "rl": b["rl_flops"]}
    text = open(path).read()  # .out log: last "C_xxx: 1.234e+18 FLOPs" lines
    get = lambda name: float(re.findall(rf"{name}: ([\d.e+-]+) FLOPs", text)[-1])
    return {"pretrain": get("C_pretrain"), "sft": get("C_SFT"), "rl": get("C_RL")}


def main():
    groups, total, submitted = {}, 0.0, 0.0
    print(f"{'run':12s} {'counted':14s} {'FLOPs':>10s}  file")
    for group, run, path, stages, sub in RUNS:
        flops = sum(ledger(path)[s] for s in stages)
        print(f"{run:12s} {'+'.join(stages):14s} {flops:10.3e}  {path}")
        groups[group] = groups.get(group, 0.0) + flops
        total += flops
        submitted += flops if sub else 0.0
    print(f"\n{'group':40s} {'FLOPs':>10s} {'x B':>6s}")
    for group, flops in groups.items():
        print(f"{group:40s} {flops:10.3e} {flops / B:6.3f}")
    print(f"{'TOTAL (all runs)':40s} {total:10.3e} {total / B:6.3f}")
    print(f"{'  submitted model (lineage)':40s} {submitted:10.3e} {submitted / B:6.3f}")
    print(f"{'  exploration (total - submitted)':40s} {total - submitted:10.3e} {(total - submitted) / B:6.3f}")


if __name__ == "__main__":
    main()
