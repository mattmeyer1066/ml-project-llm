"""Two-sided Fisher exact test on the number of correct answers (Appendix B of the report).

Counts = correct answers per subset in each run's final evaluation
(logs/<run>.json: accuracy x n, or the "Evaluating on 638 problems" block of the log).
"""
from math import comb

N = {"arithmetic": 200, "gsm8k_easy": 147, "python_math": 200, "mbpp_easy": 91}
COUNTS = {
    # run: (arithmetic, gsm8k_easy, python_math, mbpp_easy)
    "A": (1, 11, 50, 0),    # logs/d12_baseline.json
    "B": (4, 9, 54, 5),     # logs/d12_mixB.json
    "C": (12, 10, 71, 1),   # logs/mixC-5134353.out (final block)
    "D": (12, 10, 80, 5),   # logs/d12_mixD.json
    "T": (5, 15, 98, 5),    # logs/d12_mixD_sftT.json
    "M": (7, 9, 74, 3),     # logs/d12_mixD_sftM.json
    "N": (54, 20, 85, 3),   # logs/d12_mixD_sftN.json
    "N21": (40, 13, 47, 3), # logs/d12_mixD_sftN21.json
    "G": (33, 18, 103, 1),  # logs/d12_mixD_sftG.json
}
PAIRS = [("A", "B"), ("B", "C"), ("C", "D"), ("A", "D"), ("D", "T"), ("D", "M"), ("T", "N"), ("D", "N21"), ("N", "N21"), ("N", "G")]

def fisher(k1, n1, k2, n2):
    """Two-sided p-value: sum of P(k) over every k with P(k) <= P(k1) (hypergeometric urn)."""
    K, total = k1 + k2, n1 + n2
    numerator = lambda k: comb(K, k) * comb(total - K, n1 - k)
    observed = numerator(k1)
    possible_k = range(max(0, K - n2), min(K, n1) + 1)
    rare = sum(numerator(k) for k in possible_k if numerator(k) <= observed)
    return rare / comb(total, n1)


total_n = sum(N.values())
print("pair    " + "".join(name.rjust(13) for name in list(N) + ["total"]))
for a, b in PAIRS:
    ps = [fisher(ka, n, kb, n) for ka, kb, n in zip(COUNTS[a], COUNTS[b], N.values())]
    ps.append(fisher(sum(COUNTS[a]), total_n, sum(COUNTS[b]), total_n))
    print(f"{a} vs {b}  " + "".join(f"{p:13.2g}" for p in ps))