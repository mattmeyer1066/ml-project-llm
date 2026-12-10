"""Figure of the report: mean RL reward during the short and the long RL run.

Reads the "Step ... | mean reward ..." lines that scripts/chat_rl.py prints at every step:
    Step 1 | math | mean reward 0.141 | math 5.01e+04/1e+07 code 0/1e+07 tokens | 39s
x-axis = RL tokens already used in that domain (so both runs share the same axis),
y-axis = mean reward of the step, smoothed by a moving average over the last WINDOW steps
of the same domain. Also prints the raw mean reward per block of steps, to quote in the text.

Usage (from the repo root; matplotlib is in the "dev" group, which pyproject.toml does not install by default):
    uv run --extra cpu --group dev python analysis/plot_rl_reward.py
    uv run --extra cpu --group dev python analysis/plot_rl_reward.py --short logs/rl_test-5245386.out --long logs/rl_long-5245939.out
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEP_RE = re.compile(
    r"^Step (\d+) \| (math|code) \| mean reward ([\d.]+) \| "
    r"math ([\d.e+]+)/[\d.e+]+ code ([\d.e+]+)/[\d.e+]+ tokens"
)
WINDOW = 25  # steps of the same domain in the moving average


def read_log(path):
    """Return {domain: list of (step, tokens_of_domain, reward)} from one RL log."""
    runs = {"math": [], "code": []}
    for line in Path(path).read_text().splitlines():
        m = STEP_RE.match(line.strip())
        if m:
            step, domain, reward = int(m[1]), m[2], float(m[3])
            tokens = float(m[4]) if domain == "math" else float(m[5])
            runs[domain].append((step, tokens, reward))
    return runs


def moving_average(values, window):
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def print_blocks(name, runs, block):
    """Raw mean reward per block of `block` steps (all domains share the step counter)."""
    print(f"\n{name}: mean reward per block of {block} steps (raw, not smoothed)")
    for domain in ("math", "code"):
        rows = runs[domain]
        last = max(s for s, _, _ in rows)
        means = []
        for start in range(0, last, block):
            r = [x for s, _, x in rows if start < s <= start + block]
            if r:
                means.append(f"{start + 1}-{min(start + block, last)}: {sum(r) / len(r):.3f}")
        print(f"  {domain} ({len(rows)} steps): " + " | ".join(means))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--short", default="logs/rl_test-5245386.out", help="log of the 1e7 + 1e7 token RL")
    p.add_argument("--long", default="logs/rl_long-5245939.out", help="log of the 5e7 + 5e7 token RL")
    p.add_argument("--out", default="analysis/figures/rl_reward.pdf")
    args = p.parse_args()

    short, long_ = read_log(args.short), read_log(args.long)
    print_blocks("Short RL", short, 108)  # 431 steps -> 4 blocks
    print_blocks("Long RL", long_, 250)   # 2452 steps -> 10 blocks

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    styles = [  # (label, runs, color, linestyle, zorder): dashed line so it also reads in black and white,
        # the submitted run drawn on top (both runs overlap on the first 10M tokens)
        (r"RL $10^7$+$10^7$ (submitted)", short, "#257de0", "-", 3),
        (r"RL $5\times10^7$+$5\times10^7$", long_, "#f47230", "--", 2),
    ]
    for ax, domain in zip(axes, ("math", "code")):
        for label, runs, color, ls, z in styles:
            rows = runs[domain]
            x = [t / 1e6 for _, t, _ in rows]
            y = moving_average([r for _, _, r in rows], WINDOW)
            ax.plot(x, y, color=color, linestyle=ls, linewidth=1.5, label=label, zorder=z)
        ax.set_title(domain, fontsize=8)
        ax.set_xlabel(f"{domain} RL tokens (M)")
        ax.grid(axis="y", color="#e0e0e0", linewidth=0.5)
    axes[0].set_ylabel("mean reward")
    axes[0].set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.9))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
