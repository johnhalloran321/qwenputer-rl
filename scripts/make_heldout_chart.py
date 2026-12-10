"""Render assets/heldout.png from results/heldout/chip8_{before,after}.json (run from gh/)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BG, PINK, BLUE, FG = "#14102b", "#e0409a", "#2b9fd1", "#f2eefc"
OPS = ["div", "mod", "gcd"]
runs = {k: json.load(open(f"results/heldout/chip8_{k}.json"))["rows"] for k in ("before", "after")}

def frac(rows, op):
    rs = [r for r in rows if r["op"] == op]
    c = sum(r["correct"] for r in rs)
    return c, len(rs)

fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
w = 0.36
handles = []
for i, (k, col, hatch, label) in enumerate([("before", BLUE, "", "chip8 before RL"),
                                             ("after", PINK, "//", "chip8 after RL")]):
    for j, op in enumerate(OPS):
        c, n = frac(runs[k], op)
        x = j + (i - 0.5) * w
        ax.bar(x, 100 * c / n, w * 0.92, color=col, hatch=hatch, edgecolor=BG, linewidth=0)
        ax.text(x, 100 * c / n + 1.5, f"{c}/{n}", ha="center", va="bottom", color=FG, fontsize=10)
    handles.append(Patch(facecolor=col, hatch=hatch, edgecolor=BG, label=label))
ax.set_xticks(range(3)); ax.set_xticklabels(OPS, color=FG, fontsize=12)
ax.set_ylim(0, 122); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels([f"{t}%" for t in (0, 25, 50, 75, 100)], color=FG)
ax.set_title("Held-out tools (never trained on): accuracy per op", color=FG, fontsize=13, loc="left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#6b5fa5")
ax.tick_params(colors=FG); ax.grid(axis="y", color="#6b5fa5", alpha=0.25)
ax.set_axisbelow(True)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, labelcolor=FG, fontsize=10)
fig.text(0.01, 0.01, "greedy, single seed, 280 problems per run, digits 2-8", color="#b9b0dd", fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("assets/heldout.png", facecolor=BG)
print("wrote assets/heldout.png")
