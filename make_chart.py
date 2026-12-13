"""Draw the README chart from results/generalization.json (real numbers, nothing hard-coded)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [  # fixed categorical order: blue, orange, aqua
    ("純蒸餾", "Distill only (no data)", "#257de0"),
    ("TL-維基", "+ tokenlearn, Wikipedia 60k", "#f47230"),
    ("TL-知乎", "+ tokenlearn, Zhihu questions 60k", "#00b894"),
]
LABELS = {
    "LCQMC": "LCQMC\nQ&A questions",
    "BQ": "BQ\nbank customer service",
    "ATEC": "ATEC\nfintech customer service",
    "STSB": "STS-B\ngeneral sentences",
}

rows = [r for r in json.loads(Path("results/generalization.json").read_text()) if r["benchmark"] in LABELS]

fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
bar_h, gap = 0.24, 0.02
for i, (key, label, color) in enumerate(SERIES):
    for j, r in enumerate(rows):
        keep = r["spearman"][key] / r["spearman"]["老師"] * 100
        y = j + (i - 1) * (bar_h + gap)
        ax.barh(y, keep, height=bar_h, color=color, label=label if j == 0 else None)
        ax.text(keep + 1, y, f"{keep:.0f}%", va="center", fontsize=8.5, color=TEXT)

ax.set_yticks(range(len(rows)), [LABELS[r["benchmark"]] for r in rows], fontsize=9, color=TEXT)
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.axvline(100, color=TEXT2, lw=1, ls="--")
ax.text(100, -0.62, "teacher = 100%", ha="center", fontsize=8, color=TEXT2)
ax.set_xlabel("Quality retained vs. teacher (Spearman ratio, %)", fontsize=9, color=TEXT2)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(colors=TEXT2, length=0)
ax.set_title(
    "21.8 MB static student of bge-small-zh-v1.5: quality kept per benchmark",
    fontsize=10.5, color=TEXT, loc="left", pad=22,
)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.28), ncol=3, frameon=False, fontsize=8.5,
          labelcolor=TEXT, handlelength=1.2)
fig.tight_layout()
fig.savefig("results/retention.png", facecolor="white")
print("saved results/retention.png")
