#!/usr/bin/env python3
"""Thesis Figures 5.1 and 5.2: accuracy against downtime.

Reads results/test_results.csv (written by solar/evaluate.py).
"""

import os

import pandas as pd

from common import save
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config as C

STYLE = {
    "always_lowest": ("Always Lowest", "#e74c3c", "s", "--"),
    "always_middle": ("Always Middle", "#f39c12", "D", "--"),
    "always_highest": ("Always Highest", "#3498db", "^", "--"),
    "graceful": ("Graceful", "#9b59b6", "*", ":"),
}

results = pd.read_csv(os.path.join(C.RESULTS_DIR, "test_results.csv"))


def size(battery):
    low, high = min(C.BATTERIES_WH), max(C.BATTERIES_WH)
    return 60.0 + 260.0 * (battery - low) / (high - low)


# Figure 5.1: all twelve configurations
fig, axes = plt.subplots(1, 3, figsize=(18, 6.6), sharex=True, sharey=True)
for ax, panel in zip(axes, C.PANELS_M2):
    for name, (label, color, marker, line) in STYLE.items():
        d = results[(results["panel"] == panel)
                    & (results["policy"] == name)].sort_values("battery")
        ax.plot(d["downtime"], d["accuracy"], line, color=color)
        ax.scatter(d["downtime"], d["accuracy"], marker=marker, color=color,
                   s=[size(b) for b in d["battery"]], edgecolors="white", zorder=3)
    ax.set_title(f"{panel:g} m² panel")
    ax.set_xlabel("Downtime (%)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Average Accuracy (Top-1 %)")
handles = [Line2D([], [], color=c, marker=m, ls=ls, ms=9, label=label)
           for label, c, m, ls in STYLE.values()]
handles += [Line2D([], [], color="#888888", marker="o", ls="",
                   ms=size(b) ** 0.5, label=f"{b:g} Wh")
            for b in sorted(C.BATTERIES_WH)]
fig.legend(handles=handles, loc="lower center", ncol=len(handles),
           bbox_to_anchor=(0.5, -0.04))
save(fig, "accuracy_vs_downtime_all.png")

# Figure 5.2: the best-provisioned configuration
fig, ax = plt.subplots(figsize=(9, 6.5))
cell = results[(results["panel"] == 0.5) & (results["battery"] == 100)]
for name, (label, color, marker, _) in STYLE.items():
    row = cell[cell["policy"] == name].iloc[0]
    ax.scatter(row["downtime"], row["accuracy"], marker=marker, color=color, s=260,
               label=f"{label} ({row['accuracy']:.2f}% acc, "
                     f"{row['downtime']:.2f}% down)")
ax.set_xlim(0, cell["downtime"].max() + 6)
ax.set_ylim(cell["accuracy"].min() - 1.5, cell["accuracy"].max() + 1.5)
ax.set_xlabel("Downtime (% of simulation hours)")
ax.set_ylabel("Average Accuracy (Top-1 %)")
ax.set_title("Accuracy vs Downtime, 0.5 m², 100 Wh, test 2021–2025")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
save(fig, "accuracy_vs_downtime_0.5m2_100Wh.png")
