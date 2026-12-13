#!/usr/bin/env python3
"""Thesis Figures 3.2 and 3.3: accuracy and throughput against energy."""

import numpy as np
import pandas as pd

from common import save
import matplotlib.pyplot as plt

import config as C

df = pd.read_csv(C.MODEL_TABLE_CSV).sort_values("avg_energy_j")
names = [f.replace(" ", "\n") for f in df["footprint"]]

# Figure 3.2
fig, ax = plt.subplots(figsize=(9, 6))
for column, label, marker, color, below in (
        ("avg_top1", "Top-1 Accuracy", "o", "#e74c3c", True),
        ("avg_top5", "Top-5 Accuracy", "s", "#3498db", False)):
    ax.plot(df["avg_energy_j"], df[column], marker, ms=8, color=color, label=label)
    for x, y, name in zip(df["avg_energy_j"], df[column], names):
        ax.annotate(name, (x, y), textcoords="offset points",
                    xytext=(0, -10 if below else 10), ha="center",
                    va="top" if below else "bottom", fontsize=8,
                    fontweight="bold", color=color)
ax.margins(x=0.06, y=0.12)
ax.set_xlabel("Average Energy Consumption (J)")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Energy Consumption vs. Accuracy", fontweight="bold")
ax.legend()
ax.grid(alpha=0.3)
save(fig, "energy_vs_accuracy.png")

# Figure 3.3: with constant power, E = P * N / throughput
fig, ax = plt.subplots(figsize=(9, 6))
points = ax.scatter(df["throughput_img_s"], df["avg_energy_j"], s=90,
                    c=df["avg_top1"], cmap="viridis")
power = df["avg_power_w"].mean()
rate = np.linspace(df["throughput_img_s"].min(), df["throughput_img_s"].max(), 200)
ax.plot(rate, power * 50_000 / rate, "--", color="gray",
        label=f"E = {power:.2f} W × 50,000 / throughput")
for x, y, name in zip(df["throughput_img_s"], df["avg_energy_j"], df["footprint"]):
    ax.annotate(name, (x, y), textcoords="offset points", xytext=(8, 4), fontsize=8)
fig.colorbar(points, label="Top-1 accuracy (%)")
ax.set_xlabel("Throughput (images/s)")
ax.set_ylabel("Energy per validation pass (J)")
ax.legend()
ax.grid(alpha=0.3)
save(fig, "energy_vs_throughput.png")
