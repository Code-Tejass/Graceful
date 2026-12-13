#!/usr/bin/env python3
"""Thesis Figure 3.1: the 243 sub-networks and their 21 footprints."""

import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# 1. Define the CompOFA Coupling Rules
# 5 Stages total. Each stage picks a depth (2, 3, or 4)
depth_choices = [2, 3, 4]

# CompOFA Rule: Width (Expansion Ratio) is hard-linked to Depth
width_mapping = {
    2: 3,  # Depth 2 -> Expansion 3
    3: 4,  # Depth 3 -> Expansion 4
    4: 6   # Depth 4 -> Expansion 6
}

# 2. Generate all 243 Architectures (3x3x3x3x3)
all_models = list(itertools.product(depth_choices, repeat=5))

total_depths = []
total_widths = []

for model in all_models:
    # 'model' is a tuple like (2, 3, 4, 2, 3) representing the depth of the 5 stages
    
    # Calculate Total Network Depth (Sum of all blocks)
    # Min: 10 (2*5), Max: 20 (4*5)
    D = sum(model)
    
    # Calculate Total Network Width Capacity
    # We multiply the depth of the stage by its expansion ratio to get the "volume" of that stage
    W = sum([d * width_mapping[d] for d in model])
    
    total_depths.append(D)
    total_widths.append(W)

# 3. Count overlaps (Many models have the exact same total footprint)
points = list(zip(total_depths, total_widths))
point_counts = Counter(points)

# Extract data for plotting
x_depth = [p[0] for p in point_counts.keys()]
y_width = [p[1] for p in point_counts.keys()]
bubble_sizes = [point_counts[p] * 50 for p in point_counts.keys()] # Scale for visibility

# 4. Plotting the Graph
plt.figure(figsize=(10, 6))

# Create the bubble scatter plot
scatter = plt.scatter(x_depth, y_width, s=bubble_sizes, c=y_width, cmap='viridis', alpha=0.8, edgecolors='white')

# Formatting for a Thesis-quality look
plt.title("CompOFA Architecture Search Space (243 Models)", fontsize=14, fontweight='bold')
plt.xlabel("Total Network Depth (Sum of Blocks in all Stages)", fontsize=12)
plt.ylabel("Total Network Width Capacity (Sum of Expansions)", fontsize=12)

# Add grid and colorbar
plt.grid(True, linestyle='--', alpha=0.5)
cbar = plt.colorbar(scatter)
cbar.set_label('Width Complexity (Color gradient)', rotation=270, labelpad=15)

# Add text annotations inside the bubbles to show how many models are in that cluster
for i, txt in enumerate(point_counts.values()):
    plt.annotate(txt, (x_depth[i], y_width[i]), ha='center', va='center', fontsize=9, color='white' if txt > 10 else 'black')

plt.tight_layout()
os.makedirs(OUT, exist_ok=True)
plt.savefig(os.path.join(OUT, "compofa_search_space.png"), dpi=300)

print(f"Successfully plotted {len(all_models)} total architectures clustered into {len(point_counts)} unique footprints.")