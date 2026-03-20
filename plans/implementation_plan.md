# Multi-Model Evaluation Plan — 6 Selected CompOFA Subnets

**Goal:** Evaluate 6 specific subnets (professor's selection: footprints #2, #6, #8, #12, #17, #20) on Jetson with BN calibration.

---

## Do Different Configs in the Same Region Give Different Accuracy?

**Yes, absolutely.** Even though two configs share the same total depth and total width, they produce different accuracies because:

1. **Stage channel widths are different**: The 5 stages have base channels of 24, 40, 80, 112, 160. Adding depth+width to Stage 5 (160ch) has much more computational capacity than Stage 1 (24ch).

2. **Squeeze-and-Excitation (SE) blocks**: Stages 3, 5, 6 use SE attention — depth there matters more for accuracy.

3. **Resolution processing**: Early stages process high-resolution features (56×56), later stages process low-resolution (7×7). Deeper early stages = more computation on large feature maps.

4. **In practice**, accuracy differences within a region are typically **0.5–2%** — not huge, but measurable.

## How to Choose a Config From Each Region

Three strategies, from simplest to most thorough:

### Strategy A: "Sorted/Canonical" (Simplest — Recommended)
Pick the config where **depth increases from left to right** (smaller stages first, larger stages last). This is a common heuristic in neural architecture design — put more capacity in later stages where features are more abstract.

### Strategy B: "Representative Average" 
Pick the config that is the **median/lexicographic middle** of the group.

### Strategy C: "Mini-NAS" (Most Thorough)
Evaluate **all** configs in each region, pick the best. This is the most principled but takes N× longer. The script can optionally support this.

> [!IMPORTANT]
> **I recommend Strategy A** (ascending depth order). It's what neural architecture search typically converges on, and it's reproducible/explainable in your thesis. If your professor wants you to try multiple, we can add Strategy C as a mode in the script.

---

## The 6 Selected Models (Strategy A — Ascending Depth)

| # | Footprint | Total Depth | Total Width | Recommended Config | Rationale |
|---|-----------|-------------|-------------|-------------------|-----------|
| **2** | D=11 W=36 | 11 | 36 | [(2,2,2,2,3)](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/eval_config_mac.py#80-146) | Only 5 configs; this puts the one deeper stage last |
| **6** | D=13 W=54 | 13 | 54 | [(2,2,2,3,4)](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/eval_config_mac.py#80-146) | Ascending — min depth first, max depth last |
| **8** | D=14 W=60 | 14 | 60 | [(2,2,3,3,4)](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/eval_config_mac.py#80-146) | 30 configs; ascending puts more capacity in later stages |
| **12** | D=15 W=72 | 15 | 72 | [(2,2,3,4,4)](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/eval_config_mac.py#80-146) | Ascending — two deep stages at the end |
| **17** | D=17 W=90 | 17 | 90 | [(2,3,4,4,4)](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/eval_config_mac.py#80-146) | Ascending — one narrow stage, rest are deep |
| **20** | D=19 W=108 | 19 | 108 | [(3,4,4,4,4)](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/eval_config_mac.py#80-146) | Only 5 configs; this keeps S1 lightest |

---

## Proposed Script

#### [NEW] [eval_selected_models_jetson.py](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/jetson_nano/eval_selected_models_jetson.py)

The script will:
1. Define the 6 configs as a list (easily editable)
2. For each config: [set_active_subnet()](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/ofa/elastic_nn/networks/ofa_mbv3.py#227-249) → extract subnet → calibrate BN → validate
3. Print a summary table and save results to CSV

The `e` parameter expands per-stage depths into per-block ratios using the compound rule:
```python
WIDTH_MAP = {2: 3, 3: 4, 4: 6}
# For d=[2,2,3,4,4], the per-block e list becomes:
# [3,3,3,3, 3,3,3,3, 4,4,4,4, 6,6,6,6, 6,6,6,6]  (4 blocks per stage × 5 stages = 20)
```

## Verification

- **Sanity check**: Model #20 near-max should produce accuracy close to [eval_max_calibrated_jetson.py](file:///Users/tejas/Desktop/Thesis/CompOFA%20Code/jetson_nano/eval_max_calibrated_jetson.py)
- **Trend check**: Accuracy should generally increase from model #2 → #20
- Run on Jetson with: `PYTHONPATH=$(pwd) python3 jetson_nano/eval_selected_models_jetson.py -n <checkpoint> --imagenet_path <path> -b 16 -j 2`
