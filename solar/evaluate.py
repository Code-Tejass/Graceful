#!/usr/bin/env python3
"""Evaluate all four policies on the held-out test years.

    python3 solar/evaluate.py

Writes results/test_results.csv: accuracy, downtime and model-selection shares
for the twelve configurations (thesis Tables 5.2 and 5.3).
"""

import os

import pandas as pd

import config as C
from policies import BASELINES, SLEEP, Graceful
from simulate import Weather, accuracy_downtime, load_irradiance, run

TUNED_CSV = os.path.join(C.RESULTS_DIR, "tuned_weights.csv")


def graceful(panel, battery, variant="graceful", weights_csv=TUNED_CSV):
    """Graceful with the tuned weights of one configuration."""
    table = pd.read_csv(weights_csv)
    row = table[(table["panel"] == panel) & (table["battery"] == battery)
                & (table["variant"] == variant)].iloc[0]
    return Graceful(panel, battery, row["w_soc"], row["w_sun"], row["w_now"],
                    row["w_fcst"], alpha=row["alpha"])


def measure(weather, panel, battery, name, policy):
    models, accuracy, _ = run(weather, policy)
    mean, downtime = accuracy_downtime(models, accuracy)
    shares = {f"share_{m}": round(100.0 * models.count(m) / len(models), 4)
              for m in policy.model_ids + [SLEEP]}
    return {"panel": panel, "battery": battery, "policy": name,
            "accuracy": round(mean, 4), "downtime": round(downtime, 4), **shares}


def main():
    weather = Weather(load_irradiance(C.TEST_WINDOW))
    rows = []
    for panel, battery in C.CELLS:
        for name, cls in BASELINES.items():
            rows.append(measure(weather, panel, battery, name, cls(panel, battery)))
        rows.append(measure(weather, panel, battery, "graceful",
                            graceful(panel, battery)))
    results = pd.DataFrame(rows)
    path = os.path.join(C.RESULTS_DIR, "test_results.csv")
    results.to_csv(path, index=False)
    print(results[["panel", "battery", "policy", "accuracy", "downtime"]]
          .to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
