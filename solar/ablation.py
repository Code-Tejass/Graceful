#!/usr/bin/env python3
"""Score-signal ablation on the test years (thesis Table 5.5).

Each signal is removed from the score in turn and the remaining weights are
re-selected on the training years (see tune.py).

    python3 solar/ablation.py

Writes results/ablation.csv.
"""

import os

import pandas as pd

import config as C
from evaluate import graceful, measure
from simulate import Weather, load_irradiance
from tune import VARIANTS


def main():
    weather = Weather(load_irradiance(C.TEST_WINDOW))
    rows = []
    for panel, battery in C.CELLS:
        full = None
        for variant in VARIANTS:
            r = measure(weather, panel, battery, variant,
                        graceful(panel, battery, variant))
            full = full or r
            rows.append({"panel": panel, "battery": battery, "variant": variant,
                         "accuracy": r["accuracy"], "downtime": r["downtime"],
                         "delta_accuracy": round(r["accuracy"] - full["accuracy"], 4),
                         "delta_downtime": round(r["downtime"] - full["downtime"], 4)})
    path = os.path.join(C.RESULTS_DIR, "ablation.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
