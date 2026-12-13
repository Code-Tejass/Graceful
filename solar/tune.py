#!/usr/bin/env python3
"""Choose Graceful's weights on the training years (thesis Section 5.1.2).

Searches every weight combination (step 0.05) and smoothing factor
(0.1 ... 0.9) for each of the twelve panel x battery configurations, then
picks the balanced setting (Equation 5.1). The same search gives the
ablation settings, in which one signal's weight is held at zero.

    python3 solar/tune.py            # all 12 configurations, several hours

Writes results/tuned_weights.csv.
"""

import argparse
import os
from multiprocessing import Pool

import pandas as pd

import config as C
from policies import Graceful
from simulate import Weather, accuracy_downtime, load_irradiance, run

WEIGHTS = ["w_soc", "w_sun", "w_now", "w_fcst"]
VARIANTS = {"graceful": None, "no_soc": "w_soc", "no_sun": "w_sun",
            "no_now": "w_now", "no_fcst": "w_fcst"}
ALPHAS = [round(0.1 * i, 1) for i in range(1, 10)]

_weather = None


def weight_grid(steps=20):
    """All (w_soc, w_sun, w_now, w_fcst) multiples of 1/steps that sum to one."""
    return [tuple(round(k / steps, 6) for k in (a, b, c, steps - a - b - c))
            for a in range(steps + 1)
            for b in range(steps + 1 - a)
            for c in range(steps + 1 - a - b)]


def _init_worker():
    global _weather
    _weather = Weather(load_irradiance(C.TRAIN_WINDOW))


def _evaluate(task):
    panel, battery, alpha, weights = task
    policy = Graceful(panel, battery, *weights, alpha=alpha)
    models, accuracy, _ = run(_weather, policy)
    mean, downtime = accuracy_downtime(models, accuracy)
    return (alpha, *weights, round(mean, 4), round(100.0 - downtime, 2))


def pick_balanced(grid):
    """One row per variant: the best of the worse normalized metric."""
    def normalize(x):
        return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x * 0.0

    score = pd.concat([normalize(grid["accuracy"]), normalize(grid["uptime"])],
                      axis=1).min(axis=1)
    picks = {}
    for name, zeroed in VARIANTS.items():
        candidates = score if zeroed is None else score[grid[zeroed] == 0]
        picks[name] = grid.loc[candidates.idxmax()]
    return picks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(C.RESULTS_DIR, "tuned_weights.csv"))
    args = ap.parse_args()

    rows = []
    with Pool(args.workers, initializer=_init_worker) as pool:
        for panel, battery in C.CELLS:
            tasks = [(panel, battery, alpha, weights)
                     for alpha in ALPHAS for weights in weight_grid()]
            grid = pd.DataFrame(pool.map(_evaluate, tasks, chunksize=16),
                                columns=["alpha", *WEIGHTS, "accuracy", "uptime"])
            # Ties are broken toward the higher accuracy x uptime.
            order = (grid["accuracy"] * grid["uptime"]).sort_values(
                ascending=False, kind="stable").index
            grid = grid.loc[order].reset_index(drop=True)
            for name, pick in pick_balanced(grid).items():
                rows.append({"panel": panel, "battery": battery, "variant": name,
                             **{k: pick[k] for k in WEIGHTS + ["alpha"]}})
            print(f"tuned {panel:g} m2 / {battery:g} Wh", flush=True)
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
