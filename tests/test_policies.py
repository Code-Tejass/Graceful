import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "solar"))

import config as C  # noqa: E402
from evaluate import graceful, measure  # noqa: E402
from policies import SLEEP, AlwaysHighest, Graceful  # noqa: E402
from simulate import Weather, load_irradiance, run  # noqa: E402


def test_baseline_sleeps_rather_than_downgrade():
    policy = AlwaysHighest(0.5, 85.0)
    soc = policy.min_soc_wh + policy.drain_wh[policy.model_ids[0]]
    assert policy._feasible(soc, policy.model_ids[-1]) == SLEEP


def test_graceful_falls_back_to_a_smaller_model():
    policy = Graceful(0.5, 85.0, 0.25, 0.25, 0.25, 0.25, alpha=0.5)
    soc = policy.min_soc_wh + policy.drain_wh[policy.model_ids[0]]
    assert policy._feasible(soc, policy.model_ids[-1]) == policy.model_ids[0]


def test_battery_never_drops_below_floor_while_running():
    weather = Weather(load_irradiance(("2022-01-01", "2022-01-31")))
    policy = graceful(0.15, 45.0)
    models, _, battery = run(weather, policy)
    # Model switches add a one-off recalibration cost, sleep draws its own power.
    repeated = [soc for i, (m, soc) in enumerate(zip(models, battery))
                if m != SLEEP and m in models[:i]]
    assert min(repeated) >= policy.min_soc_wh - 1e-9


def test_reference_cell_matches_stored_results():
    weather = Weather(load_irradiance(C.TEST_WINDOW))
    stored = pd.read_csv(os.path.join(C.RESULTS_DIR, "test_results.csv"))
    row = stored[(stored.panel == 0.5) & (stored.battery == 100)
                 & (stored.policy == "graceful")].iloc[0]
    got = measure(weather, 0.5, 100.0, "graceful", graceful(0.5, 100.0))
    assert got["accuracy"] == row.accuracy
    assert got["downtime"] == row.downtime
