"""Hour-by-hour solar and battery simulation."""

import numpy as np
import pandas as pd

import config as C
from policies import SLEEP


def load_irradiance(window, path=C.IRRADIANCE_CSV):
    """Hourly irradiance between two dates, inclusive."""
    df = pd.read_csv(path, parse_dates=["datetime"])
    df = df.rename(columns={"irradiance_wh_m2": "irradiance_wm2"})
    start, end = window
    mask = (df["datetime"] >= start) & (df["datetime"] <= end + " 23:59:59")
    return df.loc[mask].reset_index(drop=True)


class Weather:
    """Irradiance with the noisy 24-hour forecast issued at each hour.

    Every policy and every candidate setting sees the same seeded forecasts.
    """

    def __init__(self, df):
        self.irradiance = df["irradiance_wm2"].to_numpy()
        self.datetimes = df["datetime"]
        self.days = [t.date() for t in df["datetime"]]
        rng = np.random.default_rng(C.FORECAST_SEED)
        self.forecasts = []
        for h in range(len(df)):
            actual = self.irradiance[h:h + 24]
            noise = rng.normal(1.0, C.FORECAST_NOISE_SIGMA, size=len(actual))
            noisy = np.clip(actual * noise, 0.0, None).tolist()
            self.forecasts.append(noisy + [0.0] * (24 - len(noisy)))


def run(weather, policy):
    """Simulate one policy from a full battery.

    Returns three per-hour lists: model chosen, accuracy (0 when asleep) and
    battery state of charge (Wh) at the end of the hour.
    """
    policy.reset()
    soc = policy.battery_wh
    models, accuracy, battery = [], [], []
    for h, irradiance in enumerate(weather.irradiance):
        model, bn_j = policy.step(soc, weather.days[h], h % 24, irradiance,
                                  weather.forecasts[h])
        drain = policy.drain_wh[model] + bn_j / 3600.0 / C.DC_DC_EFFICIENCY
        soc = max(0.0, min(policy.battery_wh,
                           soc + policy.charge_wh(irradiance) - drain))
        models.append(model)
        accuracy.append(policy.accuracy.get(model, 0.0))
        battery.append(soc)
    return models, accuracy, battery


def accuracy_downtime(models, accuracy):
    """(mean top-1 % over awake hours, % of hours asleep), Equations 5.2-5.3."""
    awake = [a for m, a in zip(models, accuracy) if m != SLEEP]
    mean = float(np.mean(awake)) if awake else 0.0
    return mean, 100.0 * (len(models) - len(awake)) / len(models)
