#!/usr/bin/env python3
"""Thesis Figures 5.3-5.6 and Table 5.4: four weather windows at 0.5 m², 85 Wh."""

import os

import pandas as pd

from common import save
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

import config as C
from evaluate import graceful
from policies import BASELINES, SLEEP
from simulate import Weather, accuracy_downtime, load_irradiance, run

PANEL, BATTERY = 0.5, 85.0

# name: (first day, day after the last, title)
WINDOWS = {
    "peak_summer": ("2022-06-17", "2022-06-24", "Peak summer"),
    "unsettled_summer": ("2025-08-01", "2025-08-14", "Unsettled summer"),
    "short_winter_days": ("2023-12-02", "2023-12-09", "Short winter days"),
    "darkest_week": ("2021-12-27", "2022-01-03", "Darkest week"),
}
STYLE = {
    "always_lowest": ("Always Lowest", "#e74c3c"),
    "always_middle": ("Always Middle", "#f39c12"),
    "always_highest": ("Always Highest", "#3498db"),
    "graceful": ("Graceful", "#9b59b6"),
}

weather = Weather(load_irradiance(C.TEST_WINDOW))
times = weather.datetimes
policies = {name: cls(PANEL, BATTERY) for name, cls in BASELINES.items()}
policies["graceful"] = graceful(PANEL, BATTERY)
traces = {name: run(weather, policy) for name, policy in policies.items()}

ids = policies["graceful"].model_ids
table = pd.read_csv(C.MODEL_TABLE_CSV).set_index("model_id")
tick_labels = [f"{table.footprint[m]}\n{table.avg_top1[m]:.1f}% acc" for m in ids]
daily = pd.Series(weather.irradiance).groupby(times.dt.date).sum() / 1000.0

rows = []
for slug, (start, end, title) in WINDOWS.items():
    inside = ((times >= start) & (times < end)).to_numpy()
    sun = daily[(daily.index >= pd.Timestamp(start).date())
                & (daily.index < pd.Timestamp(end).date())]
    row = {"window": title, "start": start, "sun": round(sun.mean() / daily.median(), 2)}

    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(13, 6.9),
        gridspec_kw=dict(height_ratios=[4, 1], hspace=0.12))
    for name, (models, accuracy, _) in traces.items():
        chosen = [m for m, keep in zip(models, inside) if keep]
        mean, downtime = accuracy_downtime(
            chosen, [a for a, keep in zip(accuracy, inside) if keep])
        row[f"downtime_{name}"] = round(downtime, 2)
        if name == "graceful":
            row["accuracy_graceful"] = round(mean, 2)
        label, color = STYLE[name]
        # Sleeping hours are left as gaps.
        top.step(times[inside], [float("nan") if m == SLEEP else ids.index(m)
                                 for m in chosen],
                 where="post", color=color, label=label)
    rows.append(row)

    top.set_yticks(range(len(ids)), tick_labels, fontsize=8)
    top.set_ylabel("Model running")
    top.set_title(f"{title}: {PANEL:g} m², {BATTERY:g} Wh", pad=28)
    top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    top.grid(color="0.92")
    bottom.bar([pd.Timestamp(d) + pd.Timedelta(hours=12) for d in sun.index],
               sun.values, width=0.82, color="#b0873b")
    bottom.axhline(daily.median(), color="0.45", ls="--")
    bottom.set_ylabel("Sun that day\n(kWh/m²)")
    bottom.set_xlim(pd.Timestamp(start), pd.Timestamp(end))
    bottom.xaxis.set_major_locator(mdates.DayLocator())
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.autofmt_xdate()
    save(fig, f"window_{slug}.png")
    plt.close(fig)

summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(C.RESULTS_DIR, "weather_windows.csv"), index=False)
print(summary.to_string(index=False))
