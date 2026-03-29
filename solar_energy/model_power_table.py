#!/usr/bin/env python3
"""Phase 3: Build model power lookup table from Jetson energy measurements.

Reads energy + duration CSVs from two Jetson Orin devices, computes average
power draw (W) per model, and outputs a sorted lookup table for Phase 4.
"""

import argparse
import os
import sys

import pandas as pd


DEFAULT_CSV_PATHS = [
    "Energy Data/1742 results_selected_models.csv",
    "Energy Data/1752 results_selected_models.csv",
]

NUM_RUNS = 5


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build model power lookup table from Jetson energy measurements."
    )
    parser.add_argument(
        "--csv", action="append", default=None,
        help="Path to an energy results CSV (repeat for multiple files). "
             "Defaults to 1742 and 1752 CSVs.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="solar_energy/data",
        help="Directory for output CSV (default: solar_energy/data)",
    )
    return parser.parse_args()


def load_csvs(csv_paths):
    """Load and concatenate energy CSVs from multiple Orin devices."""
    frames = []
    for path in csv_paths:
        if not os.path.isfile(path):
            print(f"ERROR: CSV not found: {path}")
            sys.exit(1)
        df = pd.read_csv(path)
        if "duration_run1_s" not in df.columns:
            print(f"ERROR: {path} is missing duration columns. "
                  "Re-run eval script with timing enabled.")
            sys.exit(1)
        frames.append(df)
        print(f"Loaded {len(df)} models from {path}")
    return pd.concat(frames, ignore_index=True)


def compute_power_table(df):
    """Compute average power, energy, duration, and accuracy per model.

    For each model_id, averages across all rows (devices) and all 5 runs.
    Returns a DataFrame sorted by avg_power_w ascending.
    """
    records = []
    for model_id, group in df.groupby("model_id"):
        energies = []
        durations = []
        top1s = []
        top5s = []

        for _, row in group.iterrows():
            for i in range(1, NUM_RUNS + 1):
                energy = row[f"energy_run{i}_j"]
                duration = row[f"duration_run{i}_s"]
                if duration <= 0:
                    print(f"  WARNING: model {model_id} run {i} has duration={duration}, skipping")
                    continue
                energies.append(energy)
                durations.append(duration)
                top1s.append(row[f"top1_run{i}"])
                top5s.append(row[f"top5_run{i}"])

        avg_energy = sum(energies) / len(energies)
        avg_duration = sum(durations) / len(durations)
        powers = [e / d for e, d in zip(energies, durations)]
        avg_power = sum(powers) / len(powers)

        first = group.iloc[0]
        records.append({
            "model_id": int(model_id),
            "footprint": first["footprint"],
            "depth": first["depth"],
            "avg_energy_j": round(avg_energy, 2),
            "avg_duration_s": round(avg_duration, 2),
            "avg_power_w": round(avg_power, 2),
            "avg_top1": round(sum(top1s) / len(top1s), 3),
            "avg_top5": round(sum(top5s) / len(top5s), 3),
        })

    result = pd.DataFrame(records)
    result = result.sort_values("avg_power_w").reset_index(drop=True)
    return result


def print_summary(table, n_devices):
    """Print a formatted summary of the model power table."""
    n_runs = NUM_RUNS * n_devices

    print(f"\n{'=' * 70}")
    print(f"  MODEL POWER TABLE (averaged across {n_devices} Orin devices, {n_runs} runs per model)")
    print(f"{'=' * 70}")
    print(f"  {'Model':<8} {'Footprint':<14} {'Power (W)':>10} {'Energy (J)':>11} "
          f"{'Duration (s)':>13} {'Top-1':>7} {'Top-5':>7}")
    print(f"  {'-' * 66}")
    for _, row in table.iterrows():
        print(f"  #{row['model_id']:<7} {row['footprint']:<14} {row['avg_power_w']:>10.2f} "
              f"{row['avg_energy_j']:>11.1f} {row['avg_duration_s']:>13.1f} "
              f"{row['avg_top1']:>7.3f} {row['avg_top5']:>7.3f}")
    print(f"{'=' * 70}\n")


def main():
    args = parse_args()
    csv_paths = args.csv if args.csv else DEFAULT_CSV_PATHS

    df = load_csvs(csv_paths)
    table = compute_power_table(df)

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "model_power_table.csv")
    table.to_csv(output_path, index=False)
    print(f"Saved model power table to {output_path}")

    print_summary(table, n_devices=len(csv_paths))


if __name__ == "__main__":
    main()
