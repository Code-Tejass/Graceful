#!/usr/bin/env python3
"""Phase 2: Convert hourly solar irradiance into energy stored in a Li-ion battery.

Models losses at two stages:
  1. Charge controller (MPPT) losses
  2. Battery charging losses

Reads Phase 1 irradiance CSV, runs hour-by-hour simulation, outputs battery
charging CSV and prints a summary.
"""

import argparse
import os

import numpy as np
import pandas as pd


# ── Default parameters ────────────────────────────────────────────────────────
PANEL_AREA_M2 = 0.5
PANEL_EFFICIENCY = 0.20
CONTROLLER_EFFICIENCY = 0.87
BATTERY_CAPACITY_WH = 340.0
BATTERY_CHARGE_EFFICIENCY = 0.95
MIN_SOC_WH = 68.0  # 20% DoD limit (not used in Phase 2 charge-only sim)
INITIAL_SOC_WH = 0.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulate battery charging from solar irradiance data."
    )
    parser.add_argument(
        "--irradiance-csv", required=True,
        help="Path to Phase 1 irradiance CSV (datetime, irradiance_wh_m2)",
    )
    parser.add_argument("--panel-area", type=float, default=PANEL_AREA_M2)
    parser.add_argument("--panel-efficiency", type=float, default=PANEL_EFFICIENCY)
    parser.add_argument("--controller-efficiency", type=float, default=CONTROLLER_EFFICIENCY)
    parser.add_argument("--battery-capacity", type=float, default=BATTERY_CAPACITY_WH)
    parser.add_argument("--charge-efficiency", type=float, default=BATTERY_CHARGE_EFFICIENCY)
    parser.add_argument("--initial-soc", type=float, default=INITIAL_SOC_WH,
                        help="Initial battery state of charge in Wh")
    parser.add_argument("--output-dir", type=str, default="solar_energy/data")
    return parser.parse_args()


def simulate(df, panel_area, panel_efficiency, controller_efficiency,
             charge_efficiency, battery_capacity, initial_soc):
    """Run hour-by-hour battery charging simulation.

    Returns a DataFrame with all intermediate columns.
    """
    irradiance = df["irradiance_wh_m2"].values.copy()

    # Handle missing / negative values
    irradiance = np.where(np.isnan(irradiance), 0.0, irradiance)
    irradiance = np.clip(irradiance, 0.0, None)

    n = len(irradiance)
    panel_output_w = irradiance * panel_area * panel_efficiency
    after_controller_w = panel_output_w * controller_efficiency
    loss_controller_w = panel_output_w - after_controller_w
    energy_to_battery_w = after_controller_w * charge_efficiency
    loss_battery_w = after_controller_w - energy_to_battery_w

    battery_soc_wh = np.zeros(n)
    clipped_w = np.zeros(n)

    soc = initial_soc
    for i in range(n):
        new_soc = soc + energy_to_battery_w[i]
        if new_soc > battery_capacity:
            clipped_w[i] = new_soc - battery_capacity
            new_soc = battery_capacity
        battery_soc_wh[i] = new_soc
        soc = new_soc

    result = pd.DataFrame({
        "datetime": df["datetime"].values,
        "irradiance_wm2": irradiance,
        "panel_output_w": panel_output_w,
        "after_controller_w": after_controller_w,
        "energy_to_battery_w": energy_to_battery_w,
        "battery_soc_wh": battery_soc_wh,
        "battery_pct": (battery_soc_wh / battery_capacity) * 100.0,
        "loss_controller_w": loss_controller_w,
        "loss_battery_w": loss_battery_w,
        "clipped_w": clipped_w,
    })
    return result


def print_summary(result, battery_capacity):
    """Print human-readable summary of the simulation."""
    total_panel = result["panel_output_w"].sum()
    total_loss_ctrl = result["loss_controller_w"].sum()
    total_loss_batt = result["loss_battery_w"].sum()
    total_stored = result["energy_to_battery_w"].sum() - result["clipped_w"].sum()
    total_clipped = result["clipped_w"].sum()

    charging_rates = result["energy_to_battery_w"]
    peak_charge = charging_rates.max()
    avg_charge = charging_rates[charging_rates > 0].mean() if (charging_rates > 0).any() else 0.0

    final_soc = result["battery_soc_wh"].iloc[-1]
    final_pct = result["battery_pct"].iloc[-1]

    # Time to reach full charge
    full_rows = result[result["battery_soc_wh"] >= battery_capacity]
    if len(full_rows) > 0:
        first_full = full_rows.index[0]
        hours_to_full = first_full + 1  # 0-indexed hours from start
        time_to_full_str = f"{hours_to_full} hours"
    else:
        time_to_full_str = "Never reached full charge"

    print("\n" + "=" * 60)
    print("  BATTERY CHARGING SIMULATION SUMMARY")
    print("=" * 60)
    print(f"  Total solar panel output:    {total_panel:>10.1f} Wh")
    print(f"  Lost at controller:          {total_loss_ctrl:>10.1f} Wh")
    print(f"  Lost during charging:        {total_loss_batt:>10.1f} Wh")
    print(f"  Energy stored in battery:    {total_stored:>10.1f} Wh")
    print(f"  Energy clipped (wasted):     {total_clipped:>10.1f} Wh")
    print(f"  Peak charging rate:          {peak_charge:>10.2f} W")
    print(f"  Avg charging rate (sun hrs): {avg_charge:>10.2f} W")
    print(f"  Final battery SoC:           {final_soc:>10.1f} Wh ({final_pct:.1f}%)")
    print(f"  Time to full charge:         {time_to_full_str}")
    print("=" * 60 + "\n")


def main():
    args = parse_args()

    # Load irradiance CSV
    if not os.path.isfile(args.irradiance_csv):
        print(f"ERROR: Irradiance CSV not found: {args.irradiance_csv}")
        print("  Run Phase 1 (fetch_nasa_power.py) first to generate it.")
        raise SystemExit(1)

    df = pd.read_csv(args.irradiance_csv, parse_dates=["datetime"])
    print(f"Loaded {len(df)} hourly records from {args.irradiance_csv}")

    # Run simulation
    result = simulate(
        df,
        panel_area=args.panel_area,
        panel_efficiency=args.panel_efficiency,
        controller_efficiency=args.controller_efficiency,
        charge_efficiency=args.charge_efficiency,
        battery_capacity=args.battery_capacity,
        initial_soc=args.initial_soc,
    )

    # Save output CSV
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "battery_charging_simulation.csv")
    result.to_csv(output_path, index=False)
    print(f"Saved simulation to {output_path}")

    # Print summary
    print_summary(result, args.battery_capacity)


if __name__ == "__main__":
    main()
