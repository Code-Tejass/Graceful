#!/usr/bin/env python3
"""Fetch historical hourly solar irradiance data from the NASA POWER API."""

import argparse
import math
import os
from datetime import datetime, timedelta

import pandas as pd
import requests

API_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
MAX_DAYS_PER_REQUEST = 366
FILL_VALUE = -999.0


def parse_args():
    today = datetime.now()
    one_year_ago = today - timedelta(days=365)

    parser = argparse.ArgumentParser(
        description="Download hourly solar irradiance from NASA POWER API."
    )
    parser.add_argument("--lat", type=float, default=33.9519, help="Latitude (default: UGA Athens, GA)")
    parser.add_argument("--lon", type=float, default=-83.3576, help="Longitude (default: UGA Athens, GA)")
    parser.add_argument("--start", type=str, default=one_year_ago.strftime("%Y%m%d"), help="Start date YYYYMMDD")
    parser.add_argument("--end", type=str, default=today.strftime("%Y%m%d"), help="End date YYYYMMDD")
    parser.add_argument("--output-dir", type=str, default="solar_energy/data", help="Output directory")
    return parser.parse_args()


def fetch_chunk(lat, lon, start_str, end_str):
    """Fetch one chunk of hourly irradiance data (max ~366 days)."""
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN",
        "community": "RE",
        "latitude": lat,
        "longitude": lon,
        "start": start_str,
        "end": end_str,
        "format": "JSON",
    }
    print(f"  Requesting {start_str} to {end_str} ...")
    resp = requests.get(API_URL, params=params, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    irradiance = data["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
    return irradiance


def split_date_range(start_dt, end_dt):
    """Split a date range into chunks of at most MAX_DAYS_PER_REQUEST days."""
    chunks = []
    chunk_start = start_dt
    while chunk_start < end_dt:
        chunk_end = min(chunk_start + timedelta(days=MAX_DAYS_PER_REQUEST - 1), end_dt)
        chunks.append((chunk_start.strftime("%Y%m%d"), chunk_end.strftime("%Y%m%d")))
        chunk_start = chunk_end + timedelta(days=1)
    return chunks


def build_dataframe(irradiance_dict):
    """Convert {YYYYMMDDHH: value} dict to a sorted DataFrame."""
    rows = []
    for key, value in irradiance_dict.items():
        dt = datetime.strptime(key, "%Y%m%d%H")
        irr = float(value) if value != FILL_VALUE else float("nan")
        rows.append({"datetime": dt, "irradiance_wh_m2": irr})

    df = pd.DataFrame(rows)
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def main():
    args = parse_args()

    start_dt = datetime.strptime(args.start, "%Y%m%d")
    end_dt = datetime.strptime(args.end, "%Y%m%d")
    total_days = (end_dt - start_dt).days

    print(f"Fetching irradiance for ({args.lat}, {args.lon})")
    print(f"  Date range: {args.start} to {args.end} ({total_days} days)")

    chunks = split_date_range(start_dt, end_dt)
    print(f"  Split into {len(chunks)} API request(s)")

    all_irradiance = {}
    for chunk_start, chunk_end in chunks:
        chunk_data = fetch_chunk(args.lat, args.lon, chunk_start, chunk_end)
        all_irradiance.update(chunk_data)

    df = build_dataframe(all_irradiance)

    os.makedirs(args.output_dir, exist_ok=True)
    filename = f"irradiance_{args.lat}_{args.lon}_{args.start}_{args.end}.csv"
    output_path = os.path.join(args.output_dir, filename)
    df.to_csv(output_path, index=False)

    # Print summary
    missing = df["irradiance_wh_m2"].isna().sum()
    valid = df["irradiance_wh_m2"].dropna()
    print(f"\nSaved to: {output_path}")
    print(f"  Total rows: {len(df)}")
    print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f"  Missing values: {missing}")
    if len(valid) > 0:
        print(f"  Irradiance — min: {valid.min():.1f}, max: {valid.max():.1f}, mean: {valid.mean():.1f} Wh/m²")


if __name__ == "__main__":
    main()
