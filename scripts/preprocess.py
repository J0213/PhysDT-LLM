"""
Raw data preprocessing for coastal station observations.

Usage:
    python scripts/preprocess.py --data_dir data/raw/ --output_dir data/processed/
"""

import os, re, argparse, logging, glob
from datetime import datetime
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

STATION_IDS = ["XCS","LHT","ZFD","XMD","LYG","LSI","SSN",
               "DCN","NJI","BSG","XMN","DSN","ZLG"]


def parse_station_file(filepath, station_prefix):
    records = []
    basename = os.path.basename(filepath).replace(".txt","").replace(station_prefix,"")
    yr, mo = int(basename[:2]), int(basename[2:])
    year = 2000 + yr
    with open(filepath, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fixed = re.sub(r"(\d{3,4}\.\d)(9999\.9)", r"\1 \2", line)
            parts = fixed.split()
            if len(parts) < 15:
                continue
            try:
                day = int(parts[1])
                hour = int(parts[2][:2])
                air_temp = float(parts[5])
                try:
                    wind_dir = float(parts[6])
                except ValueError:
                    wind_dir = np.nan
                wind_speed = float(parts[7])
                pressure = float(parts[8])
                swh = float(parts[11])
                if swh >= 99.0 or swh < 0: swh = np.nan
                if wind_speed >= 99.0 or wind_speed < 0: wind_speed = np.nan
                if air_temp >= 99.0 or air_temp <= -99: air_temp = np.nan
                if np.isnan(wind_dir) or wind_dir >= 999: wind_dir = np.nan
                if pressure >= 9999 or pressure < 800: pressure = np.nan
                records.append({"datetime": datetime(year,mo,day,hour),
                    "swh":swh, "wind_speed":wind_speed, "wind_dir":wind_dir,
                    "pressure":pressure, "air_temp":air_temp})
            except (ValueError, IndexError):
                continue
    return records


def process_station(data_dir, station, start_date, end_date, max_gap=24):
    files = sorted(glob.glob(os.path.join(data_dir, f"{station}*.txt")))
    if not files:
        return pd.DataFrame()
    all_records = []
    for f in files:
        all_records.extend(parse_station_file(f, station))
    if not all_records:
        return pd.DataFrame()
    df = pd.DataFrame(all_records)
    df = df.sort_values("datetime").drop_duplicates(subset="datetime").reset_index(drop=True)
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    df = df[(df["datetime"] >= start) & (df["datetime"] <= end)]
    full_index = pd.date_range(start=start, end=end, freq="h")
    df = df.set_index("datetime").reindex(full_index)
    df.index.name = "datetime"
    swh_missing = df["swh"].isna()
    gap_groups = (~swh_missing).cumsum()
    gap_lengths = swh_missing.groupby(gap_groups).transform("sum")
    long_gap_mask = swh_missing & (gap_lengths > max_gap)
    df = df.interpolate(method="linear", limit=max_gap)
    df.loc[long_gap_mask] = np.nan
    df = df.dropna().reset_index()
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/raw/")
    p.add_argument("--output_dir", default="data/processed/")
    p.add_argument("--start_date", default="2021-08-01")
    p.add_argument("--end_date", default="2025-08-01")
    p.add_argument("--max_gap", type=int, default=24)
    p.add_argument("--stations", nargs="+", default=None)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    stations = args.stations or STATION_IDS
    # Correct total_hours: inclusive of both endpoints
    total_hours = len(pd.date_range(start=args.start_date, end=args.end_date, freq="h"))
    for station in stations:
        logger.info(f"Processing {station}...")
        df = process_station(args.data_dir, station, args.start_date,
                             args.end_date, args.max_gap)
        if df.empty:
            logger.warning(f"  No valid data for {station}")
            continue
        outpath = os.path.join(args.output_dir, f"{station}.csv")
        df.to_csv(outpath, index=False)
        avail = len(df) / total_hours * 100
        logger.info(f"  Saved: {len(df)} records ({avail:.1f}%)")


if __name__ == "__main__":
    main()
