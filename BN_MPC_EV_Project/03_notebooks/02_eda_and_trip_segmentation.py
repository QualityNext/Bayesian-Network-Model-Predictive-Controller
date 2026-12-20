"""
02_eda_and_trip_segmentation.py
Splits aligned 1 Hz drive CSVs into individual trips using idle-current gaps
and saves an EDA summary CSV.
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_DIR = PROJECT_ROOT / "02_processed_data" / "drive_csv"
OUT_TRIPS_DIR = PROJECT_ROOT / "02_processed_data" / "segmented_trips"
OUT_METRICS_DIR = PROJECT_ROOT / "05_results" / "metrics"

DRIVE_FOLDERS = [2, 4, 6, 8, 10, 12, 14]  # Train: 2-12, Test: 14

IDLE_CURRENT_THRESHOLD_A = 1.0  # |Curr_A| < 1 A counts as idle/interpolated gap
MIN_IDLE_GAP_S = 120            # Split trip if idle for >= 2 minutes
MIN_TRIP_DURATION_S = 120       # Keep trips >= 2 minutes
MIN_CURRENT_STD_A = 5.0         # Require real driving dynamics


def segment_folder(folder_num: int) -> list[dict]:
    df = pd.read_csv(IN_DIR / f"drive_folder_{folder_num}.csv")
    split_name = "test" if folder_num in (2, 4, 6) else "train"

    # Mask out contiguous idle/interpolated stretches lasting >= 2 minutes
    is_active = df["Curr_A"].abs() >= IDLE_CURRENT_THRESHOLD_A
    block_id = (is_active != is_active.shift()).cumsum()
    block_len = df.groupby(block_id)["Curr_A"].transform("size")
    active_df = df.loc[~((~is_active) & (block_len >= MIN_IDLE_GAP_S))].copy()

    # Start a new trip ID wherever a removed idle gap creates an index jump
    active_df["raw_trip_id"] = (active_df.index.to_series().diff().fillna(1) > 1).cumsum()

    summary_rows = []
    kept = 0
    for _, grp in active_df.groupby("raw_trip_id"):
        if len(grp) < MIN_TRIP_DURATION_S or grp["Curr_A"].std() < MIN_CURRENT_STD_A:
            continue

        kept += 1
        trip_id = f"f{folder_num}_t{kept:03d}"
        grp = grp.drop(columns=["raw_trip_id"]).reset_index(drop=True)
        grp["Trip_ID"] = trip_id
        grp["Split"] = split_name
        grp["Trip_Time_s"] = np.arange(len(grp), dtype=float)
        grp["Hour_of_Day"] = pd.to_datetime(grp["Epoch_s"], unit="s").dt.hour

        grp.to_csv(OUT_TRIPS_DIR / f"{trip_id}.csv", index=False)

        summary_rows.append({
            "Trip_ID": trip_id,
            "Folder": folder_num,
            "Split": split_name,
            "Rows_1Hz": len(grp),
            "Duration_min": round(len(grp) / 60.0, 2),
            "Power_Mean_kW": round(grp["Power_kW"].mean(), 3),
            "Power_Min_kW": round(grp["Power_kW"].min(), 3),
            "Power_Max_kW": round(grp["Power_kW"].max(), 3),
            "SoC_Start_pct": round(grp["SoC_pct"].iloc[0], 2),
            "SoC_End_pct": round(grp["SoC_pct"].iloc[-1], 2),
            "Temp_Mean_C": round(grp["Temp_C"].mean(), 2),
            "Regen_Ratio": round(grp["Is_Regen"].mean(), 3),
        })

    print(f"Folder {folder_num:2d} ({split_name}) -> {kept} valid trips")
    return summary_rows


if __name__ == "__main__":
    OUT_TRIPS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_METRICS_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = [row for f in DRIVE_FOLDERS for row in segment_folder(f)]
    summary_df = pd.DataFrame(all_rows)
    summary_df.to_csv(OUT_METRICS_DIR / "trip_summary.csv", index=False)

    print(f"\nTotal: {len(summary_df)} | Train: {(summary_df['Split']=='train').sum()} | Test: {(summary_df['Split']=='test').sum()}")