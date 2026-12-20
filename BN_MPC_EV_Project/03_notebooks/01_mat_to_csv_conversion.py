"""
01_mat_to_csv_conversion.py
Converts MATLAB v7.3 (HDF5) EV drive files into aligned 1 Hz CSVs.
"""

from pathlib import Path
import h5py
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DRIVE_DIR = PROJECT_ROOT / "01_raw_data" / "Drive"
OUT_DIR = PROJECT_ROOT / "02_processed_data" / "drive_csv"

DRIVE_FOLDERS = [2, 4, 6, 8, 10, 12, 14]
DT = 1.0  # 1 Hz resampling interval (seconds)

# (time_key, value_key, output_col_name)
SIGNAL_PAIRS = [
    ("TimeCurr", "Curr", "Curr_A"),
    ("TimeVolt", "Volt", "Volt_V"),
    ("TimeSoC", "SoC", "SoC_pct"),
    ("TimeTemp", "Temp", "Temp_C"),
    ("TimeEpoch", "Epoch", "Epoch_s"),
]


def load_mat_signals(mat_path: Path) -> dict[str, np.ndarray]:
    """Extract all numeric datasets from a MATLAB v7.3 (HDF5) file."""
    data = {}

    def _extract(name: str, obj) -> None:
        if not name.startswith("#") and isinstance(obj, h5py.Dataset):
            if np.issubdtype(obj.dtype, np.number):
                data[name.split("/")[-1]] = np.asarray(obj[()], dtype=float).ravel()

    with h5py.File(mat_path, "r") as f:
        f.visititems(_extract)

    return data


def convert_folder(folder_num: int) -> None:
    sig = load_mat_signals(RAW_DRIVE_DIR / f"Folder{folder_num}" / "Raw.mat")

    # Find overlapping time window across all 5 signals
    t_start = max(np.nanmin(sig[t_key]) for t_key, _, _ in SIGNAL_PAIRS)
    t_end = min(np.nanmax(sig[t_key]) for t_key, _, _ in SIGNAL_PAIRS)
    t_grid = np.arange(t_start, t_end, DT)

    df = pd.DataFrame({"Time_s": t_grid - t_grid[0]})
    for t_key, v_key, col_name in SIGNAL_PAIRS:
        t_vals, idx = np.unique(sig[t_key], return_index=True)
        df[col_name] = np.interp(t_grid, t_vals, sig[v_key][idx])

    df["Power_kW"] = (df["Volt_V"] * df["Curr_A"]) / 1000.0
    df["Is_Regen"] = (df["Curr_A"] < 0).astype(int)
    df["Folder"] = folder_num

    out_csv = OUT_DIR / f"drive_folder_{folder_num}.csv"
    df.to_csv(out_csv, index=False)
    print(f"[DONE] {out_csv.name} | rows={len(df):,} | duration={df['Time_s'].iloc[-1]:.1f} s")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for folder_num in DRIVE_FOLDERS:
        convert_folder(folder_num)