from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
CLEAN_SUMMARY = PROJECT_ROOT / "05_results" / "metrics" / "clean_trip_summary.csv"
TRIPS_DIR = PROJECT_ROOT / "02_processed_data" / "segmented_trips"

summary = pd.read_csv(CLEAN_SUMMARY)
train_trips = summary[summary["Split"] == "train"]

dt = 60  # use 60-second windows so slow temp changes aren't drowned out by sensor noise
dT_dt_list, I2_list, T_list = [], [], []

for trip_id in train_trips["Trip_ID"]:
    df = pd.read_csv(TRIPS_DIR / f"{trip_id}.csv")
    if len(df) <= dt:
        continue

    temp = df["Temp_C"].to_numpy(dtype=float)
    curr = df["Curr_A"].to_numpy(dtype=float)

    # Average current^2 over each 60-second window and compute rate of temp change (°C/s)
    for start in range(0, len(df) - dt, dt):
        dT_dt = (temp[start + dt] - temp[start]) / dt
        mean_I2 = np.mean(curr[start : start + dt] ** 2)
        mean_T = np.mean(temp[start : start + dt])

        dT_dt_list.append(dT_dt)
        I2_list.append(mean_I2)
        T_list.append(mean_T)

y = np.array(dT_dt_list)
# Linear model: dT/dt = a * I^2 - b * T + c  (where c = b * T_ambient)
X = np.column_stack([I2_list, -np.array(T_list), np.ones(len(y))])
coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

a_heat, b_cool, c_offset = coeffs
T_amb_est = c_offset / b_cool if b_cool > 0 else np.nan

# Optional sanity check using prediction R^2
y_pred = X @ coeffs
r2 = 1.0 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)

print("=== ESTIMATED LUMPED THERMAL PARAMETERS (FROM TRAINING TRIPS) ===")
print(f"Heating Ratio (R / C_th)     : {a_heat:.3e}  °C/(s·A²)")
print(f"Cooling Ratio (hA / C_th)    : {b_cool:.3e}  1/s")
print(f"Implied Ambient Temp (T_amb) : {T_amb_est:.2f}  °C")
print(f"Thermal Time Constant (1/b)  : {1/b_cool if b_cool > 0 else np.nan:.1f}  s")
print(f"Window Fit R² (60s steps)    : {r2:.3f}  (across {len(y)} windows)")

import json

METRICS_DIR = PROJECT_ROOT / "05_results" / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = METRICS_DIR / "thermal_params.json"

thermal_params = {
    "heating_ratio_c_per_s_a2": float(a_heat),
    "cooling_ratio_per_s": float(b_cool),
    "t_ambient_c": float(T_amb_est),
    "thermal_time_constant_s": float(1.0 / b_cool) if b_cool > 0 else None,
    "fit_r2_60s": float(r2),
    "num_windows": int(len(y)),
    "window_dt_s": int(dt),
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(thermal_params, f, indent=2)

print(f"\nSaved thermal parameters to: {OUT_JSON}")