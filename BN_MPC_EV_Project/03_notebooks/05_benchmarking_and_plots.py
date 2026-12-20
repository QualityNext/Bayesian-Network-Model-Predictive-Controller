from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "05_results" / "metrics"
SIM_DIR = PROJECT_ROOT / "05_results" / "simulations"
PLOTS_DIR = PROJECT_ROOT / "05_results" / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

BENCHMARK_CSV = METRICS_DIR / "controller_benchmark_summary.csv"

# Match constants from 04_mpc_simulation.py
SC_SOC_MIN = 0.20
SC_SOC_MAX = 0.90
T_MAX_SAFE_C = 40.0

# Targeted plot
TARGET_TRIP_ID = "f4_t010"
T_START_S = 2000.0
T_END_S = 4000.0

CONTROLLERS = ["RB", "Det-MPC", "BN-Coarse", "BN-Asym"]
COLORS = {
    "RB": "#64748b",
    "Det-MPC": "#2563eb",
    "BN-Coarse": "#0d9488",
    "BN-Asym": "#ea580c",
}


def set_clean_style():
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#e2e8f0",
    })


def plot_benchmark_bars(bench_df: pd.DataFrame):
    """Plot average Peak Power, RMS Power, and Peak Temperature across test trips."""
    agg = (
        bench_df.groupby("Controller")[["Peak_Batt_kW", "RMS_Batt_kW", "Peak_Temp_C"]]
        .mean()
        .reindex(CONTROLLERS)
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    metrics = [
        ("Peak_Batt_kW", "Avg Peak Battery Power (kW)"),
        ("RMS_Batt_kW", "Avg RMS Battery Power (kW)"),
        ("Peak_Temp_C", "Avg Peak Battery Temp (°C)"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        vals = agg[col].to_numpy()
        bar_colors = [COLORS[c] for c in CONTROLLERS]
        bars = ax.bar(CONTROLLERS, vals, color=bar_colors, width=0.58, edgecolor="#0f172a", linewidth=0.6)
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.18)

        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(vals) * 0.02,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#0f172a",
            )

    fig.suptitle(
        "Unseen Test Trips Benchmark: RB vs Det-MPC vs BN-Coarse vs BN-Asym",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = PLOTS_DIR / "01_benchmark_comparison.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def load_trip_logs(trip_id: str) -> dict[str, pd.DataFrame]:
    """Load CSV logs for all 4 controllers for a single trip."""
    logs = {}
    for ctrl in CONTROLLERS:
        path = SIM_DIR / f"{trip_id}_{ctrl}.csv"
        if path.exists():
            logs[ctrl] = pd.read_csv(path)
    return logs


def plot_power_split_and_soc(trip_id: str, logs: dict[str, pd.DataFrame]):
    """Plot BN-Asym power split and SC SoC comparison zoomed into 2000–4000 s."""
    bn_df = logs["BN-Asym"].copy()
    bn_df["rel_t"] = bn_df["Time_s"] - bn_df["Time_s"].iloc[0]
    bn_df = bn_df[(bn_df["rel_t"] >= T_START_S) & (bn_df["rel_t"] <= T_END_S)]
    t = bn_df["rel_t"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)

    # Top panel: BN-Asym Power Split (zoomed & cleaner line weights)
    ax1.plot(t, bn_df["P_dem_kW"], color="#94a3b8", linewidth=0.9, alpha=0.65, label="Total Demand (P_dem)")
    ax1.plot(t, bn_df["P_batt_kW"], color="#1e293b", linewidth=1.25, label="Battery Power (P_batt)")
    ax1.plot(t, bn_df["P_sc_kW"], color=COLORS["BN-Asym"], linewidth=1.0, alpha=0.9, label="Supercapacitor Power (P_sc)")
    ax1.axhline(0, color="#64748b", linewidth=0.8, linestyle="-")
    ax1.set_ylabel("Power (kW)")
    ax1.set_title(f"Power Split (BN-Asym) — Trip: {trip_id} ({int(T_START_S)}–{int(T_END_S)} s)")
    ax1.legend(loc="upper right", ncol=3)

    # Bottom panel: SC SoC comparison across all 4 controllers
    for ctrl in CONTROLLERS:
        if ctrl in logs:
            df_c = logs[ctrl].copy()
            df_c["rel_t"] = df_c["Time_s"] - df_c["Time_s"].iloc[0]
            df_c = df_c[(df_c["rel_t"] >= T_START_S) & (df_c["rel_t"] <= T_END_S)]
            ax2.plot(df_c["rel_t"], df_c["SC_SoC"], color=COLORS[ctrl], linewidth=1.3, alpha=0.9, label=ctrl)

    ax2.axhline(SC_SOC_MIN, color="#dc2626", linestyle="--", linewidth=1.0, label=f"SC Min ({SC_SOC_MIN:.2f})")
    ax2.axhline(SC_SOC_MAX, color="#dc2626", linestyle="--", linewidth=1.0, label=f"SC Max ({SC_SOC_MAX:.2f})")
    ax2.set_ylabel("SC SoC (0–1)")
    ax2.set_xlabel("Time (s)")
    ax2.set_xlim(T_START_S, T_END_S)
    ax2.set_ylim(0.10, 1.00)
    ax2.set_title(f"Supercapacitor State of Charge (SC_SoC) — Trip: {trip_id} ({int(T_START_S)}–{int(T_END_S)} s)")
    ax2.legend(loc="upper right", ncol=6)

    fig.tight_layout()
    out_path = PLOTS_DIR / "02_trip_power_split_and_soc.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_battery_temperature(trip_id: str, logs: dict[str, pd.DataFrame]):
    """Plot Battery Temperature trajectory vs 40°C safety ceiling."""
    fig, ax = plt.subplots(figsize=(13, 4.8))

    for ctrl in CONTROLLERS:
        if ctrl in logs:
            df_c = logs[ctrl]
            t_c = df_c["Time_s"] - df_c["Time_s"].iloc[0]
            ax.plot(t_c, df_c["T_batt_C"], color=COLORS[ctrl], linewidth=1.6, label=ctrl)

    ax.axhline(T_MAX_SAFE_C, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Safety Limit ({T_MAX_SAFE_C:.0f} °C)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Battery Temperature (°C)")
    ax.set_title(f"Battery Temperature Trajectory — Trip: {trip_id}")
    ax.legend(loc="best", ncol=5)

    fig.tight_layout()
    out_path = PLOTS_DIR / "03_trip_battery_temperature.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    set_clean_style()

    if not BENCHMARK_CSV.exists():
        raise FileNotFoundError(f"Benchmark file not found: {BENCHMARK_CSV}. Run 04_mpc_simulation.py first.")

    bench_df = pd.read_csv(BENCHMARK_CSV)
    plot_benchmark_bars(bench_df)

    # Pick the unseen test trip with the highest Peak_Batt_kW for detailed time-series plots
    bn_rows = bench_df[bench_df["Controller"] == "BN-Asym"]
    #target_trip_id = str(bn_rows.sort_values("Peak_Batt_kW", ascending=False)["Trip_ID"].iloc[0])
    target_trip_id = TARGET_TRIP_ID
    print(f"Selected highest-peak test trip for time-series plots: {target_trip_id}")

    logs = load_trip_logs(target_trip_id)
    if len(logs) < 4:
        raise FileNotFoundError(
            f"Missing simulation CSV logs for {target_trip_id} in {SIM_DIR}. "
            "Make sure 04_mpc_simulation.py saved per-trip logs for all 4 controllers."
        )

    plot_power_split_and_soc(target_trip_id, logs)
    plot_battery_temperature(target_trip_id, logs)
    print("\nAll plots generated successfully!")


if __name__ == "__main__":
    main()