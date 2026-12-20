import heapq
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRIPS_DIR = PROJECT_ROOT / "02_processed_data" / "segmented_trips"
METRICS_DIR = PROJECT_ROOT / "05_results" / "metrics"
MODELS_DIR = PROJECT_ROOT / "04_models"
SIM_OUT_DIR = PROJECT_ROOT / "05_results" / "simulations"

SIM_OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_SUMMARY_CSV = METRICS_DIR / "clean_trip_summary.csv"
MODEL_PKL = MODELS_DIR / "bn_power_predictor.pkl"
THERMAL_JSON = METRICS_DIR / "thermal_params.json"
BENCHMARK_CSV = METRICS_DIR / "controller_benchmark_summary.csv"

# ---------------------------------------------------------------------------
# Hybrid Energy Storage System (HESS) & MPC Parameters
# ---------------------------------------------------------------------------
DT = 1.0                 # 1-second simulation step
HORIZON = 5              # MPC prediction horizon (seconds)
MAX_TREE_NODES = 50      # Fixed-budget best-first BN tree expansion limit

# Supercapacitor (SC) limits
SC_CAP_WH = 350.0        # Usable SC energy capacity (Wh)
SC_P_MAX_KW = 80.0       # Max SC charge/discharge power (kW)
SC_SOC_MIN = 0.20
SC_SOC_MAX = 0.90
SC_SOC_INIT = 0.55

# Battery thermal safety target
T_MAX_SAFE_C = 40.0      # Soft safety ceiling (°C)
W_THERMAL = 200.0        # Penalty weight when predicted T_batt > T_MAX_SAFE_C
W_SC_SOC = 2.0           # Soft pull back toward 0.55

# Deadband + light base smoothing (saves SC charge during mild cruising)
# Replace lines 44-47 in 04_mpc_simulation.py:
W_SC_SOC = 200.0         # Now strong enough to hold SC near 0.55 inside deadband
P_DB_POS = 25.0          # kW: battery handles mild driving up to +25 kW
P_DB_NEG = 10.0          # kW: battery handles mild regen down to -10 kW
W_BATT_BASE = 0.0        # ZERO penalty inside deadband (stops mild-load draining)
W_BATT_EXCESS = 1.0      # Heavy penalty only outside deadband

# Grid of candidate SC power values (kW) evaluated inside MPC
SC_GRID_KW = np.linspace(-80.0, 80.0, 17)

CONTROLLERS = ["RB", "Det-MPC", "BN-Coarse", "BN-Asym"]


def discretize_value(val: float, bins: list[float]) -> int:
    """Fast equivalent of pd.cut returning 0-indexed bin ID."""
    idx = int(np.searchsorted(bins, val, side="right")) - 1
    return max(0, min(idx, len(bins) - 2))


def expand_bn_tree(
    p_t_1: int,
    p_t: int,
    soc_bin: int,
    bn_full_probs: dict,
    state_to_kw: dict,
    horizon: int = HORIZON,
    max_nodes: int = MAX_TREE_NODES,
) -> np.ndarray:
    """Original fixed-budget best-first scenario tree (6 coarse bins)."""
    heap = [(-1.0, 0, p_t_1, p_t)]
    nodes_checked = 0

    step_weighted_kw = np.zeros(horizon, dtype=float)
    step_prob_sum = np.zeros(horizon, dtype=float)
    fallback_kw = float(state_to_kw.get(p_t, 0.0))

    while heap and nodes_checked < max_nodes:
        neg_prob, step, prev_b, curr_b = heapq.heappop(heap)
        cum_prob = -neg_prob
        nodes_checked += 1

        if step >= horizon:
            continue

        key = (int(prev_b), int(curr_b), int(soc_bin))
        dist = bn_full_probs.get(key, [(int(curr_b), 1.0)])

        for next_b, trans_p in dist:
            child_prob = cum_prob * trans_p
            if child_prob < 1e-4:
                continue

            step_weighted_kw[step] += child_prob * float(state_to_kw.get(next_b, fallback_kw))
            step_prob_sum[step] += child_prob

            if step + 1 < horizon:
                heapq.heappush(heap, (-child_prob, step + 1, curr_b, next_b))

    p_horizon = np.full(horizon, fallback_kw, dtype=float)
    for k in range(horizon):
        if step_prob_sum[k] > 0:
            p_horizon[k] = step_weighted_kw[k] / step_prob_sum[k]
        elif k > 0:
            p_horizon[k] = p_horizon[k - 1]

    return p_horizon


def expand_bn_tree_asym(
    p_t_1: int,
    p_t: int,
    soc_bin: int,
    bn_asym_probs: dict,
    fine_to_kw: dict,
    fine_to_coarse: dict,
    state_to_kw: dict,
    horizon: int = HORIZON,
    max_nodes: int = MAX_TREE_NODES,
) -> np.ndarray:
    """
    Fixed-budget best-first scenario tree using Asymmetric Lookup:
      - Heap keys remain coarse integers (prev_b, curr_b).
      - Forecast kW accumulates tight fine sub-bin means (fine_to_kw).
      - Next recursion maps predicted fine sub-bin back to coarse bin (fine_to_coarse).
    """
    heap = [(-1.0, 0, p_t_1, p_t)]
    nodes_checked = 0

    step_weighted_kw = np.zeros(horizon, dtype=float)
    step_prob_sum = np.zeros(horizon, dtype=float)
    fallback_kw = float(state_to_kw.get(p_t, 0.0))

    while heap and nodes_checked < max_nodes:
        neg_prob, step, prev_b, curr_b = heapq.heappop(heap)
        cum_prob = -neg_prob
        nodes_checked += 1

        if step >= horizon:
            continue

        key = (int(prev_b), int(curr_b), int(soc_bin))
        dist = bn_asym_probs.get(key, [(str(int(curr_b)), 1.0)])

        for next_fine_state, trans_p in dist:
            child_prob = cum_prob * trans_p
            if child_prob < 1e-4:
                continue

            if next_fine_state in fine_to_kw:
                kw_val = float(fine_to_kw[next_fine_state])
            elif str(next_fine_state).isdigit():
                kw_val = float(state_to_kw.get(int(next_fine_state), fallback_kw))
            else:
                kw_val = fallback_kw

            step_weighted_kw[step] += child_prob * kw_val
            step_prob_sum[step] += child_prob

            if step + 1 < horizon:
                next_coarse = int(fine_to_coarse.get(next_fine_state, curr_b))
                heapq.heappush(heap, (-child_prob, step + 1, curr_b, next_coarse))

    p_horizon = np.full(horizon, fallback_kw, dtype=float)
    for k in range(horizon):
        if step_prob_sum[k] > 0:
            p_horizon[k] = step_weighted_kw[k] / step_prob_sum[k]
        elif k > 0:
            p_horizon[k] = p_horizon[k - 1]

    return p_horizon


def step_thermal_model(
    t_batt_c: float,
    p_batt_kw: float,
    volt_v: float,
    a_heat: float,
    b_cool: float,
    t_amb_c: float,
    dt: float = DT,
) -> float:
    """1-step lumped battery thermal update using fitted thermal_params.json."""
    safe_v = max(abs(volt_v), 100.0)
    i_batt_a = (p_batt_kw * 1000.0) / safe_v
    dT_dt = (a_heat * (i_batt_a ** 2)) - (b_cool * (t_batt_c - t_amb_c))
    return t_batt_c + dT_dt * dt


def rule_based_sc_power(p_dem_kw: float, sc_soc: float) -> float:
    """Simple Rule-Based baseline: SC absorbs peaks > 25 kW and regen < -10 kW."""
    if p_dem_kw > 25.0 and sc_soc > SC_SOC_MIN:
        return min(p_dem_kw - 25.0, SC_P_MAX_KW)
    if p_dem_kw < -10.0 and sc_soc < SC_SOC_MAX:
        return max(p_dem_kw + 10.0, -SC_P_MAX_KW)
    return 0.0


def solve_mpc_step(
    p_horizon: np.ndarray,
    sc_soc_init: float,
    t_batt_init: float,
    volt_v: float,
    thermal_params: dict,
    use_thermal_penalty: bool = True,
) -> float:
    """Fast discrete-search MPC over candidate SC power levels with P_batt deadband."""
    a_heat = thermal_params["heating_ratio_c_per_s_a2"]
    b_cool = thermal_params["cooling_ratio_per_s"]
    t_amb = thermal_params["t_ambient_c"]

    best_cost = float("inf")
    best_p_sc = 0.0

    for p_sc_cmd in SC_GRID_KW:
        sc_soc = sc_soc_init
        t_batt = t_batt_init
        cost = 0.0

        for k, p_dem in enumerate(p_horizon):
            max_disch_kw = max(0.0, (sc_soc - SC_SOC_MIN) * SC_CAP_WH * 3.6 / DT)
            max_chrg_kw = max(0.0, (SC_SOC_MAX - sc_soc) * SC_CAP_WH * 3.6 / DT)

            target_sc = p_sc_cmd if k == 0 else p_dem
            p_sc = float(np.clip(target_sc, -min(SC_P_MAX_KW, max_chrg_kw), min(SC_P_MAX_KW, max_disch_kw)))

            p_batt = p_dem - p_sc
            sc_soc -= (p_sc * DT) / (SC_CAP_WH * 3.6)
            t_batt = step_thermal_model(t_batt, p_batt, volt_v, a_heat, b_cool, t_amb, DT)

            # Deadband excess penalty + light base smoothing
            excess_pos = max(0.0, p_batt - P_DB_POS)
            excess_neg = max(0.0, -p_batt - P_DB_NEG)
            excess_kw = excess_pos + excess_neg

            cost += W_BATT_BASE * (p_batt ** 2)
            cost += W_BATT_EXCESS * (excess_kw ** 2)
            cost += W_SC_SOC * ((sc_soc - SC_SOC_INIT) ** 2)
            if use_thermal_penalty and t_batt > T_MAX_SAFE_C:
                cost += W_THERMAL * ((t_batt - T_MAX_SAFE_C) ** 2)

        if cost < best_cost:
            best_cost = cost
            best_p_sc = float(p_sc_cmd)

    return best_p_sc


def simulate_trip(
    df: pd.DataFrame,
    controller: str,
    bn_bundle: dict,
    thermal_params: dict,
    trip_id: str,
) -> dict:
    """Run one full trip simulation and save its CSV log to 05_results/simulations/."""
    p_dem_arr = df["Power_kW"].to_numpy(dtype=float)
    soc_arr = df["SoC_pct"].to_numpy(dtype=float)
    volt_arr = df["Volt_V"].to_numpy(dtype=float)
    time_arr = df["Time_s"].to_numpy(dtype=float) if "Time_s" in df.columns else np.arange(len(df), dtype=float)
    t_init = float(df["Temp_C"].iloc[0])

    power_bins = bn_bundle["POWER_BINS"]
    soc_bins = bn_bundle["SOC_BINS"]
    bn_full_probs = bn_bundle["bn_full_probs"]
    state_to_kw = bn_bundle["state_to_kw"]
    bn_asym_probs = bn_bundle["bn_asym_probs"]
    fine_to_kw = bn_bundle["fine_to_kw"]
    fine_to_coarse = bn_bundle["fine_to_coarse"]

    a_heat = thermal_params["heating_ratio_c_per_s_a2"]
    b_cool = thermal_params["cooling_ratio_per_s"]
    t_amb = thermal_params["t_ambient_c"]

    sc_soc = SC_SOC_INIT
    t_batt = t_init

    p_batt_log = np.zeros(len(df), dtype=float)
    p_sc_log = np.zeros(len(df), dtype=float)
    sc_soc_log = np.zeros(len(df), dtype=float)
    t_batt_log = np.zeros(len(df), dtype=float)

    for i in range(len(df)):
        p_dem = p_dem_arr[i]
        volt_v = volt_arr[i]

        if controller == "RB":
            p_sc = rule_based_sc_power(p_dem, sc_soc)
        elif controller == "Det-MPC":
            p_horizon = np.full(HORIZON, p_dem, dtype=float)
            p_sc = solve_mpc_step(p_horizon, sc_soc, t_batt, volt_v, thermal_params, use_thermal_penalty=False)
        elif controller == "BN-Coarse":
            p_t_1 = discretize_value(p_dem_arr[max(0, i - 1)], power_bins)
            p_t = discretize_value(p_dem, power_bins)
            soc_b = discretize_value(soc_arr[i], soc_bins)
            p_horizon = expand_bn_tree(
                p_t_1, p_t, soc_b, bn_full_probs, state_to_kw,
                horizon=HORIZON, max_nodes=MAX_TREE_NODES,
            )
            p_horizon[0] = p_dem
            p_sc = solve_mpc_step(p_horizon, sc_soc, t_batt, volt_v, thermal_params, use_thermal_penalty=True)
        else:  # BN-Asym
            p_t_1 = discretize_value(p_dem_arr[max(0, i - 1)], power_bins)
            p_t = discretize_value(p_dem, power_bins)
            soc_b = discretize_value(soc_arr[i], soc_bins)
            p_horizon = expand_bn_tree_asym(
                p_t_1, p_t, soc_b,
                bn_asym_probs, fine_to_kw, fine_to_coarse, state_to_kw,
                horizon=HORIZON, max_nodes=MAX_TREE_NODES,
            )
            p_horizon[0] = p_dem
            p_sc = solve_mpc_step(p_horizon, sc_soc, t_batt, volt_v, thermal_params, use_thermal_penalty=True)

        max_disch_kw = max(0.0, (sc_soc - SC_SOC_MIN) * SC_CAP_WH * 3.6 / DT)
        max_chrg_kw = max(0.0, (SC_SOC_MAX - sc_soc) * SC_CAP_WH * 3.6 / DT)
        p_sc = float(np.clip(p_sc, -min(SC_P_MAX_KW, max_chrg_kw), min(SC_P_MAX_KW, max_disch_kw)))

        p_batt = p_dem - p_sc
        sc_soc -= (p_sc * DT) / (SC_CAP_WH * 3.6)
        t_batt = step_thermal_model(t_batt, p_batt, volt_v, a_heat, b_cool, t_amb, DT)

        p_sc_log[i] = p_sc
        sc_soc_log[i] = sc_soc
        p_batt_log[i] = p_batt
        t_batt_log[i] = t_batt

    log_df = pd.DataFrame({
        "Time_s": time_arr,
        "P_dem_kW": p_dem_arr,
        "P_batt_kW": p_batt_log,
        "P_sc_kW": p_sc_log,
        "SC_SoC": sc_soc_log,
        "T_batt_C": t_batt_log,
    })
    log_df.to_csv(SIM_OUT_DIR / f"{trip_id}_{controller}.csv", index=False)

    return {
        "Controller": controller,
        "Peak_Batt_kW": float(np.max(np.abs(p_batt_log))),
        "RMS_Batt_kW": float(np.sqrt(np.mean(p_batt_log ** 2))),
        "Peak_Temp_C": float(np.max(t_batt_log)),
        "End_Temp_C": float(t_batt_log[-1]),
    }


def main():
    with open(MODEL_PKL, "rb") as f:
        bn_bundle = pickle.load(f)
    with open(THERMAL_JSON, "r", encoding="utf-8") as f:
        thermal_params = json.load(f)

    summary_df = pd.read_csv(CLEAN_SUMMARY_CSV)
    test_trips = summary_df[summary_df["Split"] == "test"]
    print(f"Running 4-controller benchmark ({', '.join(CONTROLLERS)}) across {len(test_trips)} unseen test trips...")

    rows = []
    for trip_id in test_trips["Trip_ID"]:
        trip_path = TRIPS_DIR / f"{trip_id}.csv"
        if not trip_path.exists():
            continue
        df = pd.read_csv(trip_path)
        if len(df) < 5:
            continue

        for ctrl in CONTROLLERS:
            res = simulate_trip(df, ctrl, bn_bundle, thermal_params, trip_id=trip_id)
            res["Trip_ID"] = trip_id
            rows.append(res)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(BENCHMARK_CSV, index=False)

    agg = (
        results_df.groupby("Controller")[["Peak_Batt_kW", "RMS_Batt_kW", "Peak_Temp_C", "End_Temp_C"]]
        .mean()
        .reindex(CONTROLLERS)
        .round(3)
    )
    print("\n=== AVERAGE BENCHMARK RESULTS (UNSEEN TEST TRIPS) ===")
    print(agg.to_string())
    print(f"\nSaved full benchmark table to: {BENCHMARK_CSV}")
    print(f"Saved per-trip simulation logs to: {SIM_OUT_DIR}")


if __name__ == "__main__":
    main()