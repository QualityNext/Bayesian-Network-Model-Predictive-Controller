# Probabilistic BN-MPC for an EV Hybrid Energy Storage System (HESS)

A data-driven **Bayesian Network Model Predictive Controller (BN-MPC)** designed to coordinate a lithium-ion battery pack and a supercapacitor (SC) in an electric vehicle. By forecasting short-term power demand probabilistically over a 5-second look-ahead horizon, the controller shaves extreme acceleration peaks, reduces RMS battery stress, and preserves supercapacitor headroom during mild cruising.

---

## Executive Summary

Evaluated across **36 unseen real-world test trips** (`35,029` 1 Hz samples), the final **Asymmetric BN-MPC (`BN-Asym`)** with a deadband cost function achieved:

- **11.62% reduction in Avg Peak Battery Power** vs. Rule-Based baseline (`229.60 kW` $\rightarrow$ `202.93 kW`)
- **7.07% reduction in Avg Peak Battery Power** vs. Deterministic MPC (`218.36 kW` $\rightarrow$ `202.93 kW`)
- **7.67% reduction in Avg RMS Battery Power** vs. Rule-Based baseline (`32.02 kW` $\rightarrow$ `29.56 kW`)
- **19.9% reduction in 1-step Expected RMSE** via Asymmetric Lookup (`31.46 kW` $\rightarrow$ `25.20 kW`)

---

## System Specifications & Dataset Overview

### Dataset & Pipeline Note
- **Data Cleaning & Segmentation:** Raw MATLAB v7.3 (HDF5) telemetry (`01_mat_to_csv_conversion.py`) was aligned to `1 Hz` and segmented into individual driving trips using idle-current gap detection (`02_eda_and_trip_segmentation.py`). *Detailed data cleaning steps are documented separately and omitted here.*
- **Clean Dataset Split:** **188 valid driving trips** across folders `[2, 4, 6, 8, 10, 12, 14]`:
  - **Train (Folders 8, 10, 12, 14):** `152` trips (`183,792` lagged 1 Hz transition samples)
  - **Test (Folders 2, 4, 6):** `36` unseen trips (`35,029` 1 Hz samples)

### Hybrid Energy Storage System (HESS) Parameters

| Component | Parameter | Value |
| :--- | :--- | :--- |
| **Battery Pack** | Nominal Capacity (estimated) | `~94.4 kWh` |
| **Battery Thermal** | Soft Safety Ceiling ($T_{\max,\text{safe}}$) | `40.0 °C` |
| **Supercapacitor (SC)** | Usable Energy Capacity | `350 Wh` |
| **Supercapacitor (SC)** | Max Charge / Discharge Power | `±80.0 kW` |
| **Supercapacitor (SC)** | SoC Operating Bounds / Init | `[0.20, 0.90]` / `0.55` |
| **MPC Controller** | Simulation Step ($\Delta t$) / Horizon ($N$) | `1.0 s` / `5 s` |
| **Scenario Tree** | Max Best-First Nodes (`heapq`) | `50` nodes |

### Fitted Lumped Thermal Model (`thermal_params.json`)
A 1-step lumped thermal model updates battery temperature at every simulation second:

$$T_{k+1} = T_k + \left( a \cdot I_{\text{batt}}^2 - b \cdot (T_k - T_{\text{amb}}) \right) \Delta t$$

| Parameter | Fitted Value | Notes |
| :--- | :--- | :--- |
| `heating_ratio_c_per_s_a2` ($a$) | `5.11e-8 °C/(s·A²)` | Joule heating coefficient |
| `cooling_ratio_per_s` ($b$) | `1.51e-5 s⁻¹` | Passive cooling ratio |
| `t_ambient_c` ($T_{\text{amb}}$) | `29.96 °C` | Estimated ambient reference |
| `thermal_time_constant_s` ($\tau$) | `66,108.84 s` (~18.4 hr) | Slow bulk pack thermal response |
| `fit_r2_60s` | `0.0994` | Fitted across `1,295` 60-second windows |

---

## Methodology & Key Innovations

### 1. Four-Controller Suite
1. **`RB` (Rule-Based Baseline):** Reactive controller that absorbs peaks above `+25 kW` and captures regen below `-10 kW`.
2. **`Det-MPC` (Deterministic MPC):** Assumes constant power persistence across the 5-second horizon ($P_{t+k} = P_t$).
3. **`BN-Coarse`:** Discrete Bayesian Network using 6 coarse power bins (`POWER_BINS`) $\times$ 4 SoC bins (`144` parent states; `133` observed in training).
4. **`BN-Asym` (Asymmetric Lookup BN-MPC):** Uses coarse parent states for data density stability and fine quantile sub-bins for sharper output precision.

### 2. Asymmetric Lookup (`03_bayesian_network.py`)
Expanding *parent* keys with fine bins causes severe 3D joint-density sparsity. To resolve this tradeoff without losing statistical reliability:
- **Coarse Parents:** Keep `(P_t_1, P_t, SoC_bin)` at `6 × 6 × 4 = 144` states.
- **Two-Sided Density Check:**
  - *Output Side:* Split only dense coarse bins (`MIN_COARSE_FOR_SPLIT = 3000`) into `3` quantile sub-bins (`18` total fine output states).
  - *Parent Side:* Emit fine sub-bin distributions only for parent keys with `>= 100` training rows (`75` fine-output parents, `58` coarse-fallback parents).

**1-Step Prediction Accuracy on Unseen Test Set (`35,029` samples):**

| Predictor | 1-Step Expected RMSE (kW) |
| :--- | :---: |
| **Coarse BN (`BN-Coarse`)** | `31.46 kW` |
| **Asymmetric BN (`BN-Asym`)** | **`25.20 kW`** (`-19.9%` vs. Coarse) |
| **Persistence Baseline** | `24.81 kW` |

### 3. Deadband Cost Function (`04_mpc_simulation.py`)
A uniform quadratic battery penalty ($W_{\text{BATT}} \cdot P_{\text{batt}}^2$) with a soft SoC weight ($W_{\text{SC\_SOC}} = 2.0$) caused the MPC to over-react to mild cruising ripples, draining the SC down to `0.20` before major spikes arrived. Setting the base weight to zero inside `[-10, +25] kW` and increasing the SoC anchor resolved this:

$$\text{Cost}_k = W_{\text{BATT\_BASE}} \cdot P_{\text{batt}}^2 + W_{\text{BATT\_EXCESS}} \cdot \left(\max(0, P_{\text{batt}} - 25) + \max(0, -P_{\text{batt}} - 10)\right)^2 + W_{\text{SC\_SOC}} \cdot (\text{SoC}_k - 0.55)^2$$

- **`W_BATT_BASE = 0.0`:** Zero penalty inside `[-10, +25] kW`, allowing the battery to handle mild cruising.
- **`W_BATT_EXCESS = 1.0`:** Heavy quadratic penalty exclusively on power surges outside the deadband.
- **`W_SC_SOC = 200.0`:** Strong enough to hold SC reserve near `0.55` during low-demand intervals.

---

## Results & Benchmark Analysis

### Aggregate Performance (36 Unseen Test Trips)

![Unseen Test Trips Benchmark](05_results/plots/01_benchmark_comparison.png)

| Controller | Avg Peak Batt (kW) | Avg RMS Batt (kW) | Avg Peak Temp (°C) | Peak vs. RB | RMS vs. RB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`RB`** | `229.596` | `32.018` | `18.786` | — | — |
| **`Det-MPC`** | `218.357` | `31.073` | `18.756` | `-4.89%` | `-2.95%` |
| **`BN-Coarse`** | `203.389` | **`29.533`** | **`18.732`** | `-11.41%` | **`-7.76%`** |
| **`BN-Asym`** | **`202.928`** | `29.563` | **`18.732`** | **`-11.62%`** | `-7.67%` |

Both Bayesian Network controllers outperform `RB` and `Det-MPC` on every metric. `BN-Asym` achieves the lowest average peak battery power (`202.93 kW`), while `BN-Coarse` is virtually tied on RMS (`29.53 kW` vs. `29.56 kW`).

---

### Case Study: Trip `f4_t010` (`2000–4000 s` Active Window)

Because the first `~1800 s` of Trip `f4_t010` were largely flat/idle, the time-series analysis focuses on the dynamic **`2000–4000 s`** window containing repeated high-power acceleration surges and regenerative braking events.

![Power Split and SC SoC for Trip f4_t010 (2000-4000 s)](05_results/plots/02_trip_power_split_and_soc.png)

- **`2250–2450 s` (Repeated Spikes & Regen):** `BN-Asym` repeatedly discharges to shave acceleration spikes and recovers cleanly up to the `0.90` SC ceiling during braking, whereas `RB` lingers on the `0.20` empty floor.
- **`2500–3000 s` (Mild Cruising):** Thanks to the `[-10, +25] kW` deadband, `BN-Asym` holds `SC_SoC` steady near `0.55–0.60`, while `RB` drifts down to `0.23–0.36`.
- **`3020–3450 s` (Heavy Load Cluster):** During the ~`340 kW` surge around `3350 s`, `BN-Asym` deploys its full `+80 kW` SC headroom and immediately recharges back to `~0.88` around `3560 s` upon deceleration.

### Thermal Trajectory (`f4_t010`)

![Battery Temperature Trajectory for Trip f4_t010](05_results/plots/03_trip_battery_temperature.png)

All four controllers remain safely below `20 °C`—far under the `40 °C` soft safety ceiling. Because the thermal penalty weight (`W_THERMAL = 200.0`) never needed to trigger, the observed improvements are driven by **peak shaving and proactive SC SoC management**, not active thermal throttling.

---

## Key Takeaways & Limitations

1. **Forecasting RMSE Alone $\neq$ Control Performance:** Lowering 1-step RMSE (`31.46` $\rightarrow$ `25.20 kW`) did not automatically improve closed-loop MPC performance until the deadband cost function was properly scaled (`W_BATT_BASE = 0.0`, `W_SC_SOC = 200.0`).
2. **Low Thermal Fit ($R^2 \approx 0.10$):** The lumped thermal model captures a slow bulk heating trend ($\tau \approx 18.4$ hr). High-ambient-temperature stress testing (`35–45 °C`) is required to evaluate active thermal penalty triggering.
3. **Coarse vs. Asymmetric Parity:** While `BN-Asym` substantially improved 1-step forecasting accuracy and edged out `BN-Coarse` on peak power (`202.93` vs. `203.39 kW`), both BN formulations performed nearly identically in closed-loop RMS power across the 36 test trips.

---

## Project Structure

```text
BN_MPC_EV_Project/
├── 03_notebooks/
│   ├── 01_mat_to_csv_conversion.py      # MATLAB v7.3 (HDF5) -> 1 Hz CSV
│   ├── 02_eda_and_trip_segmentation.py  # Idle-gap trip segmentation
│   ├── 03_bayesian_network.py           # Coarse BN + Asymmetric Lookup
│   ├── 04_mpc_simulation.py             # 4-controller benchmark & deadband MPC
│   └── 05_benchmarking_and_plots.py     # Aggregate & zoomed f4_t010 plots
├── 04_models/
│   └── bn_power_predictor.pkl           # Saved coarse & asymmetric BN tables
└── 05_results/
    ├── metrics/
    │   ├── thermal_params.json
    │   ├── clean_trip_summary.csv
    │   └── controller_benchmark_summary.csv
    └── plots/
        ├── 01_benchmark_comparison.png
        ├── 02_trip_power_split_and_soc.png
        └── 03_trip_battery_temperature.png
```