# Probabilistic BN-MPC for an EV Hybrid Energy Storage System (HESS)

A data-driven **Bayesian Network Model Predictive Controller (`BN-MPC`)** designed to coordinate a lithium-ion battery pack and a supercapacitor (SC) bank in an electric vehicle. By forecasting short-term power demand probabilistically over a 5-second look-ahead horizon, the controller shaves extreme acceleration peaks, reduces RMS battery stress, and preserves supercapacitor headroom during mild cruising.

---

## 1. Introduction

### 1.1 The Challenge of Electric Vehicle Powertrains & Why a Supercapacitor Is Needed
In real-world driving, an electric vehicle’s power demand rarely stays smooth. During steady cruising, the vehicle needs only a modest, continuous flow of energy. However, hard accelerations, overtakes, and steep climbs trigger sudden, intense spikes in power demand, while hard braking pushes sharp surges of regenerative energy back into the powertrain.

A lithium-ion battery pack is engineered to store large amounts of energy for long driving range, making it poorly suited to repeatedly absorbing and delivering violent, short-lived bursts of power. Subjecting the battery to constant peak surges accelerates internal heating, increases stress on the cells, and shortens pack lifespan.

Pairing the battery with a **supercapacitor** in a Hybrid Energy Storage System (HESS) solves this problem. The interaction between the two works much like an **engine and a flywheel**:
* **The battery acts like the engine:** It provides steady, sustained output over the entire trip.
* **The supercapacitor acts like the flywheel:** It sits alongside the battery to smooth out the ride—absorbing sudden braking energy and immediately releasing short bursts of power whenever demand surges.

**When does this actually pay off?** From a cost perspective, a supercapacitor is not worth the extra upfront investment for light-duty passenger EVs with gentle highway driving, where a standalone battery is cheaper over the vehicle’s life. However, in **high-utilization, stop-and-go commercial EV fleets** operating in hot urban conditions, the business case flips decisively: shaving peak current spikes can avoid a costly mid-life battery replacement and capture more regenerative braking energy, generating an estimated **₹5.6–9.0 lakh in net savings per vehicle over an 8-year lifecycle**—even after accounting for the added hardware, potential supercapacitor replacements, and second-life salvage value.

### 1.2 Why a Supercapacitor Operates in a Tight Window
Unlike a battery, a supercapacitor stores energy electrically rather than chemically. This lets it respond almost instantaneously and endure hundreds of thousands of charge-discharge cycles, but it also comes with two practical limitations:
* **Short-duration delivery:** A supercapacitor holds very little total energy compared to the main battery. At high power, it can only support the vehicle for a brief burst before running empty, so its energy must be saved for the moments that actually matter.
* **The 20%–90% operating range:** To protect the hardware and keep energy transfer efficient, the supercapacitor is restricted to a middle operating window. It stops charging near **90% capacity** to leave safety headroom against voltage spikes during sudden braking, and stops discharging near **20% capacity** because its voltage drops too low below that point to deliver high power efficiently.

### 1.3 Why Model Predictive Control (MPC) Matters
Simply adding a supercapacitor to a vehicle is not enough—a controller must decide, moment by moment, how to split power demand between the battery and the supercapacitor.

Conventional **rule-based** controllers are purely reactive: they only look at what is happening right now and discharge the supercapacitor whenever demand passes a fixed threshold. Because they cannot anticipate what comes next, they often drain the supercapacitor during mild driving and leave it empty right when a major acceleration spike arrives.

**Model Predictive Control (MPC)** shifts energy management from reactive to proactive. At each step, it looks a short distance into the future, weighs the trade-off between smoothing battery load and preserving supercapacitor reserve, and chooses the best split for the current moment. Once the vehicle moves to the next moment, it updates its view and repeats the process—constantly staying one step ahead of changing driving demands.

### 1.4 Project Contributions for Better Battery Management
Most basic predictive controllers assume future driving power will simply stay the same as it is right now. Real driving is unpredictable, so this project introduces a **data-driven, probabilistic approach** built on a Bayesian Network trained on real-world EV driving data.

To make this predictive controller genuinely effective at protecting the battery, the project delivers three key contributions:
1. **Probabilistic Short-Term Forecasting:** Instead of relying on a single flat guess about the next few seconds, the controller evaluates multiple likely driving scenarios to make more resilient power-split decisions.
2. **Smarter Prediction Resolution:** An asymmetric lookup design improves short-term forecast accuracy over a standard coarse model without suffering from missing data in rarely seen driving conditions.
3. **Reserve-Aware Control Strategy:** By pairing the predictor with a deadband cost structure that lets the battery handle mild cruising while protecting supercapacitor charge, the controller keeps energy in reserve for true power spikes.

Evaluated across unseen test trips, this framework achieves substantially lower peak and sustained battery loads than both a reactive rule-based strategy and a standard deterministic predictive controller—demonstrating a practical, economically viable pathway for extending battery life in demanding commercial EV fleets.

---

## 2. Control Design Architecture & Methodology: Building a Reliable BN-MPC

This section details the mathematical formulation, algorithmic design, and iterative engineering decisions behind the **Bayesian Network Model Predictive Controller (`BN-MPC`)**. Every component is documented from first principles—from how future driving power is forecasted under uncertainty, to how the optimization loop chooses a physically feasible power split at every 1-second step.

### 2.1 System Formulation & Physical Plant Model

At every discrete time step $t$ (sampled at $\Delta t = 1.0\text{ s}$), the total electric vehicle power demand $P_{\text{dem}}(t)$ (in $\text{kW}$) must be satisfied by the combined output of the main lithium-ion battery pack ($P_{\text{batt}}$) and the supercapacitor bank ($P_{\text{sc}}$):

$$P_{\text{dem}}(t) = P_{\text{batt}}(t) + P_{\text{sc}}(t)$$

* **Sign convention:** Positive power ($P > 0$) represents **discharging** (acceleration / propulsion), while negative power ($P < 0$) represents **charging** (regenerative braking).

#### A. Supercapacitor (SC) State-of-Charge Dynamics
With a usable energy capacity of $E_{\text{sc,cap}} = 350\text{ Wh}$ ($350 \times 3.6 = 1260\text{ kJ}$), the normalized State of Charge $\text{SoC}_{\text{sc}}(t) \in [0.20,\; 0.90]$ evolves over a 1-second step as:

$$\text{SoC}_{\text{sc}}(t+1) = \text{SoC}_{\text{sc}}(t) - \frac{P_{\text{sc}}(t)\,\Delta t}{E_{\text{sc,cap}} \cdot 3.6}$$

To prevent hardware damage and low-voltage inefficiency, the applied supercapacitor power $P_{\text{sc}}(t)$ is strictly clipped at every step by both its **converter rating** ($P_{\text{sc,max}} = \pm 80\text{ kW}$) and its **remaining energy headroom**:

$$P_{\text{sc,disch,max}}(t) = \min\!\left(80.0,\; \frac{(\text{SoC}_{\text{sc}}(t) - 0.20)\, E_{\text{sc,cap}} \cdot 3.6}{\Delta t}\right)$$

$$P_{\text{sc,chrg,max}}(t) = \min\!\left(80.0,\; \frac{(0.90 - \text{SoC}_{\text{sc}}(t))\, E_{\text{sc,cap}} \cdot 3.6}{\Delta t}\right)$$

$$-P_{\text{sc,chrg,max}}(t) \;\le\; P_{\text{sc}}(t) \;\le\; P_{\text{sc,disch,max}}(t)$$

#### B. Lumped Battery Thermal Model
To evaluate whether candidate power splits drive the battery toward unsafe temperatures, a first-order lumped thermal model updates battery temperature $T_{\text{batt}}$ (in $^\circ\text{C}$) at each step using parameters fitted from real driving telemetry (`thermal_params.json`):

$$I_{\text{batt}}(t) = \frac{P_{\text{batt}}(t) \cdot 1000}{\max(|V(t)|,\; 100.0)}$$

$$\frac{dT_{\text{batt}}}{dt} = a_{\text{heat}}\, I_{\text{batt}}^2(t) \;-\; b_{\text{cool}}\,\big(T_{\text{batt}}(t) - T_{\text{amb}}\big)$$

$$T_{\text{batt}}(t+1) = T_{\text{batt}}(t) + \frac{dT_{\text{batt}}}{dt}\,\Delta t$$

where the fitted coefficients are:
* Heating coefficient: $a_{\text{heat}} = 5.1099 \times 10^{-8}\;^\circ\text{C}/(\text{s}\cdot\text{A}^2)$
* Cooling coefficient: $b_{\text{cool}} = 1.5127 \times 10^{-5}\;\text{s}^{-1}$ (thermal time constant $\tau = 66,108.84\text{ s} \approx 18.4\text{ hours}$)
* Ambient baseline: $T_{\text{amb}} = 29.96\;^\circ\text{C}$

### 2.2 Baseline Controllers: Establishing Fair Benchmarks

To prove that probabilistic forecasting and optimization genuinely add value, two simpler baselines were implemented under the exact same physical constraints:

1. **Rule-Based (`RB`) Controller:**
   A purely reactive threshold strategy that requires zero forecasting:
   $$P_{\text{sc}}^{\text{RB}}(t) = \begin{cases} \min(P_{\text{dem}}(t) - 25.0,\; 80.0), & \text{if } P_{\text{dem}}(t) > 25.0\text{ kW and } \text{SoC}_{\text{sc}}(t) > 0.20 \\ \max(P_{\text{dem}}(t) + 10.0,\; -80.0), & \text{if } P_{\text{dem}}(t) < -10.0\text{ kW and } \text{SoC}_{\text{sc}}(t) < 0.90 \\ 0, & \text{otherwise} \end{cases}$$
   *Weakness:* It has no awareness of upcoming load transitions or SoC recovery, frequently draining the SC down to `0.20` during moderate accelerations.

2. **Deterministic MPC (`Det-MPC`):**
   Uses the exact same receding-horizon optimizer as the Bayesian Network controller, but replaces the probabilistic forecast with a **naive persistence assumption** over the 5-second horizon ($H = 5\text{ s}$):
   $$\hat{P}_{\text{dem}}(t+k \mid t) = P_{\text{dem}}(t), \qquad k = 0, 1, \dots, 4$$
   *Weakness:* Real driving changes rapidly within 5 seconds; assuming a flat power level causes the controller to either over-commit SC energy during brief ripples or fail to anticipate decay after a peak.

### 2.3 Probabilistic Forecaster: Bayesian Network & Asymmetric Lookup

To capture real-world driving stochasticity, power demand transitions are modeled as a discrete **Bayesian Network** trained on the `152` training trips using `pgmpy` with a **BDeu prior** (`equivalent_sample_size = 5`) to prevent zero-probability crashes on rare transitions.

#### A. Causal Structure & Discretization
Instead of predicting future power from current power alone (a simple 1st-order Markov chain), the network conditions on **three parent variables** to capture momentum (acceleration vs. deceleration) and battery state:

$$\big(P_{t-1},\; P_t,\; \text{SoC}_{\text{batt},t}\big) \;\longrightarrow\; P_{t+1}$$

In the baseline **Coarse BN (`BN-Coarse`)**, power is discretized into $6$ coarse bins and battery SoC into $4$ bins:
* Total theoretical parent combinations: $6 \times 6 \times 4 = 144$ states (`133` actually observed in training).

#### B. Key Design Innovation: Asymmetric Lookup (`BN-Asym`)
A naive way to improve forecast precision is to increase the number of power bins everywhere (e.g., $10 \times 10 \times 4 = 400$ parent states). However, in 3D joint probability tables, splitting parent keys causes severe **data sparsity**: most driving combinations occur only a handful of times, producing noisy transition probabilities.

To resolve this accuracy-vs-sparsity trade-off, this project introduces an **Asymmetric Lookup** design (**Coarse Parents $\rightarrow$ Fine Output Sub-bins**):

1. **Coarse Parent Keys (Preserving Data Density):** The conditioning tuple $(b_{t-1},\; b_t,\; s_t)$ stays strictly in the dense $6 \times 6 \times 4$ space.
2. **Data-Driven Output Splitting:** Inside the target column $P_{t+1}$, any coarse bin containing at least `MIN_COARSE_FOR_SPLIT = 3000` training samples is subdivided into `N_SUB_BINS = 3` quantile sub-bins (expanding the output space up to `18` fine sub-bins).
3. **Two-Sided Fallback Rule:** When generating the conditional distribution $P(P_{t+1} \mid b_{t-1}, b_t, s_t)$ for a specific parent key:
   * If the parent key has $\ge 100$ observed training rows (`MIN_PARENT_ROWS = 100`), the model emits probabilities over the **fine sub-bins** (achieved for `75` dense parent states).
   * Otherwise, it safely falls back to the **coarse bin** distribution (`58` sparse parent states).

**Forecasting Impact:** On unseen data (`35,029` samples), this asymmetric design reduced 1-step Expected RMSE from **`31.46 kW` (`BN-Coarse`) down to `25.20 kW` (`BN-Asym`)**—a **`19.9%` error reduction**, nearly matching the persistence baseline (`24.81 kW`) while retaining full multi-step probabilistic distributions.

### 2.4 Fixed-Budget Scenario Tree Expansion (`heapq`)

Evaluating *every* possible future branch across a 5-second horizon ($H = 5$) grows exponentially ($O(|S|^H)$), which would make real-time control impractical. Instead, the controller builds an **expected power trajectory** using a **fixed-budget best-first search** (`expand_bn_tree_asym`) powered by a Python min-heap (`heapq`, storing negated cumulative probabilities):

1. **Initialize:** Push the root state $(-1.0,\; k=0,\; b_{t-1},\; b_t)$ into the heap with cumulative probability $p_{\text{cum}} = 1.0$.
2. **Best-First Expansion (Budget: `MAX_TREE_NODES = 50`):**
   * Pop the node with the highest cumulative probability $p_{\text{cum}}$ from the heap.
   * Look up its conditional transition distribution $P(s_{\text{next}} \mid b_{t-1}, b_t, s_t)$ from the BN table.
   * For each child state $s_{\text{next}}$ with $p_{\text{child}} = p_{\text{cum}} \cdot P(s_{\text{next}} \mid \cdot) \ge 10^{-4}$:
     * Accumulate its probability-weighted mean power into horizon step $k$:
       $$\text{num}[k] \mathrel{+}= p_{\text{child}} \cdot \bar{P}(s_{\text{next}}), \qquad \text{den}[k] \mathrel{+}= p_{\text{child}}$$
     * If $k + 1 < H$, map the predicted fine sub-bin back to its parent coarse bin ($b_{\text{next}} = \text{fine\_to\_coarse}[s_{\text{next}}]$) and push $(-p_{\text{child}},\; k+1,\; b_t,\; b_{\text{next}})$ onto the heap.
3. **Normalize Expected Horizon:** After `50` node expansions, compute the probability-weighted expected power demand for each look-ahead second:
   $$\hat{P}_{\text{dem}}(t+k \mid t) = \frac{\text{num}[k]}{\text{den}[k]}, \qquad \text{with } \hat{P}_{\text{dem}}(t \mid t) = P_{\text{dem}}(t)$$

This recursive **fine-to-coarse projection** allows `BN-Asym` to compute tight expected kW values at every branch while keeping heap keys anchored in the dense coarse lookup table.

### 2.5 Receding-Horizon Optimization & Cost Function Redesign

At each 1-second step, `solve_mpc_step(...)` solves the finite-horizon optimal control problem over a discrete candidate grid of $17$ supercapacitor commands:

$$P_{\text{sc,cmd}} \in \{-80,\; -70,\; \dots,\; 0,\; \dots,\; +70,\; +80\}\text{ kW}$$

Evaluating an explicit bounded grid guarantees deterministic runtime and avoids numerical convergence failures common in nonlinear solvers.

#### A. Why the Initial Quadratic Cost Function Failed
The initial design penalized battery power uniformly across all load levels:

$$J_{\text{initial}} = \sum_{k=0}^{H-1} \Big[ W_{\text{batt}}\, P_{\text{batt}}^2(k) \;+\; W_{\text{soc}}\, \big(\text{SoC}_{\text{sc}}(k) - 0.55\big)^2 \;+\; W_{\text{therm}}\, \max\!\big(0,\; T_{\text{batt}}(k) - 40.0\big)^2 \Big]$$

with $W_{\text{batt}} = 1.0$, $W_{\text{soc}} = 2.0$, and $W_{\text{therm}} = 200.0$.

This revealed a critical **control-behavior mismatch**:
* Even a mild `20 kW` cruising load produced a battery penalty of $1.0 \times 20^2 = 400$, whereas draining the supercapacitor from `0.55` down to `0.20` cost only $2.0 \times (0.35)^2 = 0.245$.
* Because the controller saw draining the SC as effectively "free," it spent SC charge early during mild driving and frequently hit the `0.20` empty floor before a `300+ kW` surge arrived—leaving `BN-Asym` with a *worse* average peak battery power (`235.63 kW`) than the reactive `RB` baseline (`229.60 kW`).

Even adding a small base term (`W_BATT_BASE = 0.05`) alongside a deadband failed for the exact same scaling reason: at `20 kW`, $0.05 \times 20^2 = 20.0$ still outweighed the `0.245` SoC penalty by over $80\times$.

#### B. Final Solution: True Deadband Cost Function
To align the optimization objective directly with **peak shaving and reserve preservation**, the battery penalty was replaced with an asymmetric **zero-penalty deadband** matching the mild-driving zone ($[-10,\; +25]\text{ kW}$):

$$e_{\text{pos}}(k) = \max\!\big(0,\; P_{\text{batt}}(k) - 25.0\big), \qquad e_{\text{neg}}(k) = \max\!\big(0,\; -P_{\text{batt}}(k) - 10.0\big)$$

$$e_{\text{excess}}(k) = e_{\text{pos}}(k) + e_{\text{neg}}(k)$$

$$J_{\text{final}} = \sum_{k=0}^{H-1} \Big[ W_{\text{base}}\, P_{\text{batt}}^2(k) \;+\; W_{\text{excess}}\, e_{\text{excess}}^2(k) \;+\; W_{\text{soc}}\, \big(\text{SoC}_{\text{sc}}(k) - 0.55\big)^2 \;+\; W_{\text{therm}}\, \max\!\big(0,\; T_{\text{batt}}(k) - 40.0\big)^2 \Big]$$

with final tuned weights:
* **$W_{\text{base}} = 0.0$:** Eliminates all penalty inside $[-10, +25]\text{ kW}$, stopping the controller from wasting SC charge on mild cruising ripples.
* **$W_{\text{excess}} = 1.0$:** Penalizes battery power quadratically *only* when demand exits the deadband.
* **$W_{\text{soc}} = 200.0$:** Provides a meaningful restoring pull back toward `0.55` whenever demand rests inside the deadband, actively rebuilding headroom for the next spike.
* **$W_{\text{therm}} = 200.0$:** Soft thermal ceiling penalty if predicted $T_{\text{batt}} > 40.0\;^\circ\text{C}$.

The optimizer selects $P_{\text{sc,cmd}}^* = \arg\min J_{\text{final}}$, applies **only the first control action** ($k = 0$) to the actual vehicle state, advances time to $t+1$, and repeats the entire cycle (receding-horizon control).

### 2.6 Summary of Core Design Choices

| Design Component | Choice Made | Why It Was Chosen |
| :--- | :--- | :--- |
| **Prediction Horizon** | $H = 5\text{ s}$ ($\Delta t = 1\text{ s}$) | Balances anticipating surges against stochastic driving decay and ~15.75 s SC full-power duration. |
| **Probabilistic Model** | BN: $(P_{t-1}, P_t, \text{SoC}_t) \rightarrow P_{t+1}$ | Captures momentum and SoC context without the complexity of deep sequence models. |
| **Discretization** | Asymmetric Lookup ($6\times 6\times 4 \rightarrow$ up to $18$ bins) | Cuts 1-step RMSE by **19.9%** (`31.46` $\rightarrow$ `25.20 kW`) without 3D parent-table sparsity. |
| **Tree Search** | Best-first `heapq`, `MAX_TREE_NODES = 50` | Keeps look-ahead runtime bounded and predictable instead of exponential. |
| **Cost Function** | `[-10, +25]` kW Deadband (`W_base=0.0`, `W_soc=200.0`) | Stops premature SC drain during mild cruising; drops `BN-Asym` peak power by **11.62%** vs. `RB`. |
| **Solver** | 17-point discrete grid (`-80` to `+80 kW`) | Guarantees feasible control inputs with zero convergence issues. |

---

## 3. Dataset & System Specifications

The control framework is trained and evaluated on real-world electric vehicle (EV) driving telemetry spanning **188 segmented driving trips** sampled at **1 Hz** ($\Delta t = 1.0\text{ s}$). Using real-world telemetry rather than synthetic driving cycles ensures the Bayesian Network and MPC are stress-tested against unpredictable stop-and-go traffic, sharp acceleration bursts, and irregular regenerative braking events.

*(Note: A dedicated deep-dive on raw signal cleaning, outlier handling, and exploratory data analysis will be documented separately; this section summarizes the data structure and core statistics used directly for modeling and benchmarking.)*

### 3.1 Data Ingestion & Trip Segmentation Pipeline

Raw telemetry files stored in MATLAB v7.3 (HDF5) format (`Raw.mat` across Drive Folders `2, 4, 6, 8, 10, 12, 14`) were converted into unified, time-aligned 1 Hz datasets through a two-stage preprocessing pipeline:

1. **Signal Alignment & Resampling (`01_mat_to_csv_conversion.py`):**
   * Extracted five core telemetry channels—**Current (`Curr_A`)**, **Voltage (`Volt_V`)**, **Battery State of Charge (`SoC_pct`)**, **Temperature (`Temp_C`)**, and **Epoch timestamp (`Epoch_s`)**—along with their respective time vectors.
   * Identified the overlapping time window across all five channels, linearly interpolated them onto a common **1 Hz grid**, and computed instantaneous electrical power and regenerative braking flags:
     $$P_{\text{dem}}(t) = \frac{V(t) \cdot I(t)}{1000}\text{ (kW)}, \qquad \text{Is\_Regen}(t) = \begin{cases} 1, & I(t) < 0 \\ 0, & \text{otherwise} \end{cases}$$

2. **Idle-Gap Removal & Trip Segmentation (`02_eda_and_trip_segmentation.py`):**
   * Continuous drive logs were split into discrete driving trips by detecting contiguous idle or interpolated stretches where $|I(t)| < 1.0\text{ A}$ for **120 seconds (2 minutes) or longer**.
   * Segments shorter than **120 seconds** or with low current variance ($\sigma_I < 5.0\text{ A}$) were filtered out.
   * Each valid trip received a unique identifier (`f{folder}_t{index}`), a relative time axis (`Trip_Time_s`), and a strict **folder-level train/test split** so the controller is never evaluated on data from the same driving session it learned from.

### 3.2 Dataset Summary & Train/Test Split

Following the exact folder assignment in `02_eda_and_trip_segmentation.py`:
* **Training Set (Folders `8, 10, 12, 14`):** `152` trips (`184,096` 1 Hz samples; `183,792` lagged transitions) used exclusively to fit the Bayesian Network and lumped thermal model.
* **Unseen Test Set (Folders `2, 4, 6`):** `36` trips (`35,029` 1 Hz samples) held out strictly for closed-loop controller benchmarking.

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Total Clean Trips** | `188` | Filtered for duration $\ge 120\text{ s}$ and $\sigma_I \ge 5.0\text{ A}$ |
| **Training Set** | `152` trips | Folders `8, 10, 12, 14` (`184,096` 1 Hz samples) |
| **Unseen Test Set** | `36` trips | Folders `2, 4, 6` (`35,029` 1 Hz samples) |
| **Sampling Frequency** | `1 Hz` ($\Delta t = 1.0\text{ s}$) | Uniformly interpolated across all 5 channels |
| **Trip Duration** | `20.19 min` mean | `14.14 min` median; `169.75 min` max |
| **Average Power Demand** | `12.38 kW` mean | Reflects mild average cruising load |
| **Peak Acceleration Power** | `165.17 kW` median | Up to **`351.68 kW`** max across the dataset |
| **Peak Regen Power** | `-102.07 kW` median | Down to **`-223.16 kW`** max braking pulse |
| **Regen Ratio** | `16.2%` mean | Up to `43.6%` of trip duration in regen |

*(The ~28$\times$ gap between average power at `12.38 kW` and peak surges up to `351.68 kW` directly motivates pairing a steady-load battery with a high-power supercapacitor and a deadband-based MPC.)*

### 3.3 HESS Hardware & Thermal Parameters

For closed-loop simulation (`04_mpc_simulation.py`), the telemetry-derived vehicle load is coupled with the following Hybrid Energy Storage System (HESS) parameters:

* **Main Battery Pack:** Estimated **`~94.4 kWh`** median capacity (inferred from `44` training trips with $>5\%$ $\Delta\text{SoC}$).
* **Supercapacitor (SC) Bank:** **`350 Wh`** usable energy capacity, **`±80 kW`** charge/discharge limit, bounded to **`SoC ∈ [0.20, 0.90]`** (initialized at **`0.55`**).
* **Thermal Dynamics (`thermal_params.json`):** Fitted across `1,295` 60-second windows:
  * Heating coefficient ($a_{\text{heat}}$): $5.11 \times 10^{-8}\;^\circ\text{C}/(\text{s}\cdot\text{A}^2)$
  * Cooling coefficient ($b_{\text{cool}}$): $1.51 \times 10^{-5}\;\text{s}^{-1}$ (thermal time constant $\tau \approx 66,109\text{ s}$, or `~18.4 hours`)
  * Ambient baseline ($T_{\text{amb}}$): `29.96 °C`
  * 60-second window fit: $R^2 = 0.0994$ (a soft safety ceiling of **`40.0 °C`** is enforced in the MPC cost function)

---

## 4. Results & Case Study Analysis

### 4.1 Aggregate Benchmark: 36 Unseen Test Trips

All four controllers—Rule-Based (`RB`), Deterministic MPC (`Det-MPC`), Coarse Bayesian Network MPC (`BN-Coarse`), and Asymmetric Bayesian Network MPC (`BN-Asym`)—were evaluated under identical physical constraints (`SC_CAP_WH = 350 Wh`, `±80 kW` converter limit, `SC_SoC ∈ [0.20, 0.90]`) across the **36 unseen test trips**.

| Controller | Avg Peak Batt (kW) | Avg RMS Batt (kW) | Avg Peak Temp (°C) | Peak vs. RB | RMS vs. RB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RB** *(Reactive Baseline)* | `229.596` | `32.018` | `18.786` | — | — |
| **Det-MPC** *(Persistence)* | `218.357` | `31.073` | `18.756` | `-4.89%` | `-2.95%` |
| **BN-Coarse** *(6-bin BN)* | `203.389` | **`29.533`** | **`18.732`** | `-11.41%` | **`-7.76%`** |
| **BN-Asym** *(Asymmetric BN)* | **`202.928`** | `29.563` | **`18.732`** | **`-11.62%`** | `-7.67%` |

#### Key Quantitative Takeaways
* **Clear Progression from Reactive to Probabilistic:** Peak battery power drops monotonically from `229.60 kW` (`RB`) $\rightarrow$ `218.36 kW` (`Det-MPC`) $\rightarrow$ `203.39 kW` (`BN-Coarse`) $\rightarrow$ **`202.93 kW` (`BN-Asym`)**.
* **Value of Stochastic Look-Ahead:** Even against the deterministic predictive baseline (`Det-MPC`), **`BN-Asym`** achieves an additional **`15.43 kW` (`-7.07%`) reduction in peak battery power** and **`1.51 kW` (`-4.86%`) reduction in RMS battery power**. This confirms that expanding a 50-node probabilistic scenario tree captures short-term driving uncertainty far better than assuming flat persistence.
* **Deadband Scaling Was the Turning Point:** Prior to introducing the zero-penalty `[-10, +25] kW` deadband (`W_BATT_BASE = 0.0`, `W_SC_SOC = 200.0`), the uniform quadratic cost caused `BN-Asym` to waste SC charge on mild cruising ripples and perform *worse* than `RB` (`235.63 kW` vs. `229.60 kW`). Once the deadband allowed the battery to carry mild loads unpenalized, `BN-Asym` immediately jumped to the lowest peak power across the entire test set.
* **`BN-Asym` vs. `BN-Coarse`:** Although the asymmetric lookup reduced 1-step Expected RMSE by `19.9%` (`31.46` $\rightarrow$ `25.20 kW`), closed-loop performance across these 36 trips is closely matched: **`BN-Asym`** achieves the lowest average peak (`202.93` vs. `203.39 kW`), while **`BN-Coarse`** is marginally lower on RMS (`29.53` vs. `29.56 kW`).

### 4.2 Case Study: Trip `f4_t010` (`2000–4000 s` Active Window)

To inspect the physical behavior behind these aggregate numbers, **Trip `f4_t010`** (from unseen Test Folder 4) is examined across its active **`2000–4000 s`** driving window—omitting the initial flat idle segment so individual acceleration spikes and supercapacitor reserve swings are clearly visible.

Walking through the three distinct regimes in the zoomed `2000–4000 s` window:
1. **Repeated Spikes & Regen Capture (`2250–2450 s`):**
   During rapid back-to-back accelerations and braking pulses, `BN-Asym` actively discharges to shave peaks and immediately captures regenerative braking back up to the **`0.90` SoC ceiling**. In contrast, the reactive `RB` baseline spends much of this stretch pinned to the **`0.20` empty floor** and only partially recovers during braking.
2. **Reserve Preservation During Mild Cruising (`2500–3000 s`):**
   This window directly demonstrates the impact of the `[-10, +25] kW` deadband. Because mild cruising costs zero battery penalty while deviations from `0.55` carry a strong restoring weight (`W_SC_SOC = 200.0`), `BN-Asym` holds `SC_SoC` steady near **`0.55–0.60`**. Meanwhile, `RB` drifts downward to **`0.23–0.36`**, leaving it poorly prepared for the heavy load cluster that follows.
3. **Heavy Load Cluster & Recovery (`3020–3600 s`):**
   As intense acceleration surges arrive—culminating in the **`~340 kW` peak near `3350 s`**—`BN-Asym` deploys its full **`+80 kW` supercapacitor rating** to cushion the battery, dipping cleanly down to the `0.20` lower bound rather than hitting it prematurely. Immediately afterward, during deceleration around `3560 s`, it recovers sharply to **`~0.88` SoC**, restoring headroom for the final segment of the trip.

### 4.3 Battery Thermal Trajectory (`f4_t010`)

Across all four controllers, battery temperature climbs only slightly from `~17.3 °C` to under `20 °C` over the full trip—remaining well below the **`40.0 °C` soft safety ceiling**. On average across all 36 unseen test trips, peak battery temperature dropped marginally from `18.786 °C` (`RB`) to **`18.732 °C`** (`BN-Coarse` and `BN-Asym`, a **`-0.054 °C`** difference).

This confirms an important diagnostic insight: **the thermal penalty term (`W_THERMAL = 200.0`) never needed to trigger in this dataset.** All observed performance gains on these trips were driven by **peak power shaving, RMS stress reduction, and proactive SC SoC reserve management**—though under hotter ambient conditions (`35–45 °C` typical of commercial fleets), the lower RMS current would directly translate into stronger thermal headroom.

---

## 5. Techno-Economic Feasibility Analysis: Battery-Only vs. HESS

### 5.1 Why This Matters Beyond the Simulation
Shaving `11.62%` off peak battery power in a Python simulation is a strong control-engineering result—but in industry, a hardware upgrade only survives if the **spreadsheet agrees with the physics**. Adding a supercapacitor bank and a bi-directional DC-DC converter costs roughly **₹6.08 lakh** upfront, which immediately raises the most practical question any fleet operator or engineering manager will ask: *is it actually worth paying for extra hardware?*

The answer is a classic engineering trade-off—and it is encouraging precisely because it is honest about **where this technology wins**:
* For a **light-duty passenger EV** cruising on highways with mild acceleration demands (`<0.9C`), a standalone 90 kWh battery is clearly more economical, saving roughly **₹5.5 lakh** over the vehicle's life. Adding a supercapacitor there is over-engineering.
* For a **high-utilization commercial EV fleet** (buses, delivery vans, or urban transit) running stop-and-go routes in `35–45 °C` Indian summers, the economics flip completely. Every hard launch and braking pulse compounds battery degradation. By absorbing those spikes with a supercapacitor managed by a predictive controller like `BN-MPC`, the fleet avoids a painful **₹12.96 lakh mid-life battery swap**, eliminates 5 days of vehicle downtime, and captures ~10% more regenerative braking energy—turning a ₹6.08 lakh upfront premium into an estimated **₹5.62 lakh to ₹9.02 lakh in net savings per vehicle over 8 years**.

Across a modest 50-vehicle commercial depot, that single architectural decision translates to roughly **₹2.8 crore to ₹4.5 crore** in lifecycle savings—proving that intelligent energy management isn't just an academic exercise, but a direct lever for making electric commercial fleets genuinely profitable.

### 5.2 System Sizing & Component Cost Assumptions
*(Note: While the telemetry-inferred battery capacity in simulation is `~94.4 kWh`, this TCO analysis models a standardized **`90 kWh`** commercial pack equivalent for clean market cost benchmarking.)*

#### A. Main Energy Storage: 90 kWh Li-Ion Battery Pack
* **OEM / Global Volume Benchmark:** `~$104–$121/kWh` (~₹9.4 lakh).
* **Commercial / Custom Pack (India Market):** `₹15,000–₹22,000/kWh`; baseline modeled at **`₹18,000/kWh` = ₹16.20 lakh**.

#### B. Peak Buffer: 80 kW Supercapacitor Bank (16-Second Pulse)
* **Delivered Pulse Energy:**
  $$80\text{ kW} \times 16\text{ s} = 1.28\text{ MJ} = 0.356\text{ kWh}$$
* **Required Nameplate Capacity** (assuming 75% Depth of Discharge from $V_{\max}$ to $0.5\,V_{\max}$):
  $$\frac{0.356\text{ kWh}}{0.75} = 0.474\text{ kWh}\;(1.71\text{ MJ})$$
* **Supercapacitor Module Cost** (`~$10,000/kWh` benchmark): **`₹4.08 lakh`** for the full `0.474 kWh` nameplate capacity (~₹4.38 lakh if derated strictly to a 20%–90% energy window).
* **Power Electronics Interface:** 80 kW bi-directional DC-DC converter and active balancing hardware = **`₹2.00 lakh`**.
* **Total Hybrid Upfront Cost Premium:** ₹4.08 lakh + ₹2.00 lakh = **`₹6.08 lakh`**.

### 5.3 Commercial Duty Cycle & Lifecycle Assumptions

To model a realistic Indian urban fleet over an **8-year horizon**:
* **Utilization:** `220 km/day × 330 operating days/year = 72,600 km/year` (**`580,800 km`** over 8 years).
* **Operating Profile:** High-frequency urban stop-and-go duty (`0–40 km/h` launches and frequent regenerative braking) in **`35–45 °C`** ambient temperatures.
* **Energy & Tariff:** `0.55 kWh/km` (`~39,930 kWh/year`) charged at a commercial depot tariff of **`₹8.50/kWh`**.
* **Battery Degradation & Replacement:**
  * *Battery-Only:* Repeated `80 kW` current spikes and thermal stress degrade the pack to `~78%` State of Health (SoH) by **Year 5** (`~350,000 km`), requiring a replacement at `₹14,400/kWh` (**`₹12.96 lakh`**) plus 5 days of vehicle downtime (**`₹0.23 lakh`** at `₹4,500/day`).
  * *Hybrid (HESS):* Peak current shaving reduces RMS battery stress, extending pack life by **`~35–40%`** so the original battery lasts the full 8 years without replacement.
* **Supercapacitor Lifespan:** Rated for `500,000–1,000,000` cycles (at `200 pulses/day × 330 days = 66,000 cycles/year`, lasting `~7.5–15 years`). Under normal thermal management and voltage derating, calendar life reaches **`10–15+ years`** (0 replacements). Under severe heat (`45–50 °C` at 100% rated voltage), life drops to **`5–6 years`**, requiring one module-only swap (**`₹3.40 lakh`**) while reusing the DC-DC converter.
* **Second-Life Salvage Credits:**
  * *Battery-Only:* `₹2.70 lakh` at Year 5 (`~15–20%` residual value) + `₹0.80 lakh` at Year 8 = **`₹3.50 lakh`**.
  * *Hybrid (HESS):* `₹1.50 lakh` for the gently aged battery at Year 8 + `₹1.20 lakh` for the retired supercapacitor bank (`25–30%` residual value for stationary power-quality duty) = **`₹2.70 lakh`**.

### 5.4 Comprehensive 8-Year Total Cost of Ownership (TCO)

| Cost / Credit Component (8-Year Horizon) | Simple Battery (90 kWh) | Hybrid (Normal Thermal Design) | Hybrid (Hot Climate / 1 SC Swap) |
| :--- | :---: | :---: | :---: |
| Initial Energy Storage & Hardware | ₹16.20 lakh | ₹22.28 lakh | ₹22.28 lakh |
| Mid-Life Battery Replacement (Year 5) | ₹12.96 lakh | ₹0.00 lakh | ₹0.00 lakh |
| Mid-Life Supercapacitor Swap (Year 5–6) | ₹0.00 lakh | ₹0.00 lakh | ₹3.40 lakh |
| Replacement Downtime Loss | ₹0.23 lakh | ₹0.00 lakh | ₹0.00 lakh |
| 8-Year Charging Electricity (~10% regen savings in HESS) | ₹27.15 lakh | ₹24.44 lakh | ₹24.44 lakh |
| **Gross 8-Year TCO** | **₹56.54 lakh** | **₹46.72 lakh** | **₹50.12 lakh** |
| *Less:* Battery Second-Life Salvage Credit | -₹3.50 lakh | -₹1.50 lakh | -₹1.50 lakh |
| *Less:* Supercapacitor Second-Life Salvage Credit | ₹0.00 lakh | -₹1.20 lakh | -₹1.20 lakh |
| **Net Adjusted 8-Year TCO** | **₹53.04 lakh** | **₹44.02 lakh** | **₹47.42 lakh** |
| **Net Advantage vs. Battery-Only** | **Baseline** | **+₹9.02 lakh Savings** | **+₹5.62 lakh Savings** |

### 5.5 Key Financial Takeaways & Upside Potential
* **Clear Breakeven at Year 5:** The HESS topology pays back its `₹6.08 lakh` hardware premium and turns net profitable by **Year 5** upon avoiding the mid-life battery replacement, aided continuously by `~8–12%` lower charging bills from improved regenerative braking capture.
* **Resilient Even in Worst-Case Heat:** Even if severe ambient heat (`45–50 °C`) forces a mid-life supercapacitor module replacement (`₹3.40 lakh`), the vehicle still finishes **`₹5.62 lakh` ahead** of a battery-only setup.
* **Additional Downsizing Upside:** On depot routes where opportunity charging is available, pairing the `80 kW` supercapacitor with a slightly smaller **`75 kWh` battery** (instead of `90 kWh`) can shave an additional **`₹2.70 lakh`** off upfront vehicle capital cost.

---

## 6. Conclusions, Limitations, and Future Work

### 6.1 Conclusions
This project demonstrates that a **Bayesian Network-based Model Predictive Controller (`BN-MPC`)**, paired with a properly scaled deadband cost function, effectively coordinates a `94.4 kWh` Li-ion battery and a `350 Wh` (`±80 kW`) supercapacitor bank across real-world driving uncertainty.

Across **36 unseen test trips**, the key takeaways are:
* **Decisive Gains Over Baselines:** **`BN-Asym`** reduced average peak battery power by **`11.62%`** (`229.60` $\rightarrow$ `202.93 kW`) and average RMS battery power by **`7.67%`** (`32.02` $\rightarrow$ `29.56 kW`) compared to the reactive Rule-Based (`RB`) baseline, while also outperforming Deterministic MPC (`Det-MPC`) by **`7.07%` on peak power** and **`4.86%` on RMS**.
* **Objective Alignment Matters More Than Raw RMSE:** Improving the Bayesian Network's 1-step Expected RMSE via the **Asymmetric Lookup** (`31.46` $\rightarrow$ `25.20 kW`, a `19.9%` drop) did not translate into better closed-loop control until the cost function incorporated a true zero-penalty **`[-10, +25] kW` deadband** (`W_BATT_BASE = 0.0`, `W_SC_SOC = 200.0`). Aligning the optimization objective with reserve preservation—as confirmed in the **`f4_t010` (`2000–4000 s`)** case study—was the decisive factor in preventing premature supercapacitor depletion.
* **Targeted Commercial Viability:** While a HESS is not cost-effective for light-duty passenger EVs with mild acceleration profiles, in **high-utilization stop-and-go commercial fleets** it avoids a mid-life battery replacement and captures additional regenerative braking, yielding an estimated **₹5.62 lakh to ₹9.02 lakh in net 8-year savings per vehicle**.

### 6.2 Limitations
* **Mild Thermal Regime & Low Model Fit:** In the telemetry data, battery temperatures stayed between `~16 °C` and `~20 °C`—far below the `40.0 °C` soft safety ceiling—so the thermal penalty term (`W_THERMAL = 200.0`) never actively triggered during benchmarking. Additionally, the fitted first-order lumped thermal model (`thermal_params.json`) exhibits a low 60-second window fit (`fit_r2_60s = 0.0994`) and a long thermal time constant (`~66,109 s`, or `~18.4 hours`), reflecting the absence of explicit active-cooling signals in the raw logs.
* **Narrow Gap Between `BN-Asym` and `BN-Coarse`:** While the asymmetric lookup substantially improved 1-step forecasting accuracy (`-19.9%` RMSE), closed-loop performance across the 36 unseen test trips remained closely matched (`202.93` vs. `203.39 kW` peak; `29.56` vs. `29.53 kW` RMS). This is largely due to the 5-second horizon smoothing out fine 1-step differences and the coarse `10 kW` supercapacitor command grid (`SC_GRID_KW`).
* **Simplified Hardware Losses:** The simulation models ideal power splitting ($P_{\text{dem}} = P_{\text{batt}} + P_{\text{sc}}$) without explicit bi-directional DC-DC converter efficiency maps, supercapacitor internal equivalent series resistance (ESR) heating, or auxiliary load variations.
* **Dataset Scope:** Preprocessing focused on trip segmentation and aligned 1 Hz telemetry; granular metrics such as pulse-duration distributions and dedicated idle-base-load modeling were excluded from this report and reserved for a separate data-analysis write-up.

### 6.3 Future Work
1. **High-Ambient Thermal Stress Testing:** Evaluate the `BN-MPC` under simulated `35–45 °C` Indian summer conditions and multi-hour depot cycles—incorporating active liquid-cooling models—to actively trigger and tune the `W_THERMAL` constraint.
2. **Finer Control Resolution & Weight Sweeps:** Perform a systematic grid sweep over the deadband boundaries (`P_DB_NEG`, `P_DB_POS`), SoC restoring weight (`W_SC_SOC`), and a finer supercapacitor command resolution (e.g., `2 kW` steps instead of `10 kW`) to unlock further peak-shaving gains from `BN-Asym`'s higher forecast accuracy.
3. **Converter & Cell-Aging Coupling:** Integrate voltage-dependent DC-DC converter efficiency curves and an explicit semi-empirical battery degradation model (e.g., Arrhenius + cycle-depth stress) directly into the MPC cost function and benchmarking metrics.
4. **Online Adaptation:** Extend the offline Bayesian Network with incremental Dirichlet/BDeu count updates so the transition probabilities adapt continuously to specific commercial fleet routes, driver habits, and seasonal traffic shifts.

---

## 7. Gaps in the Research Paper (Roadmap for Academic Publication)

While this repository documents a complete, reproducible engineering prototype, elevating this work into a peer-reviewed academic paper (e.g., IEEE Transactions or *Applied Energy*) would require addressing the following methodological and structural gaps as future work:

* **Formal Literature Review & Research Positioning:** A structured comparison against established HESS Energy Management Strategies—including Dynamic Programming (DP), Pontryagin's Minimum Principle (PMP), Markov-Chain Stochastic MPC, and Reinforcement Learning (RL)—is needed to formally position the Asymmetric Bayesian Network against the state of the art.
* **Perfect-Forecast (Oracle) Upper Bound:** Benchmarking `BN-Asym` against an Oracle MPC (which feeds the true future 5-second power demand into the exact same deadband optimizer) would quantify how close the probabilistic forecaster comes to the theoretical performance ceiling of a 5-second horizon.
* **Statistical Significance & Distributional Spread:** Current benchmark tables report mean performance across the 36 unseen test trips. Adding standard deviations (or median and IQR) alongside paired non-parametric significance tests (e.g., Wilcoxon signed-rank test) would confirm that peak-shaving gains are statistically consistent across diverse trips rather than driven by outliers.
* **Real-Time Computational Profiling:** Because the controller operates at 1 Hz ($\Delta t = 1.0\text{ s}$), reporting mean and worst-case per-step solve times (in milliseconds) for the 50-node `heapq` tree and 17-point grid search—along with target hardware specs—is necessary to validate real-time embedded feasibility.
* **Hyperparameter Sensitivity & Ablation Studies:** Systematic ablations over the prediction horizon ($H$), node budget (`MAX_TREE_NODES` at e.g. `10, 50, 150`), and deadband/SoC weights (`W_SC_SOC` at e.g. `50, 200, 500`) would rigorously defend the chosen tuning parameters.
* **Publication-Standard Framing & Citations:** Adding a standalone Abstract, Keywords, a formal Nomenclature table defining all symbols and units, exact software package versions for reproducibility, and numbered citations for the EV telemetry dataset, BDeu prior, Arrhenius supercapacitor aging, and battery cost benchmarks.

---

## 8. Project Structure

```text
BN_MPC_EV_Project/
├── 03_notebooks/
│   ├── 01_mat_to_csv_conversion.py      # MATLAB v7.3 (HDF5) -> 1 Hz CSV
│   ├── 02_eda_and_trip_segmentation.py  # Idle-gap trip segmentation (Train: 8,10,12,14 | Test: 2,4,6)
│   ├── 03_bayesian_network.py           # Coarse BN + Asymmetric Lookup
│   ├── 04_mpc_simulation.py             # 4-controller benchmark & deadband MPC
│   └── 05_benchmarking_and_plots.py     # Aggregate & zoomed f4_t010 (2000-4000 s) plots
├── 04_models/
│   └── bn_power_predictor.pkl           # Saved coarse & asymmetric BN tables
└── 05_results/
    └── metrics/
        ├── thermal_params.json
        ├── clean_trip_summary.csv
        └── controller_benchmark_summary.csv
```