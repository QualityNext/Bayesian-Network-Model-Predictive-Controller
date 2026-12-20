import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRIPS_DIR = PROJECT_ROOT / "02_processed_data" / "segmented_trips"
METRICS_DIR = PROJECT_ROOT / "05_results" / "metrics"
MODELS_DIR = PROJECT_ROOT / "04_models"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TRIP_SUMMARY_CSV = METRICS_DIR / "trip_summary.csv"
CLEAN_SUMMARY_CSV = METRICS_DIR / "clean_trip_summary.csv"
MODEL_OUT_PKL = MODELS_DIR / "bn_power_predictor.pkl"

# ---------------------------------------------------------------------------
# Discretization Bins (6 Power bins, 4 SoC bins, 4 Temp bins)
# ---------------------------------------------------------------------------
POWER_BINS = [-np.inf, -30.0, -2.0, 2.0, 25.0, 75.0, np.inf]
POWER_LABELS = [0, 1, 2, 3, 4, 5]  # Heavy_Regen .. Peak_Accel

SOC_BINS = [-np.inf, 25.0, 50.0, 75.0, np.inf]
SOC_LABELS = [0, 1, 2, 3]
TEMP_BINS = [-np.inf, 15.0, 25.0, 35.0, np.inf]
TEMP_LABELS = [0, 1, 2, 3]

# ---------------------------------------------------------------------------
# Asymmetric Lookup Settings (Coarse Parents -> Fine Outputs)
# ---------------------------------------------------------------------------
N_SUB_BINS = 3                # Split each dense coarse bin into 3 quantile sub-bins
MIN_COARSE_FOR_SPLIT = 3000   # Right-side 1D density check: min rows to split a coarse bin
MIN_PARENT_ROWS = 100         # Left-side 3D joint density check: min rows for fine outputs
ASYM_ALPHA = 0.5              # Light Laplace smoothing for asymmetric lookup


def filter_clean_trips(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Remove charging sessions and multi-day/frozen stretches."""
    mask = (
        (summary_df["Duration_min"] <= 240.0)
        & (summary_df["Regen_Ratio"] < 0.60)
        & (summary_df["Power_Mean_kW"] > 0.1)
        & (summary_df["SoC_End_pct"] < summary_df["SoC_Start_pct"])
    )
    return summary_df.loc[mask].copy().reset_index(drop=True)


def build_transition_table(trips_df: pd.DataFrame) -> pd.DataFrame:
    """Build 1-step lagged transition rows from individual trip CSVs."""
    frames = []
    for trip_id in trips_df["Trip_ID"]:
        trip_path = TRIPS_DIR / f"{trip_id}.csv"
        if not trip_path.exists():
            continue
        df = pd.read_csv(trip_path)
        if len(df) < 3:
            continue

        out = pd.DataFrame({
            "P_t_1_kw": df["Power_kW"].shift(1),
            "P_t_kw": df["Power_kW"],
            "P_next_kw": df["Power_kW"].shift(-1),
            "SoC_pct": df["SoC_pct"],
            "Temp_C": df["Temp_C"],
        }).dropna()

        out["P_t_1"] = pd.cut(out["P_t_1_kw"], bins=POWER_BINS, labels=POWER_LABELS).astype(int)
        out["P_t"] = pd.cut(out["P_t_kw"], bins=POWER_BINS, labels=POWER_LABELS).astype(int)
        out["P_next"] = pd.cut(out["P_next_kw"], bins=POWER_BINS, labels=POWER_LABELS).astype(int)
        out["SoC_bin"] = pd.cut(out["SoC_pct"], bins=SOC_BINS, labels=SOC_LABELS).astype(int)
        out["Temp_bin"] = pd.cut(out["Temp_C"], bins=TEMP_BINS, labels=TEMP_LABELS).astype(int)
        frames.append(out)

    return pd.concat(frames, ignore_index=True)


def build_asymmetric_bn_lookup(
    train_df: pd.DataFrame,
    state_to_kw: dict,
    n_sub_bins: int = N_SUB_BINS,
    min_coarse_for_split: int = MIN_COARSE_FOR_SPLIT,
    min_parent_rows: int = MIN_PARENT_ROWS,
    alpha: float = ASYM_ALPHA,
) -> dict:
    """
    Build Asymmetric Lookup:
      - Coarse parent keys: (P_t_1, P_t, SoC_bin) -> 144 states max.
      - Fine output states: quantile sub-bins inside dense coarse bins,
        used only for parent keys with >= min_parent_rows training samples.
    """
    df = train_df.copy()

    # Step 1: Right-side density check (split only dense coarse bins)
    fine_to_kw = {}
    fine_to_coarse = {}
    bin_edges_fine = {}
    df["P_next_fine"] = df["P_next"].astype(str)

    for b in POWER_LABELS:
        mask = df["P_next"] == b
        vals = df.loc[mask, "P_next_kw"].dropna()

        if len(vals) >= min_coarse_for_split:
            edges = np.unique(np.quantile(vals, np.linspace(0, 1, n_sub_bins + 1)))
            if len(edges) > 2:
                bin_edges_fine[b] = edges
                labels = [f"{b}_{chr(97 + i)}" for i in range(len(edges) - 1)]  # e.g., 3_a, 3_b, 3_c
                sub_assign = pd.cut(
                    df.loc[mask, "P_next_kw"],
                    bins=edges,
                    labels=labels,
                    include_lowest=True,
                ).astype(str)
                df.loc[mask, "P_next_fine"] = sub_assign

                for lbl in labels:
                    sub_vals = df.loc[df["P_next_fine"] == lbl, "P_next_kw"]
                    fine_to_kw[lbl] = float(sub_vals.mean())
                    fine_to_coarse[lbl] = int(b)
                continue

        # Coarse fallback when bin is not dense enough to split
        lbl = str(b)
        fine_to_kw[lbl] = float(state_to_kw[b])
        fine_to_coarse[lbl] = int(b)

    all_fine_states = sorted(fine_to_kw.keys())
    all_coarse_states = [str(b) for b in POWER_LABELS]

    # Step 2: Left-side density check (build conditional distributions per parent key)
    bn_asym_probs = {}
    bn_asym_kw_lookup = {}
    stats = {"fine_parents": 0, "coarse_parents": 0}

    for key, grp in df.groupby(["P_t_1", "P_t", "SoC_bin"]):
        key = (int(key[0]), int(key[1]), int(key[2]))
        n_rows = len(grp)

        if n_rows >= min_parent_rows:
            # Dense parent -> emit distribution over fine sub-bins
            counts = grp["P_next_fine"].value_counts()
            total = n_rows + alpha * len(all_fine_states)
            dist = []
            for f_state in all_fine_states:
                p = (counts.get(f_state, 0) + alpha) / total
                if p > 1e-4:
                    dist.append((f_state, float(p)))
            stats["fine_parents"] += 1
        else:
            # Sparse parent -> fall back to coarse bins for stability
            counts = grp["P_next"].value_counts()
            total = n_rows + alpha * len(all_coarse_states)
            dist = []
            for b in POWER_LABELS:
                p = (counts.get(b, 0) + alpha) / total
                if p > 1e-4:
                    dist.append((str(b), float(p)))
            stats["coarse_parents"] += 1

        # Renormalize and sort descending by probability
        s = sum(p for _, p in dist)
        dist = sorted([(st, p / s) for st, p in dist], key=lambda item: item[1], reverse=True)
        bn_asym_probs[key] = dist

        if n_rows >= min_parent_rows:
            bn_asym_kw_lookup[key] = float(sum(p * fine_to_kw[st] for st, p in dist))
        else:
            bn_asym_kw_lookup[key] = float(sum(p * state_to_kw[int(st)] for st, p in dist))

    print(
        f"Asymmetric BN -> Parent states: {len(bn_asym_probs)} | "
        f"Fine-output parents: {stats['fine_parents']} | "
        f"Coarse-fallback parents: {stats['coarse_parents']} | "
        f"Total fine states: {len(all_fine_states)}"
    )

    return {
        "bn_asym_probs": bn_asym_probs,
        "bn_asym_kw_lookup": bn_asym_kw_lookup,
        "fine_to_kw": fine_to_kw,
        "fine_to_coarse": fine_to_coarse,
        "bin_edges_fine": bin_edges_fine,
    }


def main():
    summary_df = pd.read_csv(TRIP_SUMMARY_CSV)
    clean_df = filter_clean_trips(summary_df)
    clean_df.to_csv(CLEAN_SUMMARY_CSV, index=False)

    train_trips = clean_df[clean_df["Split"] == "train"]
    test_trips = clean_df[clean_df["Split"] == "test"]

    train_df = build_transition_table(train_trips)
    test_df = build_transition_table(test_trips)

    print(f"Clean trips  -> Train: {len(train_trips)} | Test: {len(test_trips)}")
    print(f"Samples      -> Train: {len(train_df):,} | Test: {len(test_df):,}")

    # Representative power (kW) for each coarse discrete bin (from training data)
    state_to_kw = (
        train_df.groupby("P_t")["P_t_kw"]
        .mean()
        .reindex(POWER_LABELS, fill_value=0.0)
        .to_dict()
    )

    # -----------------------------------------------------------------------
    # 1. Train Coarse Bayesian Network: (P_t_1, P_t, SoC_bin) -> P_next
    # -----------------------------------------------------------------------
    parent_cols = ["P_t_1", "P_t", "SoC_bin"]
    bn_cols = parent_cols + ["P_next"]

    model = DiscreteBayesianNetwork([(p, "P_next") for p in parent_cols])
    cpds = BayesianEstimator(
        model,
        train_df[bn_cols],
        state_names={
            "P_t_1": POWER_LABELS,
            "P_t": POWER_LABELS,
            "SoC_bin": SOC_LABELS,
            "P_next": POWER_LABELS,
        },
    ).get_parameters(
        prior_type="BDeu",
        equivalent_sample_size=5,
    )
    model.add_cpds(*cpds)
    assert model.check_model(), "Bayesian Network CPD validation failed."

    p_next_cpd = model.get_cpds("P_next")
    cpd_vals = p_next_cpd.values

    bn_prob_lookup = {}
    bn_kw_lookup = {}
    bn_full_probs = {}

    for i_p1, p1 in enumerate(POWER_LABELS):
        for i_pt, pt in enumerate(POWER_LABELS):
            for i_soc, soc in enumerate(SOC_LABELS):
                probs = cpd_vals[:, i_p1, i_pt, i_soc]
                probs = probs / probs.sum()
                key = (int(p1), int(pt), int(soc))

                best_idx = int(np.argmax(probs))
                bn_prob_lookup[key] = int(POWER_LABELS[best_idx])
                bn_kw_lookup[key] = float(
                    sum(probs[j] * state_to_kw[POWER_LABELS[j]] for j in range(len(POWER_LABELS)))
                )
                bn_full_probs[key] = sorted(
                    [(int(POWER_LABELS[j]), float(probs[j])) for j in range(len(POWER_LABELS)) if probs[j] > 1e-4],
                    key=lambda item: item[1],
                    reverse=True,
                )

    # -----------------------------------------------------------------------
    # 2. Build Asymmetric Lookup (Coarse Parents -> Fine Sub-Bin Outputs)
    # -----------------------------------------------------------------------
    asym_data = build_asymmetric_bn_lookup(train_df, state_to_kw)

    # -----------------------------------------------------------------------
    # 3. Evaluate on unseen test set with safe fallback
    # -----------------------------------------------------------------------
    test_keys = list(zip(*(test_df[c].astype(int) for c in parent_cols)))
    p_t_vals = test_df["P_t"].to_numpy(dtype=int)
    persist_kw = test_df["P_t"].map(state_to_kw).to_numpy(dtype=float)

    y_true_cls = test_df["P_next"].to_numpy(dtype=int)
    y_true_kw = test_df["P_next_kw"].to_numpy(dtype=float)

    y_pred_cls = np.array([bn_prob_lookup.get(k, int(pt)) for k, pt in zip(test_keys, p_t_vals)])
    y_pred_kw = np.array([bn_kw_lookup.get(k, float(pk)) for k, pk in zip(test_keys, persist_kw)])
    y_pred_asym_kw = np.array([
        asym_data["bn_asym_kw_lookup"].get(k, float(pk))
        for k, pk in zip(test_keys, persist_kw)
    ])

    acc = float(np.mean(y_pred_cls == y_true_cls)) * 100.0
    bn_rmse = float(np.sqrt(np.mean((y_pred_kw - y_true_kw) ** 2)))
    asym_rmse = float(np.sqrt(np.mean((y_pred_asym_kw - y_true_kw) ** 2)))
    persist_rmse = float(np.sqrt(np.mean((persist_kw - y_true_kw) ** 2)))

    print(f"Multi-class Accuracy (Coarse) : {acc:.2f}%")
    print(f"Coarse BN Expected RMSE       : {bn_rmse:.2f} kW")
    print(f"Asymmetric BN Expected RMSE   : {asym_rmse:.2f} kW")
    print(f"Persistence RMSE              : {persist_rmse:.2f} kW")

    # -----------------------------------------------------------------------
    # 4. Save combined model bundle for 04_mpc_simulation.py
    # -----------------------------------------------------------------------
    bundle = {
        "bn_prob_lookup": bn_prob_lookup,
        "bn_kw_lookup": bn_kw_lookup,
        "bn_full_probs": bn_full_probs,
        "state_to_kw": state_to_kw,
        "bn_asym_probs": asym_data["bn_asym_probs"],
        "bn_asym_kw_lookup": asym_data["bn_asym_kw_lookup"],
        "fine_to_kw": asym_data["fine_to_kw"],
        "fine_to_coarse": asym_data["fine_to_coarse"],
        "bin_edges_fine": asym_data["bin_edges_fine"],
        "POWER_BINS": POWER_BINS,
        "POWER_LABELS": POWER_LABELS,
        "SOC_BINS": SOC_BINS,
        "SOC_LABELS": SOC_LABELS,
        "TEMP_BINS": TEMP_BINS,
        "TEMP_LABELS": TEMP_LABELS,
    }
    with open(MODEL_OUT_PKL, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Saved BN predictor bundle to: {MODEL_OUT_PKL}")


if __name__ == "__main__":
    main()