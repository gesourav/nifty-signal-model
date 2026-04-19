"""
Script 14: Layer 1 — pure binary UP/DOWN model + engineered features.

Key changes vs script 12/13:
  1. Train ONLY on TREND (UP/DOWN) days — removes noisy NO_TRADE class from loss.
  2. Gate on confidence: fire if max(P(UP), P(DOWN)) >= tau.
  3. Engineered interaction features:
       abs_m_eff         = |m_eff| — morning directional conviction
       straddle_comp     = (str_open - str_1030) / str_open — straddle compressed = trend
       iv_spot_div       = -iv_slope_morn * m_eff — IV drops while spot moves = trend confirmed
       oi_dir_confirm    = oi_imb * m_eff — OI aligned with spot direction
       pcr_dir_confirm   = -pcr_chg * m_eff — PCR confirming direction
       or_break_strength = distance beyond OR boundary normalised by OR width
       chop_score        = vwap_cross_count / (abs_m_eff + 0.1) — high = choppy
       straddle_vs_range = str_1030 / (m_range + 1) — straddle cheap relative to range?
       trend_conviction  = abs_m_eff * abs(oi_imb) — composite direction × flow

Accuracy goal: 77% on 60% coverage (75 of 125 days).
"""

from __future__ import annotations

import os
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
PANEL_PATH = os.path.join(OUT_DIR, "morning_panel.parquet")
SUM_PATH   = os.path.join(OUT_DIR, "daily_summary.parquet")
REPORT     = os.path.join(OUT_DIR, "14_layer1_binary_dir.md")

BASE_FEATURES = [
    "m_net", "m_range", "m_eff",
    "m_or_break_up", "m_or_break_dn",
    "str_open", "str_1030", "m_str_chg_pct",
    "iv_open", "iv_1030", "m_iv_chg",
    "pcr_open", "pcr_1030", "pcr_chg",
    "oi_imb", "ce_oi_d", "pe_oi_d",
    "straddle_vs_vwap_1030", "ce_vs_vwap_1030", "pe_vs_vwap_1030",
    "vwap_cross_count", "time_to_first_vwap_touch", "straddle_vwap_slope",
    "open_ce_vs_vwap_1030", "open_pe_vs_vwap_1030", "open_ce_minus_pe_vs_vwap",
    "spot_slope_morn", "spot_rv_morn", "iv_slope_morn",
    "dte",
]

ENG_FEATURES = [
    "abs_m_eff", "straddle_comp", "iv_spot_div",
    "oi_dir_confirm", "pcr_dir_confirm", "or_break_strength",
    "chop_score", "straddle_vs_range", "trend_conviction",
    # New: NO_TRADE rejection helpers
    "range_per_iv",          # m_range normalised by IV — small = truly flat
    "momentum_consistency",  # sign(spot_slope) * sign(m_net) — coherent direction?
    "abs_oi_imb",            # magnitude of OI flow regardless of direction
    "or_inside",             # spot still inside OR at 10:30 → indecisive
]

ALL_FEATURES = BASE_FEATURES + ENG_FEATURES


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # Fix time_to_first_vwap_touch: NaN means "never crossed in 75 min",
    # not "crossed at minute 0". Replace NaN with 75 (morning length).
    d["time_to_first_vwap_touch"] = d["time_to_first_vwap_touch"].fillna(75)

    d["abs_m_eff"] = d["m_eff"].abs()

    # Straddle compression: positive = straddle fell = directional
    d["straddle_comp"] = np.where(
        d["str_open"] > 0,
        (d["str_open"] - d["str_1030"]) / d["str_open"],
        0.0,
    )

    # IV-spot divergence: when IV falls as spot moves, trend is confirmed
    # m_eff > 0 (UP move) + iv_slope < 0 → -iv_slope * m_eff > 0 → positive = trend
    d["iv_spot_div"] = -(d["iv_slope_morn"].fillna(0)) * d["m_eff"]

    # OI imbalance aligned with morning direction
    d["oi_dir_confirm"] = d["oi_imb"] * d["m_eff"]

    # PCR falling on UP day, rising on DOWN day → positive = confirms direction
    d["pcr_dir_confirm"] = -(d["pcr_chg"].fillna(0)) * d["m_eff"]

    # Opening-range break strength (normalised by OR width)
    or_width = (d["or_hi"] - d["or_lo"]).clip(lower=1.0)
    d["or_break_strength"] = np.where(
        d["m_or_break_up"] == 1,
        (d["spot_1030"] - d["or_hi"]) / or_width,
        np.where(
            d["m_or_break_dn"] == 1,
            (d["or_lo"] - d["spot_1030"]) / or_width,
            0.0,
        ),
    )

    # Chop score: many VWAP crosses + weak directional move = choppy
    d["chop_score"] = d["vwap_cross_count"] / (d["abs_m_eff"] + 0.1)

    # How expensive is the straddle relative to the morning range?
    # High = straddle hasn't compressed despite a big range → uncertain
    d["straddle_vs_range"] = d["str_1030"] / (d["m_range"].clip(lower=1.0))

    # Composite conviction: strong morning direction + OI alignment
    d["trend_conviction"] = d["abs_m_eff"] * d["oi_imb"].abs()

    # ── NO_TRADE rejection helpers ────────────────────────────────────────────
    # Range normalised by IV — flat day = small even after IV adjustment
    d["range_per_iv"] = d["m_range"] / d["iv_open"].clip(lower=0.01)
    # Coherent direction: morning slope sign agrees with net move sign?
    d["momentum_consistency"] = np.sign(d["spot_slope_morn"].fillna(0)) * np.sign(d["m_net"])
    # Magnitude of OI flow regardless of direction (small = no conviction)
    d["abs_oi_imb"] = d["oi_imb"].abs()
    # Spot still inside opening range at 10:30 → no breakout yet
    d["or_inside"] = ((d["m_or_break_up"] == 0) & (d["m_or_break_dn"] == 0)).astype(int)

    return d


def build_strata(df: pd.DataFrame, daily_sum: pd.DataFrame) -> pd.Series:
    ds = daily_sum[["date", "mean_atm_iv"]].copy()
    ds["date"] = pd.to_datetime(ds["date"])
    df = df.merge(ds, on="date", how="left")
    iv_median = df["mean_atm_iv"].median()
    iv_bin = np.where(df["mean_atm_iv"] <= iv_median, "LOW_IV", "HIGH_IV")
    dte = df["dte"].values
    dte_bin = np.where(dte == 0, "D0",
              np.where(dte == 1, "D1",
              np.where(dte <= 3, "D23", "D46")))
    return pd.Series([f"{a}|{b}" for a, b in zip(iv_bin, dte_bin)], index=df.index)


def run_binary_cv(df: pd.DataFrame, features: list[str], strata: pd.Series, n_splits: int = 5):
    """
    Binary UP/DOWN classifier trained only on TREND days.
    Evaluated on all days; accuracy measured on 'fired' days (conf >= tau).
    Returns pooled (date, true_label, p_up) for threshold sweep.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Binary labels: UP=1, DOWN=0, NO_TRADE=NaN
    y_bin = df["target"].map({"UP": 1, "DOWN": 0, "NO_TRADE": np.nan})

    records = []  # (fold, true_label, p_up)
    fold_s1_acc = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(df, strata), 1):
        train_df = df.iloc[train_idx]
        test_df  = df.iloc[test_idx]
        X_train_full = train_df[features].fillna(0)
        X_test       = test_df[features].fillna(0)

        # Train only on TREND (UP/DOWN) days
        trend_mask = train_df["target"].isin(["UP", "DOWN"])
        X_tr = X_train_full[trend_mask]
        y_tr = y_bin.iloc[train_idx][trend_mask]

        n_up   = int((y_tr == 1).sum())
        n_down = int((y_tr == 0).sum())
        spw    = n_down / n_up if n_up > 0 else 1.0

        clf = XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=3,
            scale_pos_weight=spw,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )
        clf.fit(X_tr, y_tr)

        p_up = clf.predict_proba(X_test)[:, 1]
        true_labels = test_df["target"].values

        for tl, pu in zip(true_labels, p_up):
            records.append({"fold": fold, "true": tl, "p_up": pu})

    return pd.DataFrame(records)


def threshold_sweep(records: pd.DataFrame):
    rows = []
    for tau in np.arange(0.50, 0.81, 0.05):
        tau = round(tau, 2)
        fired = records[(records["p_up"] >= tau) | (records["p_up"] <= 1 - tau)].copy()
        fired["pred"] = np.where(fired["p_up"] >= tau, "UP", "DOWN")
        if len(fired) == 0:
            continue
        correct = (fired["pred"] == fired["true"]).sum()
        n = len(fired)
        cov = n / len(records)
        rows.append({
            "tau": tau,
            "n": n,
            "coverage_pct": round(cov * 100, 1),
            "acc": round(correct / n, 3),
            "n_correct": correct,
            "n_nt_fired": int((fired["true"] == "NO_TRADE").sum()),
        })
    return pd.DataFrame(rows)


def feature_importance_table(df: pd.DataFrame, features: list[str], strata: pd.Series):
    """Single re-fit on all TREND days to get importances."""
    y_bin = df["target"].map({"UP": 1, "DOWN": 0, "NO_TRADE": np.nan})
    trend_mask = df["target"].isin(["UP", "DOWN"])
    X = df.loc[trend_mask, features].fillna(0)
    y = y_bin[trend_mask]
    n_up, n_down = int((y == 1).sum()), int((y == 0).sum())
    clf = XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.7, min_child_weight=3,
        scale_pos_weight=n_down / max(n_up, 1),
        use_label_encoder=False, eval_metric="logloss",
        random_state=42, verbosity=0,
    )
    clf.fit(X, y)
    return pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)


def md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main():
    panel = pd.read_parquet(PANEL_PATH)
    panel["date"] = pd.to_datetime(panel["date"])
    daily_sum = pd.read_parquet(SUM_PATH)
    daily_sum["date"] = pd.to_datetime(daily_sum["date"])

    # Map label → 3-class target.
    # CRITICAL: only treat as UP/DOWN if the trend was visible by 10:30.
    # LATE_TREND_* (trend starts >10:30) and REVERSAL_* must be NO_TRADE
    # because no morning evidence supports a 10:30 directional call.
    def label_to_target(lab):
        if not isinstance(lab, str): return "NO_TRADE"
        # Exact-match the morning-visible trend labels only
        if lab in ("TREND_UP", "EARLY_TREND_UP"): return "UP"
        if lab in ("TREND_DOWN", "EARLY_TREND_DOWN"): return "DOWN"
        return "NO_TRADE"

    panel["target"] = panel["label"].apply(label_to_target)
    panel = add_engineered(panel)

    strata = build_strata(panel.copy(), daily_sum)
    print(f"Rows: {len(panel)}")
    print(panel["target"].value_counts().to_string())

    # ── Run 1: BASE features only ──────────────────────────────────────────────
    print("\nRunning binary CV — base features …")
    rec_base = run_binary_cv(panel, BASE_FEATURES, strata)
    sweep_base = threshold_sweep(rec_base)

    # ── Run 2: BASE + engineered features ─────────────────────────────────────
    print("Running binary CV — all features …")
    rec_all = run_binary_cv(panel, ALL_FEATURES, strata)
    sweep_all = threshold_sweep(rec_all)

    # ── Feature importance (all features) ────────────────────────────────────
    imp = feature_importance_table(panel, ALL_FEATURES, strata)

    # ── Print & write report ──────────────────────────────────────────────────
    lines = []
    lines.append("# Layer 1 v3 — Binary UP/DOWN Model (trained on TREND days only)\n")
    lines.append(f"- Total days: **{len(panel)}**")
    lines.append(f"- TREND days (train): **{panel['target'].isin(['UP','DOWN']).sum()}**")
    lines.append(f"  - UP: {(panel['target']=='UP').sum()}  DOWN: {(panel['target']=='DOWN').sum()}")
    lines.append(f"- NO_TRADE days (only in test): **{(panel['target']=='NO_TRADE').sum()}**\n")

    lines.append("## Confidence threshold sweep — BASE features (30)\n")
    lines.append(md_table(sweep_base))
    lines.append("")

    lines.append("## Confidence threshold sweep — ALL features (30 + 9 engineered)\n")
    lines.append(md_table(sweep_all))
    lines.append("")

    # Best in 55-70% coverage
    target_band = sweep_all[(sweep_all["coverage_pct"] >= 55) & (sweep_all["coverage_pct"] <= 70)]
    lines.append("## Best points in 55–70% coverage (all features)\n")
    if not target_band.empty:
        lines.append(md_table(target_band.sort_values("acc", ascending=False)))
    else:
        lines.append("_No points in this band._")
    lines.append("")

    lines.append("## Feature importance (UP/DOWN model, all features)\n")
    imp_df = imp.reset_index()
    imp_df.columns = ["feature", "importance"]
    lines.append(md_table(imp_df.head(25)))
    lines.append("")

    report = "\n".join(lines)
    with open(REPORT, "w") as f:
        f.write(report)
    print(f"\nWrote {REPORT}")

    print("\n--- BASE features sweep ---")
    print(sweep_base.to_string(index=False))
    print("\n--- ALL features sweep ---")
    print(sweep_all.to_string(index=False))
    print("\nTop features:")
    print(imp.head(15).to_string())


if __name__ == "__main__":
    main()
