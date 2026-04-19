"""
Script 23: Layer 1 — 3-class (UP/DOWN/RANGE) on morning_panel_v5 (v4 + greek
ratios and skew features).

Same XGB config as script 20. Extended feature list includes greek-ratio
features verified to have class separation in diagnostic.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
PANEL_PATH = os.path.join(OUT_DIR, "morning_panel_v5.parquet")
SUM_PATH   = os.path.join(OUT_DIR, "daily_summary.parquet")
REPORT     = os.path.join(OUT_DIR, "23_layer1_3class_greek.md")

BASE_FEATURES = [
    # ── Spot motion / direction
    "m_net", "m_range", "m_eff", "abs_m_eff",
    "spot_slope_morn", "spot_rv_morn", "spot_oscillation",
    "m_or_break_up", "m_or_break_dn", "or_inside", "or_break_strength",
    "range_0945", "range_1000", "range_1015",
    "range_grow_45_30", "range_grow_15_30", "range_growth_ratio",
    "net_0945", "net_1000", "net_1015",
    "net_monotonicity", "net_accel",
    "new_high_count", "new_low_count", "hi_lo_imb", "big_bar_count",
    # Straddle
    "str_open", "str_1030", "m_str_chg_pct", "straddle_comp",
    "straddle_vs_range", "straddle_vwap_slope", "straddle_vs_vwap_1030",
    "str_monotonicity",
    # VWAP
    "vwap_cross_count", "chop_score", "time_to_first_vwap_touch",
    "ce_vs_vwap_1030", "pe_vs_vwap_1030",
    "open_ce_vs_vwap_1030", "open_pe_vs_vwap_1030", "open_ce_minus_pe_vs_vwap",
    # IV
    "iv_open", "iv_1030", "m_iv_chg", "iv_slope_morn",
    "iv_total_drift", "iv_monotonicity", "iv_spot_div",
    "range_per_iv",
    # OI / PCR
    "oi_imb", "abs_oi_imb", "ce_oi_d", "pe_oi_d",
    "pcr_open", "pcr_1030", "pcr_chg", "pcr_total_drift", "pcr_monotonicity",
    "oi_dir_confirm", "pcr_dir_confirm",
    # Composites
    "trend_conviction",
    "dte",
    # v4 greek / skew / volume features
    "net_delta_open", "net_delta_1030", "net_delta_chg", "net_delta_slope",
    "iv_skew_open", "iv_skew_1030", "iv_skew_chg", "iv_skew_slope",
    "otm_ce_iv_1030", "otm_pe_iv_1030",
    "ce_pe_vol_ratio", "vol_imb", "ce_vol_morn", "pe_vol_morn",
    "max_pain_1030", "max_pain_dist_pct", "max_pain_drift",
    "ba_spread_ce_1030", "ba_spread_pe_1030", "ba_spread_mean_morn",
    "delta_dir_confirm", "skew_dir_confirm", "vol_dir_confirm",
]

# ── V5 new features: greek ratios & skews from chain bucket greeks ────────────
V5_FEATURES = [
    # Θ/Δ ratios (position quality for sellers)
    "atm_ce_theta_delta_1030", "atm_pe_theta_delta_1030",
    "otm1_ce_theta_delta_1030", "otm1_pe_theta_delta_1030",
    "otm2_ce_theta_delta_1030", "otm2_pe_theta_delta_1030",
    # Θ/ν ratios (theta vs vol risk)
    "atm_ce_theta_vega_1030", "atm_pe_theta_vega_1030",
    "otm1_ce_theta_vega_1030", "otm1_pe_theta_vega_1030",
    # Γ/ν
    "atm_gamma_vega_1030",
    # Directional skew
    "otm1_gamma_skew_1030", "otm2_gamma_skew_1030",
    "otm1_vega_skew_1030", "otm1_iv_skew_1030",
    # Chain regime
    "chain_gamma_total_1030", "chain_theta_total_1030", "chain_vega_total_1030",
    "chain_vega_theta_abs_ratio_1030",
    # Gamma concentration
    "gamma_conc_atm_1030", "gamma_conc_near_1030",
    # ITM vs OTM vega
    "itm_otm_vega_imb_1030",
    # Morning changes
    "chain_gamma_total_chg", "chain_vega_total_chg", "chain_theta_total_chg",
    "atm_ce_theta_delta_chg", "atm_pe_theta_delta_chg",
    "otm1_ce_theta_delta_chg", "otm1_pe_theta_delta_chg",
    "atm_ce_theta_vega_chg", "atm_pe_theta_vega_chg",
    "otm1_gamma_skew_chg", "otm2_gamma_skew_chg",
    "otm1_vega_skew_chg", "otm1_iv_skew_chg",
    "gamma_conc_atm_chg", "gamma_conc_near_chg",
    "atm_iv_expansion",
]

FEATURES = BASE_FEATURES + V5_FEATURES


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["time_to_first_vwap_touch"] = d["time_to_first_vwap_touch"].fillna(75)
    d["abs_m_eff"] = d["m_eff"].abs()
    d["straddle_comp"] = np.where(
        d["str_open"] > 0, (d["str_open"] - d["str_1030"]) / d["str_open"], 0.0)
    d["iv_spot_div"] = -(d["iv_slope_morn"].fillna(0)) * d["m_eff"]
    d["oi_dir_confirm"] = d["oi_imb"] * d["m_eff"]
    d["pcr_dir_confirm"] = -(d["pcr_chg"].fillna(0)) * d["m_eff"]
    or_width = (d["or_hi"] - d["or_lo"]).clip(lower=1.0)
    d["or_break_strength"] = np.where(
        d["m_or_break_up"] == 1, (d["spot_1030"] - d["or_hi"]) / or_width,
        np.where(d["m_or_break_dn"] == 1, (d["or_lo"] - d["spot_1030"]) / or_width, 0.0))
    d["chop_score"] = d["vwap_cross_count"] / (d["abs_m_eff"] + 0.1)
    d["straddle_vs_range"] = d["str_1030"] / d["m_range"].clip(lower=1.0)
    d["trend_conviction"] = d["abs_m_eff"] * d["oi_imb"].abs()
    d["range_per_iv"] = d["m_range"] / d["iv_open"].clip(lower=0.01)
    d["abs_oi_imb"] = d["oi_imb"].abs()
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


def main():
    panel = pd.read_parquet(PANEL_PATH)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = add_engineered(panel)

    daily_sum = pd.read_parquet(SUM_PATH)
    daily_sum["date"] = pd.to_datetime(daily_sum["date"])
    strata = build_strata(panel.copy(), daily_sum)

    # Drop rows missing greek features (shouldn't happen but safety)
    missing = [c for c in FEATURES if c not in panel.columns]
    if missing:
        print(f"WARN missing cols: {missing}")
        feats = [c for c in FEATURES if c in panel.columns]
    else:
        feats = FEATURES

    print(f"Rows: {len(panel)}")
    print(panel["target_pnl"].value_counts().to_string())
    print(f"Features: {len(feats)} (base {len(BASE_FEATURES)} + v5 {len(V5_FEATURES)})")

    label_map = {"DOWN": 0, "RANGE": 1, "UP": 2}
    inv_map = {v: k for k, v in label_map.items()}
    y = panel["target_pnl"].map(label_map).values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_oof = np.zeros((len(panel), 3))
    fold_metrics = []
    imp_acc = np.zeros(len(feats))

    for fold, (tr_idx, te_idx) in enumerate(skf.split(panel, strata), 1):
        X_tr = panel.iloc[tr_idx][feats].fillna(0)
        y_tr = y[tr_idx]
        X_te = panel.iloc[te_idx][feats].fillna(0)
        y_te = y[te_idx]

        cls_counts = np.bincount(y_tr, minlength=3)
        sw = np.array([len(y_tr) / (3 * cls_counts[c]) for c in y_tr])

        clf = XGBClassifier(
            n_estimators=400, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=3,
            reg_lambda=2.0, objective="multi:softprob", num_class=3,
            use_label_encoder=False, eval_metric="mlogloss",
            random_state=42, verbosity=0,
        )
        clf.fit(X_tr, y_tr, sample_weight=sw)
        proba = clf.predict_proba(X_te)
        p_oof[te_idx] = proba

        pred = np.argmax(proba, axis=1)
        fold_metrics.append({
            "fold": fold,
            "acc": round(accuracy_score(y_te, pred), 3),
            "f1_macro": round(f1_score(y_te, pred, average="macro"), 3),
            "n_test": len(te_idx),
        })
        imp_acc += clf.feature_importances_

    imp = pd.Series(imp_acc / 5, index=feats).sort_values(ascending=False)
    fold_df = pd.DataFrame(fold_metrics)
    target_arr = panel["target_pnl"].values

    print(f"\nMean acc (argmax): {fold_df['acc'].mean():.3f} ± {fold_df['acc'].std():.3f}")
    print(f"Mean macro-F1: {fold_df['f1_macro'].mean():.3f}")

    pred_labels = np.array([inv_map[i] for i in np.argmax(p_oof, axis=1)])
    cm = confusion_matrix(target_arr, pred_labels, labels=["DOWN", "RANGE", "UP"])
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in ["DOWN","RANGE","UP"]],
                         columns=[f"pred_{l}" for l in ["DOWN","RANGE","UP"]])
    print("\n--- Confusion matrix (argmax) ---")
    print(cm_df)

    rows = []
    for tau in np.arange(0.40, 0.81, 0.05):
        tau = round(tau, 2)
        max_p = p_oof.max(axis=1)
        fire = max_p >= tau
        if fire.sum() == 0:
            continue
        pred_fired = pred_labels[fire]
        true_fired = target_arr[fire]
        correct = (pred_fired == true_fired).sum()
        n = int(fire.sum())
        per_class = {}
        for cls in ["UP", "DOWN", "RANGE"]:
            mask_cls = (pred_fired == cls)
            n_cls = mask_cls.sum()
            n_cls_correct = ((pred_fired == cls) & (true_fired == cls)).sum()
            per_class[f"{cls}_n"] = int(n_cls)
            per_class[f"{cls}_acc"] = round(n_cls_correct / n_cls, 3) if n_cls > 0 else 0.0
        rows.append({
            "tau": tau, "n": n,
            "coverage_pct": round(n / len(panel) * 100, 1),
            "acc": round(correct / n, 3),
            **per_class,
        })
    sweep = pd.DataFrame(rows)

    print("\n--- Threshold sweep ---")
    print(sweep.to_string(index=False))

    print("\n--- Top 25 features ---")
    print(imp.head(25).to_string())

    # Show where greek features rank
    v5_ranks = [(f, int(list(imp.index).index(f)) + 1) for f in V5_FEATURES if f in imp.index]
    v5_ranks_df = pd.DataFrame(v5_ranks, columns=["feature","rank"]).sort_values("rank")
    print("\n--- Greek feature ranks (out of %d) ---" % len(feats))
    print(v5_ranks_df.head(20).to_string(index=False))

    # ── Write report ──────────────────────────────────────────────────────────
    lines = []
    lines.append("# Layer 1 v8 — 3-class + greek ratios (Θ/Δ, Θ/ν, γ concentration)\n")
    lines.append(f"- Total days: **{len(panel)}**")
    lines.append(f"- Counts: UP {(panel['target_pnl']=='UP').sum()}, DOWN {(panel['target_pnl']=='DOWN').sum()}, RANGE {(panel['target_pnl']=='RANGE').sum()}")
    lines.append(f"- Features: {len(feats)} (base {len(BASE_FEATURES)} + v5 {len(V5_FEATURES)})\n")
    lines.append("## Per-fold accuracy (argmax)\n")
    lines.append(fold_df.to_markdown(index=False))
    lines.append(f"\n- Mean acc: **{fold_df['acc'].mean():.3f}** ± {fold_df['acc'].std():.3f}")
    lines.append(f"- Macro-F1: **{fold_df['f1_macro'].mean():.3f}**\n")
    lines.append("## Pooled confusion matrix (argmax)\n")
    lines.append(cm_df.to_markdown())
    lines.append("")
    lines.append("## Threshold sweep\n")
    lines.append(sweep.to_markdown(index=False))
    lines.append("")
    lines.append("## Top 25 features by importance\n")
    imp_df = imp.head(25).reset_index(); imp_df.columns = ["feature", "importance"]
    lines.append(imp_df.to_markdown(index=False))
    lines.append("")
    lines.append("## Greek feature ranks\n")
    lines.append(v5_ranks_df.to_markdown(index=False))
    with open(REPORT, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote {REPORT}")


if __name__ == "__main__":
    main()
