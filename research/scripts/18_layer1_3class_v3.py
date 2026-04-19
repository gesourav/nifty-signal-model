"""
Script 18: Layer 1 — Single 3-class XGB with fixed labels + trajectory features.

Hypothesis: instead of cascading two binary models, train ONE classifier that
learns UP/DOWN/NO_TRADE jointly. The model gets to use all features for both
direction AND NO_TRADE detection, and probabilities are jointly calibrated.

Decision rule: fire if max(P(UP), P(DOWN)) >= tau AND it exceeds P(NO_TRADE).
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
PANEL_PATH = os.path.join(OUT_DIR, "morning_panel_v3.parquet")
SUM_PATH   = os.path.join(OUT_DIR, "daily_summary.parquet")
REPORT     = os.path.join(OUT_DIR, "18_layer1_3class_v3.md")

# Carefully curated feature set — both direction and chop/flat detection
FEATURES = [
    # Spot motion / direction
    "m_net", "m_range", "m_eff", "abs_m_eff",
    "spot_slope_morn", "spot_rv_morn", "spot_oscillation",
    # OR break / inside
    "m_or_break_up", "m_or_break_dn", "or_inside", "or_break_strength",
    # Multi-window snapshots
    "range_0945", "range_1000", "range_1015",
    "range_grow_45_30", "range_grow_15_30", "range_growth_ratio",
    "net_0945", "net_1000", "net_1015",
    "net_monotonicity", "net_accel",
    # Bar dynamics
    "new_high_count", "new_low_count", "hi_lo_imb", "big_bar_count",
    # Straddle
    "str_open", "str_1030", "m_str_chg_pct", "straddle_comp",
    "straddle_vs_range", "straddle_vwap_slope", "straddle_vs_vwap_1030",
    "str_monotonicity",
    # VWAP behaviour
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
    # Context
    "dte",
]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["time_to_first_vwap_touch"] = d["time_to_first_vwap_touch"].fillna(75)
    d["abs_m_eff"] = d["m_eff"].abs()
    d["straddle_comp"] = np.where(
        d["str_open"] > 0,
        (d["str_open"] - d["str_1030"]) / d["str_open"],
        0.0,
    )
    d["iv_spot_div"] = -(d["iv_slope_morn"].fillna(0)) * d["m_eff"]
    d["oi_dir_confirm"] = d["oi_imb"] * d["m_eff"]
    d["pcr_dir_confirm"] = -(d["pcr_chg"].fillna(0)) * d["m_eff"]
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
    d["chop_score"] = d["vwap_cross_count"] / (d["abs_m_eff"] + 0.1)
    d["straddle_vs_range"] = d["str_1030"] / d["m_range"].clip(lower=1.0)
    d["trend_conviction"] = d["abs_m_eff"] * d["oi_imb"].abs()
    d["range_per_iv"] = d["m_range"] / d["iv_open"].clip(lower=0.01)
    d["abs_oi_imb"] = d["oi_imb"].abs()
    d["or_inside"] = ((d["m_or_break_up"] == 0) & (d["m_or_break_dn"] == 0)).astype(int)
    return d


def label_to_target(lab):
    if not isinstance(lab, str): return "NO_TRADE"
    if lab in ("TREND_UP", "EARLY_TREND_UP"): return "UP"
    if lab in ("TREND_DOWN", "EARLY_TREND_DOWN"): return "DOWN"
    return "NO_TRADE"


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


def threshold_sweep(panel, p_up, p_down, p_nt):
    rows = []
    target = panel["target"].values
    for tau in np.arange(0.30, 0.81, 0.05):
        for require_above_nt in [True, False]:
            tau = round(tau, 2)
            p_dir_max = np.maximum(p_up, p_down)
            if require_above_nt:
                fire = (p_dir_max >= tau) & (p_dir_max > p_nt)
            else:
                fire = p_dir_max >= tau
            if fire.sum() == 0:
                continue
            pred = np.where(p_up >= p_down, "UP", "DOWN")
            correct = ((pred == target) & fire).sum()
            n = int(fire.sum())
            n_nt = int(((target == "NO_TRADE") & fire).sum())
            rows.append({
                "tau": tau,
                "above_nt": require_above_nt,
                "n": n,
                "coverage_pct": round(n / len(panel) * 100, 1),
                "acc": round(correct / n, 3),
                "n_correct": int(correct),
                "n_nt_fired": n_nt,
                "trend_dir_acc": round(correct / max(n - n_nt, 1), 3),
            })
    return pd.DataFrame(rows)


def md(df, cols=None):
    if cols is not None:
        df = df[cols]
    return df.to_markdown(index=False)


def main():
    panel = pd.read_parquet(PANEL_PATH)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = add_engineered(panel)
    panel["target"] = panel["label"].apply(label_to_target)

    daily_sum = pd.read_parquet(SUM_PATH)
    daily_sum["date"] = pd.to_datetime(daily_sum["date"])
    strata = build_strata(panel.copy(), daily_sum)

    print(f"Rows: {len(panel)}")
    print(panel["target"].value_counts().to_string())
    print(f"Features: {len(FEATURES)}")

    # 3-class XGB
    label_map = {"DOWN": 0, "NO_TRADE": 1, "UP": 2}
    y = panel["target"].map(label_map).values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_oof = np.zeros((len(panel), 3))
    fold_metrics = []
    imp_acc = np.zeros(len(FEATURES))

    for fold, (tr_idx, te_idx) in enumerate(skf.split(panel, strata), 1):
        X_tr = panel.iloc[tr_idx][FEATURES].fillna(0)
        y_tr = y[tr_idx]
        X_te = panel.iloc[te_idx][FEATURES].fillna(0)
        y_te = y[te_idx]

        # class weights to balance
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
        })
        imp_acc += clf.feature_importances_

    imp = pd.Series(imp_acc / 5, index=FEATURES).sort_values(ascending=False)
    fold_df = pd.DataFrame(fold_metrics)
    p_down, p_nt, p_up = p_oof[:, 0], p_oof[:, 1], p_oof[:, 2]

    print(f"\nMean accuracy (argmax): {fold_df['acc'].mean():.3f} ± {fold_df['acc'].std():.3f}")

    sweep = threshold_sweep(panel, p_up, p_down, p_nt)
    sweep_sorted = sweep.sort_values("acc", ascending=False)

    target_band = sweep[(sweep["coverage_pct"] >= 55) & (sweep["coverage_pct"] <= 70)]
    target_band = target_band.sort_values("acc", ascending=False)

    high_acc = sweep[sweep["acc"] >= 0.70].sort_values("coverage_pct", ascending=False)

    print("\n--- Top 10 ops by accuracy ---")
    print(sweep_sorted.head(10).to_string(index=False))
    print("\n--- 55-70% band ---")
    if not target_band.empty:
        print(target_band.head(10).to_string(index=False))
    else:
        print("(none)")
    print("\n--- All ops with acc >= 0.70 ---")
    if not high_acc.empty:
        print(high_acc.head(10).to_string(index=False))
    else:
        print("(none)")
    print("\n--- Top 15 features ---")
    print(imp.head(15).to_string())

    # Confusion of argmax
    pred_lab = np.argmax(p_oof, axis=1)
    cm = confusion_matrix(y, pred_lab, labels=[0, 1, 2])
    cm_df = pd.DataFrame(cm,
                         index=["true_DOWN", "true_NT", "true_UP"],
                         columns=["pred_DOWN", "pred_NT", "pred_UP"])

    lines = []
    lines.append("# Layer 1 v6 — 3-class XGB with trajectory features\n")
    lines.append(f"- Total days: **{len(panel)}**")
    lines.append(f"- Targets: UP {(panel['target']=='UP').sum()}  DOWN {(panel['target']=='DOWN').sum()}  NO_TRADE {(panel['target']=='NO_TRADE').sum()}")
    lines.append(f"- Features: {len(FEATURES)}\n")
    lines.append("## Per-fold accuracy (argmax)\n")
    lines.append(md(fold_df))
    lines.append(f"\n- Mean: **{fold_df['acc'].mean():.3f}** ± {fold_df['acc'].std():.3f}\n")
    lines.append("## Argmax confusion (pooled)\n")
    lines.append(cm_df.to_markdown())
    lines.append("")
    lines.append("## Top operating points by accuracy (threshold sweep)\n")
    lines.append(md(sweep_sorted.head(15)))
    lines.append("")
    lines.append("## 55–70 % coverage band\n")
    if not target_band.empty:
        lines.append(md(target_band.head(15)))
    else:
        lines.append("_None._")
    lines.append("")
    lines.append("## Operating points with accuracy ≥ 0.70\n")
    if not high_acc.empty:
        lines.append(md(high_acc.head(20)))
    else:
        lines.append("_None reach ≥ 0.70 accuracy._")
    lines.append("")
    lines.append("## Top 25 features\n")
    imp_df = imp.head(25).reset_index(); imp_df.columns = ["feature", "importance"]
    lines.append(md(imp_df))

    with open(REPORT, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote {REPORT}")


if __name__ == "__main__":
    main()
