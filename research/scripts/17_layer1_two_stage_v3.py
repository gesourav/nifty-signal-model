"""
Script 17: Layer 1 v5 — Two-stage with multi-window trajectory features.

Uses morning_panel_v3.parquet (snapshots at 09:45, 10:00, 10:15, 10:30).

Hypothesis: trajectory shape (monotonicity, range expansion, oscillation)
distinguishes TREND from CHOPPY/FLAT in a way that single 10:30 snapshots can't.

Same architecture as script 15 — two-stage XGBoost with stratified 5-fold CV.
All features verified live-safe (computed strictly from t ≤ 10:30).
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
PANEL_PATH = os.path.join(OUT_DIR, "morning_panel_v3.parquet")
SUM_PATH   = os.path.join(OUT_DIR, "daily_summary.parquet")
REPORT     = os.path.join(OUT_DIR, "17_layer1_two_stage_v3.md")

# Stage 1: NO_TRADE filter — chop/flat detection enriched with trajectory shape
STAGE1_FEATURES = [
    # Original 10:30 snapshot features
    "m_range", "m_eff", "abs_m_eff", "m_net",
    "range_per_iv",
    "m_or_break_up", "m_or_break_dn", "or_inside", "or_break_strength",
    "vwap_cross_count", "chop_score", "time_to_first_vwap_touch",
    "str_open", "str_1030", "m_str_chg_pct", "straddle_comp",
    "straddle_vs_range", "straddle_vwap_slope", "straddle_vs_vwap_1030",
    "abs_oi_imb", "oi_imb",
    "iv_open", "iv_1030", "m_iv_chg", "iv_slope_morn",
    "spot_rv_morn",
    "dte",
    # NEW v3 trajectory features
    "range_0945", "range_1000", "range_1015",
    "range_grow_45_30", "range_grow_00_30", "range_grow_15_30",
    "range_growth_ratio",
    "net_monotonicity", "net_accel",
    "spot_oscillation",
    "str_monotonicity",
    "pcr_monotonicity", "pcr_total_drift",
    "iv_monotonicity", "iv_total_drift",
    "new_high_count", "new_low_count", "hi_lo_imb",
    "big_bar_count",
]

# Stage 2: direction (UP vs DOWN)
STAGE2_FEATURES = [
    # Spot motion
    "m_net", "m_eff", "spot_slope_morn",
    "m_or_break_up", "m_or_break_dn", "or_break_strength",
    "or_inside",
    # Open-ATM divergence
    "open_ce_vs_vwap_1030", "open_pe_vs_vwap_1030", "open_ce_minus_pe_vs_vwap",
    # Moving-ATM VWAP
    "ce_vs_vwap_1030", "pe_vs_vwap_1030", "straddle_vwap_slope",
    # OI / PCR direction
    "oi_imb", "ce_oi_d", "pe_oi_d",
    "pcr_open", "pcr_1030", "pcr_chg",
    "oi_dir_confirm", "pcr_dir_confirm",
    # IV-spot divergence
    "iv_slope_morn", "iv_spot_div", "m_iv_chg",
    # Compression
    "straddle_comp", "m_str_chg_pct",
    "trend_conviction",
    "dte",
    # NEW v3 trajectory features
    "net_0945", "net_1000", "net_1015",
    "net_monotonicity", "net_accel",
    "hi_lo_imb",
    "pcr_total_drift", "pcr_monotonicity",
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


def build_xgb(spw: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=3,
        reg_lambda=2.0,
        scale_pos_weight=spw,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )


def run_two_stage_cv(panel: pd.DataFrame, strata: pd.Series, n_splits: int = 5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    target = panel["target"].values
    y_trend = (panel["target"].isin(["UP", "DOWN"])).astype(int).values
    y_up = panel["target"].map({"UP": 1, "DOWN": 0}).values

    p_trend_oof = np.full(len(panel), np.nan)
    p_up_oof    = np.full(len(panel), np.nan)
    s1_per_fold = []
    s2_per_fold = []
    s1_imp_acc = np.zeros(len(STAGE1_FEATURES))
    s2_imp_acc = np.zeros(len(STAGE2_FEATURES))

    for fold, (tr_idx, te_idx) in enumerate(skf.split(panel, strata), 1):
        # Stage 1
        X1_tr = panel.iloc[tr_idx][STAGE1_FEATURES].fillna(0)
        y1_tr = y_trend[tr_idx]
        X1_te = panel.iloc[te_idx][STAGE1_FEATURES].fillna(0)
        y1_te = y_trend[te_idx]
        n_pos, n_neg = int(y1_tr.sum()), int((y1_tr == 0).sum())
        s1 = build_xgb(spw=n_neg / max(n_pos, 1))
        s1.fit(X1_tr, y1_tr)
        p1 = s1.predict_proba(X1_te)[:, 1]
        p_trend_oof[te_idx] = p1
        s1_per_fold.append({
            "fold": fold,
            "s1_acc": round(accuracy_score(y1_te, (p1 >= 0.5).astype(int)), 3),
            "s1_f1":  round(f1_score(y1_te, (p1 >= 0.5).astype(int)), 3),
        })
        s1_imp_acc += s1.feature_importances_

        # Stage 2
        tr_trend_mask = (panel.iloc[tr_idx]["target"].isin(["UP", "DOWN"])).values
        X2_tr = panel.iloc[tr_idx][STAGE2_FEATURES].fillna(0).iloc[tr_trend_mask]
        y2_tr = y_up[tr_idx][tr_trend_mask].astype(int)
        X2_te = panel.iloc[te_idx][STAGE2_FEATURES].fillna(0)
        n_up, n_dn = int((y2_tr == 1).sum()), int((y2_tr == 0).sum())
        s2 = build_xgb(spw=n_dn / max(n_up, 1))
        s2.fit(X2_tr, y2_tr)
        p2 = s2.predict_proba(X2_te)[:, 1]
        p_up_oof[te_idx] = p2
        s2_imp_acc += s2.feature_importances_

        te_trend_mask = (panel.iloc[te_idx]["target"].isin(["UP", "DOWN"])).values
        if te_trend_mask.sum() > 0:
            y2_te = y_up[te_idx][te_trend_mask].astype(int)
            p2_te = p2[te_trend_mask]
            s2_per_fold.append({
                "fold": fold,
                "n_trend_test": int(te_trend_mask.sum()),
                "s2_acc": round(accuracy_score(y2_te, (p2_te >= 0.5).astype(int)), 3),
            })

    s1_imp = pd.Series(s1_imp_acc / n_splits, index=STAGE1_FEATURES).sort_values(ascending=False)
    s2_imp = pd.Series(s2_imp_acc / n_splits, index=STAGE2_FEATURES).sort_values(ascending=False)
    return p_trend_oof, p_up_oof, pd.DataFrame(s1_per_fold), pd.DataFrame(s2_per_fold), s1_imp, s2_imp


def threshold_grid(panel, p_trend, p_up):
    rows = []
    target = panel["target"].values
    for tau_t in np.arange(0.30, 0.81, 0.05):
        for tau_d in np.arange(0.50, 0.81, 0.05):
            tau_t, tau_d = round(tau_t, 2), round(tau_d, 2)
            fire_dir = (p_up >= tau_d) | (p_up <= 1 - tau_d)
            fire = (p_trend >= tau_t) & fire_dir
            if fire.sum() == 0:
                continue
            pred = np.where(p_up >= 0.5, "UP", "DOWN")
            correct = ((pred == target) & fire).sum()
            n = int(fire.sum())
            n_nt = int(((target == "NO_TRADE") & fire).sum())
            rows.append({
                "tau_trend": tau_t,
                "tau_dir":   tau_d,
                "n":         n,
                "coverage_pct": round(n / len(panel) * 100, 1),
                "acc":       round(correct / n, 3),
                "n_correct": int(correct),
                "n_nt_fired": n_nt,
                "n_trend_fired": n - n_nt,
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
    print(f"Stage 1 features: {len(STAGE1_FEATURES)}, Stage 2 features: {len(STAGE2_FEATURES)}")

    p_trend, p_up, s1_df, s2_df, s1_imp, s2_imp = run_two_stage_cv(panel, strata)

    print(f"\nStage 1 mean acc: {s1_df['s1_acc'].mean():.3f} ± {s1_df['s1_acc'].std():.3f}")
    print(f"Stage 2 mean acc: {s2_df['s2_acc'].mean():.3f} ± {s2_df['s2_acc'].std():.3f}")

    grid = threshold_grid(panel, p_trend, p_up)
    grid_sorted = grid.sort_values("acc", ascending=False)

    target_band = grid[(grid["coverage_pct"] >= 55) & (grid["coverage_pct"] <= 70)]
    target_band = target_band.sort_values("acc", ascending=False)

    high_acc = grid[grid["acc"] >= 0.70].sort_values("coverage_pct", ascending=False)

    print("\n--- Top 10 by accuracy ---")
    print(grid_sorted.head(10).to_string(index=False))
    print("\n--- 55-70% coverage band ---")
    if not target_band.empty:
        print(target_band.head(10).to_string(index=False))
    else:
        print("(none)")
    print("\n--- All ops with acc >= 0.70 ---")
    if not high_acc.empty:
        print(high_acc.head(10).to_string(index=False))
    else:
        print("(none)")
    print("\n--- Top S1 features ---")
    print(s1_imp.head(15).to_string())
    print("\n--- Top S2 features ---")
    print(s2_imp.head(15).to_string())

    lines = []
    lines.append("# Layer 1 v5 — Two-Stage with Trajectory Features\n")
    lines.append(f"- Total days: **{len(panel)}**")
    lines.append(f"- TREND (morning-visible): **{(panel['target'].isin(['UP','DOWN'])).sum()}**  (UP {(panel['target']=='UP').sum()}, DOWN {(panel['target']=='DOWN').sum()})")
    lines.append(f"- NO_TRADE: **{(panel['target']=='NO_TRADE').sum()}**")
    lines.append(f"- Stage 1 features: {len(STAGE1_FEATURES)}, Stage 2 features: {len(STAGE2_FEATURES)}\n")

    lines.append("## Stage 1 — TREND vs NON_TREND\n")
    lines.append(md(s1_df))
    baseline = (panel['target'].isin(['UP','DOWN'])).sum() / len(panel)
    lines.append(f"\n- Mean acc: **{s1_df['s1_acc'].mean():.3f}**  (vs majority baseline {baseline:.3f})")
    lines.append(f"- Mean F1:  **{s1_df['s1_f1'].mean():.3f}**\n")

    lines.append("## Stage 2 — UP vs DOWN on TREND test days\n")
    lines.append(md(s2_df))
    lines.append(f"\n- Mean acc: **{s2_df['s2_acc'].mean():.3f}**\n")

    lines.append("## Top-10 operating points by accuracy\n")
    lines.append(md(grid_sorted.head(10)))
    lines.append("")

    lines.append("## 55–70 % coverage band (target zone)\n")
    if not target_band.empty:
        lines.append(md(target_band.head(15)))
    else:
        lines.append("_None._")
    lines.append("")

    lines.append("## Operating points with accuracy ≥ 0.70\n")
    if not high_acc.empty:
        lines.append(md(high_acc.head(20)))
    else:
        lines.append("_None._")
    lines.append("")

    lines.append("## Stage 1 feature importance (top 20)\n")
    s1_imp_df = s1_imp.head(20).reset_index(); s1_imp_df.columns = ["feature", "importance"]
    lines.append(md(s1_imp_df))
    lines.append("")

    lines.append("## Stage 2 feature importance (top 20)\n")
    s2_imp_df = s2_imp.head(20).reset_index(); s2_imp_df.columns = ["feature", "importance"]
    lines.append(md(s2_imp_df))
    lines.append("")

    with open(REPORT, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote {REPORT}")


if __name__ == "__main__":
    main()
