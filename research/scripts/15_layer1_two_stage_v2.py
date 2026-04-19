"""
Script 15: Layer 1 v4 — Two-stage classifier with FIXED labels and
purpose-built features for each stage.

Architecture:
  Stage 1 (NO_TRADE filter):  TREND (UP/DOWN visible by 10:30) vs NO_TRADE
                              Trained on ALL 125 days.
  Stage 2 (Direction):        UP vs DOWN, trained on TREND days only.

Combined signal fires when:
  P(TREND) >= tau_trend  AND  max(P(UP), 1-P(UP)) >= tau_dir

Key fixes vs script 13:
  • Labels: LATE_TREND_* → NO_TRADE (because trend starts >10:30, no morning
    evidence supports a 10:30 directional call).
  • Stage-1 features chosen for chop/flat detection (range, OR-inside, chop
    score, OI magnitude, VWAP crosses, straddle compression).
  • Stage-2 features chosen for direction (slopes, divergences, OI sign).
  • All features computed from data ≤ 10:30 — verified live-safe.

Goal: 77 % accuracy on ≥ 60 % coverage of 125 days.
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
PANEL_PATH = os.path.join(OUT_DIR, "morning_panel.parquet")
SUM_PATH   = os.path.join(OUT_DIR, "daily_summary.parquet")
REPORT     = os.path.join(OUT_DIR, "15_layer1_two_stage_v2.md")

# Features purpose-built for NO_TRADE rejection (chop/flat detection)
STAGE1_FEATURES = [
    # Range / efficiency / direction strength
    "m_range", "m_eff", "abs_m_eff", "m_net",
    "range_per_iv",
    # OR break / inside
    "m_or_break_up", "m_or_break_dn", "or_inside", "or_break_strength",
    # Chop indicators
    "vwap_cross_count", "chop_score", "time_to_first_vwap_touch",
    # Straddle dynamics
    "str_open", "str_1030", "m_str_chg_pct", "straddle_comp",
    "straddle_vs_range", "straddle_vwap_slope", "straddle_vs_vwap_1030",
    # OI / PCR magnitudes
    "abs_oi_imb", "oi_imb",
    # IV behaviour (flat day = stable IV)
    "iv_open", "iv_1030", "m_iv_chg", "iv_slope_morn",
    # Spot vol
    "spot_rv_morn",
    # Context
    "dte",
]

# Features purpose-built for direction (UP vs DOWN)
STAGE2_FEATURES = [
    # Spot motion
    "m_net", "m_eff", "spot_slope_morn",
    "m_or_break_up", "m_or_break_dn", "or_break_strength",
    # OR positioning
    "or_inside",
    # Open-ATM divergence (user's "ITM straddle never touches VWAP" insight)
    "open_ce_vs_vwap_1030", "open_pe_vs_vwap_1030", "open_ce_minus_pe_vs_vwap",
    # Moving-ATM VWAP positioning
    "ce_vs_vwap_1030", "pe_vs_vwap_1030",
    "straddle_vwap_slope",
    # OI / PCR direction
    "oi_imb", "ce_oi_d", "pe_oi_d",
    "pcr_open", "pcr_1030", "pcr_chg",
    "oi_dir_confirm", "pcr_dir_confirm",
    # IV-spot divergence
    "iv_slope_morn", "iv_spot_div", "m_iv_chg",
    # Straddle compression as direction confirm
    "straddle_comp", "m_str_chg_pct",
    # Conviction composite
    "trend_conviction",
    "dte",
]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # Sentinel: 75 = "never crossed VWAP in morning" (vs 0 = crossed at minute 0)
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
    """Only TREND_* (visible by 10:30) and EARLY_TREND_* count as UP/DOWN."""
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
        n_estimators=400,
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
    """Out-of-fold predictions for Stage 1 (P_trend) and Stage 2 (P_up)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Targets
    target = panel["target"].values  # UP/DOWN/NO_TRADE
    y_trend = (panel["target"].isin(["UP", "DOWN"])).astype(int).values
    y_up = panel["target"].map({"UP": 1, "DOWN": 0}).values  # NaN for NO_TRADE

    p_trend_oof = np.full(len(panel), np.nan)
    p_up_oof    = np.full(len(panel), np.nan)
    s1_per_fold = []
    s2_per_fold = []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(panel, strata), 1):
        # ── Stage 1: TREND vs NON_TREND on all train days ──────────────────────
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

        # ── Stage 2: UP vs DOWN trained on TREND-only train rows ──────────────
        tr_trend_mask = (panel.iloc[tr_idx]["target"].isin(["UP", "DOWN"])).values
        X2_tr = panel.iloc[tr_idx][STAGE2_FEATURES].fillna(0).iloc[tr_trend_mask]
        y2_tr = y_up[tr_idx][tr_trend_mask].astype(int)

        X2_te = panel.iloc[te_idx][STAGE2_FEATURES].fillna(0)

        n_up, n_dn = int((y2_tr == 1).sum()), int((y2_tr == 0).sum())
        s2 = build_xgb(spw=n_dn / max(n_up, 1))
        s2.fit(X2_tr, y2_tr)
        p2 = s2.predict_proba(X2_te)[:, 1]
        p_up_oof[te_idx] = p2

        # Stage-2 accuracy on test TREND days only
        te_trend_mask = (panel.iloc[te_idx]["target"].isin(["UP", "DOWN"])).values
        if te_trend_mask.sum() > 0:
            y2_te = y_up[te_idx][te_trend_mask].astype(int)
            p2_te = p2[te_trend_mask]
            s2_per_fold.append({
                "fold": fold,
                "n_trend_test": int(te_trend_mask.sum()),
                "s2_acc": round(accuracy_score(y2_te, (p2_te >= 0.5).astype(int)), 3),
            })

    return p_trend_oof, p_up_oof, pd.DataFrame(s1_per_fold), pd.DataFrame(s2_per_fold)


def threshold_grid(panel, p_trend, p_up):
    rows = []
    target = panel["target"].values
    for tau_t in np.arange(0.40, 0.81, 0.05):
        for tau_d in np.arange(0.55, 0.81, 0.05):
            tau_t, tau_d = round(tau_t, 2), round(tau_d, 2)
            fire_dir = (p_up >= tau_d) | (p_up <= 1 - tau_d)
            fire = (p_trend >= tau_t) & fire_dir
            if fire.sum() == 0:
                continue
            pred = np.where(p_up >= 0.5, "UP", "DOWN")
            correct = ((pred == target) & fire).sum()
            n = int(fire.sum())
            n_nt = int(((target == "NO_TRADE") & fire).sum())
            n_trend_fired = n - n_nt
            n_trend_correct = correct  # correct only on TREND days where pred matches
            rows.append({
                "tau_trend": tau_t,
                "tau_dir":   tau_d,
                "n":         n,
                "coverage_pct": round(n / len(panel) * 100, 1),
                "acc":       round(correct / n, 3),
                "n_correct": int(correct),
                "n_nt_fired": n_nt,
                "n_trend_fired": n_trend_fired,
                "trend_dir_acc": round(n_trend_correct / n_trend_fired, 3) if n_trend_fired else 0.0,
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

    p_trend, p_up, s1_df, s2_df = run_two_stage_cv(panel, strata)

    print(f"\nStage 1 mean acc: {s1_df['s1_acc'].mean():.3f} ± {s1_df['s1_acc'].std():.3f}")
    print(f"Stage 2 mean acc: {s2_df['s2_acc'].mean():.3f} ± {s2_df['s2_acc'].std():.3f}")

    grid = threshold_grid(panel, p_trend, p_up)
    grid_sorted = grid.sort_values("acc", ascending=False)

    target_band = grid[(grid["coverage_pct"] >= 55) & (grid["coverage_pct"] <= 70)]
    target_band = target_band.sort_values("acc", ascending=False)

    high_acc = grid[grid["acc"] >= 0.70].sort_values("coverage_pct", ascending=False)

    print("\n--- Top 10 operating points by accuracy ---")
    print(grid_sorted.head(10).to_string(index=False))
    print("\n--- 55-70% coverage band ---")
    print(target_band.head(10).to_string(index=False))
    print("\n--- All ops with acc>=0.70, ranked by coverage ---")
    print(high_acc.head(10).to_string(index=False))

    # Build report
    lines = []
    lines.append("# Layer 1 v4 — Two-Stage with Fixed Labels & Purpose-Built Features\n")
    lines.append(f"- Total days: **{len(panel)}**")
    lines.append(f"- TREND (UP/DOWN morning-visible): **{(panel['target'].isin(['UP','DOWN'])).sum()}**")
    lines.append(f"  - UP: {(panel['target']=='UP').sum()}  DOWN: {(panel['target']=='DOWN').sum()}")
    lines.append(f"- NO_TRADE (incl. LATE_TREND, REVERSAL, CHOPPY, FLAT): **{(panel['target']=='NO_TRADE').sum()}**")
    lines.append(f"- Max possible coverage at 100% trend acc: **{(panel['target'].isin(['UP','DOWN'])).sum() / len(panel) * 100:.1f}%**\n")

    lines.append("## Stage 1 — TREND vs NON_TREND (per fold)\n")
    lines.append(md(s1_df))
    lines.append(f"\n- Mean S1 accuracy: **{s1_df['s1_acc'].mean():.3f}**")
    lines.append(f"- Mean S1 F1:       **{s1_df['s1_f1'].mean():.3f}**\n")

    lines.append("## Stage 2 — UP vs DOWN on TREND days (per fold)\n")
    lines.append(md(s2_df))
    lines.append(f"\n- Mean S2 accuracy: **{s2_df['s2_acc'].mean():.3f}**\n")

    lines.append("## Top operating points by accuracy\n")
    lines.append(md(grid_sorted.head(10)))
    lines.append("")

    lines.append("## 55–70 % coverage band (target zone)\n")
    if not target_band.empty:
        lines.append(md(target_band.head(10)))
    else:
        lines.append("_No points in this band._")
    lines.append("")

    lines.append("## All operating points with accuracy ≥ 0.70\n")
    if not high_acc.empty:
        lines.append(md(high_acc.head(15)))
    else:
        lines.append("_No points reach 70 % accuracy._")
    lines.append("")

    # Confusion at recommended op point
    if not target_band.empty:
        best = target_band.iloc[0]
        tau_t, tau_d = best["tau_trend"], best["tau_dir"]
        fire_dir = (p_up >= tau_d) | (p_up <= 1 - tau_d)
        fire = (p_trend >= tau_t) & fire_dir
        pred = np.where(p_up >= 0.5, "UP", "DOWN")
        cm_rows = []
        for true_lab in ["UP", "DOWN", "NO_TRADE"]:
            row = {"true": true_lab}
            for pred_lab in ["UP", "DOWN", "no_signal"]:
                if pred_lab == "no_signal":
                    n = int(((panel["target"] == true_lab) & ~fire).sum())
                else:
                    n = int(((panel["target"] == true_lab) & fire & (pred == pred_lab)).sum())
                row[pred_lab] = n
            cm_rows.append(row)
        cm_df = pd.DataFrame(cm_rows)
        lines.append(f"## Confusion at best-band op point (τ_trend={tau_t}, τ_dir={tau_d})\n")
        lines.append(md(cm_df))
        lines.append("")

    with open(REPORT, "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote {REPORT}")


if __name__ == "__main__":
    main()
