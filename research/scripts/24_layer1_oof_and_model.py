"""
Script 24: Train final Layer 1 3-class model + emit OOF predictions for backtest.

- Trains 5-fold stratified CV (same config as script 20) and stores per-day OOF
  probabilities in research/outputs/layer1_oof.parquet.
- Trains a final model on ALL 122 days and saves it to models/layer1_v1.pkl
  (for future live inference).
"""

from __future__ import annotations

import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "models")
PANEL_PATH = os.path.join(OUT_DIR, "morning_panel_v4.parquet")
SUM_PATH   = os.path.join(OUT_DIR, "daily_summary.parquet")
OOF_PATH   = os.path.join(OUT_DIR, "layer1_oof.parquet")
MODEL_PATH = os.path.join(MODELS_DIR, "layer1_v1.pkl")

FEATURES = [
    "m_net", "m_range", "m_eff", "abs_m_eff",
    "spot_slope_morn", "spot_rv_morn", "spot_oscillation",
    "m_or_break_up", "m_or_break_dn", "or_inside", "or_break_strength",
    "range_0945", "range_1000", "range_1015",
    "range_grow_45_30", "range_grow_15_30", "range_growth_ratio",
    "net_0945", "net_1000", "net_1015",
    "net_monotonicity", "net_accel",
    "new_high_count", "new_low_count", "hi_lo_imb", "big_bar_count",
    "str_open", "str_1030", "m_str_chg_pct", "straddle_comp",
    "straddle_vs_range", "straddle_vwap_slope", "straddle_vs_vwap_1030",
    "str_monotonicity",
    "vwap_cross_count", "chop_score", "time_to_first_vwap_touch",
    "ce_vs_vwap_1030", "pe_vs_vwap_1030",
    "open_ce_vs_vwap_1030", "open_pe_vs_vwap_1030", "open_ce_minus_pe_vs_vwap",
    "iv_open", "iv_1030", "m_iv_chg", "iv_slope_morn",
    "iv_total_drift", "iv_monotonicity", "iv_spot_div",
    "range_per_iv",
    "oi_imb", "abs_oi_imb", "ce_oi_d", "pe_oi_d",
    "pcr_open", "pcr_1030", "pcr_chg", "pcr_total_drift", "pcr_monotonicity",
    "oi_dir_confirm", "pcr_dir_confirm",
    "trend_conviction",
    "dte",
    "net_delta_open", "net_delta_1030", "net_delta_chg", "net_delta_slope",
    "iv_skew_open", "iv_skew_1030", "iv_skew_chg", "iv_skew_slope",
    "otm_ce_iv_1030", "otm_pe_iv_1030",
    "ce_pe_vol_ratio", "vol_imb", "ce_vol_morn", "pe_vol_morn",
    "max_pain_1030", "max_pain_dist_pct", "max_pain_drift",
    "ba_spread_ce_1030", "ba_spread_pe_1030", "ba_spread_mean_morn",
    "delta_dir_confirm", "skew_dir_confirm", "vol_dir_confirm",
]

LABEL_MAP = {"DOWN": 0, "RANGE": 1, "UP": 2}
INV_MAP   = {v: k for k, v in LABEL_MAP.items()}

XGB_KW = dict(
    n_estimators=400, max_depth=3, learning_rate=0.04,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=3,
    reg_lambda=2.0, objective="multi:softprob", num_class=3,
    use_label_encoder=False, eval_metric="mlogloss",
    random_state=42, verbosity=0,
)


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

    y = panel["target_pnl"].map(LABEL_MAP).values
    X = panel[FEATURES].fillna(0).values

    # ── 5-fold OOF ────────────────────────────────────────────────────────────
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_oof = np.zeros((len(panel), 3))
    for fold, (tr_idx, te_idx) in enumerate(skf.split(panel, strata), 1):
        y_tr = y[tr_idx]
        cls_counts = np.bincount(y_tr, minlength=3)
        sw = np.array([len(y_tr) / (3 * cls_counts[c]) for c in y_tr])
        clf = XGBClassifier(**XGB_KW)
        clf.fit(X[tr_idx], y_tr, sample_weight=sw)
        p_oof[te_idx] = clf.predict_proba(X[te_idx])
        print(f"  fold {fold}: test n={len(te_idx)}")

    pred_class_idx = np.argmax(p_oof, axis=1)
    pred_class = np.array([INV_MAP[i] for i in pred_class_idx])
    pred_conf  = p_oof.max(axis=1)

    oof = pd.DataFrame({
        "date":        panel["date"].values,
        "dte":         panel["dte"].values,
        "target_pnl":  panel["target_pnl"].values,
        "day_net":     panel["day_net"].values,
        "spot_0915":   panel["spot_0915"].values if "spot_0915" in panel.columns else np.nan,
        "spot_1030":   panel["spot_1030"].values,
        "pred_class":  pred_class,
        "pred_conf":   pred_conf,
        "p_DOWN":      p_oof[:, LABEL_MAP["DOWN"]],
        "p_RANGE":     p_oof[:, LABEL_MAP["RANGE"]],
        "p_UP":        p_oof[:, LABEL_MAP["UP"]],
    })
    oof.to_parquet(OOF_PATH, index=False)
    print(f"\nWrote OOF: {OOF_PATH}  ({len(oof)} rows)")
    print(f"Argmax acc: {(oof['pred_class']==oof['target_pnl']).mean():.3f}")
    print(oof.groupby("pred_class").size().to_string())

    # ── final model trained on ALL data ──────────────────────────────────────
    cls_counts = np.bincount(y, minlength=3)
    sw_full = np.array([len(y) / (3 * cls_counts[c]) for c in y])
    final = XGBClassifier(**XGB_KW)
    final.fit(X, y, sample_weight=sw_full)

    artifact = {
        "model":       final,
        "features":    FEATURES,
        "label_map":   LABEL_MAP,
        "inv_map":     INV_MAP,
        "xgb_kwargs":  XGB_KW,
        "n_train":     int(len(panel)),
        "label_counts": {k: int((panel["target_pnl"] == k).sum()) for k in LABEL_MAP},
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nWrote final model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
