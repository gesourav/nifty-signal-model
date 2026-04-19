"""
Layer 1 day-type classifier with 5-fold stratified cross-validation.

Target:  3-class label built from ruptures family label
  UP       ← TREND family with positive net_pts
  DOWN     ← TREND family with negative net_pts
  NO_TRADE ← CHOPPY / FLAT / REVERSAL

Features: morning panel as-of 10:30 AM (30+ features including new VWAP features).

Stratification: IV regime (low/high, split at median mean_atm_iv) × DTE bucket
  (0, 1, 2-3, 4-6) → 8 strata. StratifiedKFold ensures each fold has
  proportional representation across IV and DTE.

Model: XGBoost classifier, heavily regularised (max_depth=3, eta=0.05,
  n_estimators with early stopping). Trained separately for each fold.

Reports:
  - per-fold accuracy / macro-F1 / per-class precision & recall
  - aggregate confusion matrix
  - high-confidence subset accuracy (model confidence ≥ 0.6, 0.7)
  - feature importances
"""

from __future__ import annotations

import os
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
PANEL_PATH = os.path.join(OUT_DIR, "morning_panel.parquet")
SUM_PATH   = os.path.join(OUT_DIR, "daily_summary.parquet")
REPORT     = os.path.join(OUT_DIR, "12_layer1_cv_report.md")
ART_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "models")

# ── feature list ─────────────────────────────────────────────────────────────
FEATURES = [
    # morning spot
    "m_net", "m_range", "m_eff",
    "m_or_break_up", "m_or_break_dn",

    # straddle / IV
    "str_open", "str_1030", "m_str_chg_pct",
    "iv_open", "iv_1030", "m_iv_chg",

    # PCR / OI
    "pcr_open", "pcr_1030", "pcr_chg",
    "oi_imb", "ce_oi_d", "pe_oi_d",

    # VWAP (moving ATM)
    "straddle_vs_vwap_1030", "ce_vs_vwap_1030", "pe_vs_vwap_1030",
    "vwap_cross_count", "time_to_first_vwap_touch", "straddle_vwap_slope",

    # VWAP (fixed open-ATM strike)
    "open_ce_vs_vwap_1030", "open_pe_vs_vwap_1030", "open_ce_minus_pe_vs_vwap",

    # slope/volatility
    "spot_slope_morn", "spot_rv_morn", "iv_slope_morn",

    # day context
    "dte",
]

TARGET_CLASSES = ["UP", "DOWN", "NO_TRADE"]


# ── label engineering ────────────────────────────────────────────────────────

def build_target(df: pd.DataFrame) -> pd.Series:
    """
    Map ruptures label → 3-class target.
      TREND_UP family with net_pts > 0 → UP
      TREND_DOWN family with net_pts < 0 → DOWN
      everything else → NO_TRADE
    """
    out = []
    for lab, net in zip(df["label"], df["day_net"]):
        if isinstance(lab, str) and ("TREND_UP" in lab) and net > 0:
            out.append("UP")
        elif isinstance(lab, str) and ("TREND_DOWN" in lab) and net < 0:
            out.append("DOWN")
        else:
            out.append("NO_TRADE")
    return pd.Series(out, index=df.index, dtype="object")


def build_strata(df: pd.DataFrame, daily_sum: pd.DataFrame) -> pd.Series:
    """
    IV regime (LOW/HIGH at median mean_atm_iv) × DTE bucket (0, 1, 2-3, 4-6)
    → 8 strata.
    """
    ds = daily_sum[["date", "mean_atm_iv"]].copy()
    ds["date"] = pd.to_datetime(ds["date"])
    df = df.merge(ds, on="date", how="left")

    iv_median = df["mean_atm_iv"].median()
    iv_bin = np.where(df["mean_atm_iv"] <= iv_median, "LOW_IV", "HIGH_IV")

    dte = df["dte"].values
    dte_bin = np.where(dte == 0, "D0",
              np.where(dte == 1, "D1",
              np.where(dte <= 3, "D23", "D46")))

    strata = pd.Series([f"{a}|{b}" for a, b in zip(iv_bin, dte_bin)], index=df.index)
    return strata


# ── metric helpers ───────────────────────────────────────────────────────────

def macro_stats(y_true, y_pred, classes):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    return {c: dict(precision=round(p[i], 3), recall=round(r[i], 3), f1=round(f[i], 3))
            for i, c in enumerate(classes)}


def confidence_subset_accuracy(y_true, y_pred, y_prob, thresh):
    top = y_prob.max(axis=1)
    mask = top >= thresh
    if mask.sum() == 0:
        return dict(n=0, acc=np.nan, coverage_pct=0.0)
    return dict(
        n=int(mask.sum()),
        coverage_pct=round(mask.mean() * 100, 1),
        acc=round((y_pred[mask] == y_true[mask]).mean(), 3),
    )


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    panel = pd.read_parquet(PANEL_PATH)
    panel["date"] = pd.to_datetime(panel["date"])
    summary = pd.read_parquet(SUM_PATH)
    summary["date"] = pd.to_datetime(summary["date"])

    panel = panel.dropna(subset=["label"]).reset_index(drop=True)
    panel["target"] = build_target(panel)
    panel["stratum"] = build_strata(panel, summary)

    # drop any rows where features are mostly NaN
    panel = panel.dropna(subset=[c for c in FEATURES if c != "time_to_first_vwap_touch"], how="any")
    panel = panel.reset_index(drop=True)

    # fill time_to_first_vwap_touch NaN with max (never touched)
    panel["time_to_first_vwap_touch"] = panel["time_to_first_vwap_touch"].fillna(75)

    print(f"Final rows: {len(panel)}")
    print(f"Target distribution:\n{panel['target'].value_counts()}")
    print(f"Stratum distribution:\n{panel['stratum'].value_counts()}")

    X = panel[FEATURES].values
    y = panel["target"].values
    strata = panel["stratum"].values

    # map labels to int for xgboost
    label2int = {"UP": 0, "DOWN": 1, "NO_TRADE": 2}
    int2label = {v: k for k, v in label2int.items()}
    y_int = np.array([label2int[v] for v in y])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_rows = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    all_idx    = []
    feat_importances = defaultdict(list)

    for fold_id, (tr, te) in enumerate(skf.split(X, strata), 1):
        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y_int[tr], y_int[te]

        model = XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="multi:softprob",
            eval_metric="mlogloss",
            num_class=3,
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)

        acc = accuracy_score(y_te, y_pred)
        macro_f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)
        class_stats = macro_stats([int2label[v] for v in y_te],
                                  [int2label[v] for v in y_pred],
                                  TARGET_CLASSES)

        all_y_true.extend([int2label[v] for v in y_te])
        all_y_pred.extend([int2label[v] for v in y_pred])
        all_y_prob.append(y_prob)
        all_idx.extend(te.tolist())

        # feature importances
        imp = model.feature_importances_
        for f, v in zip(FEATURES, imp):
            feat_importances[f].append(float(v))

        fold_rows.append(dict(
            fold=fold_id,
            n_train=len(tr),
            n_test=len(te),
            accuracy=round(acc, 3),
            macro_f1=round(macro_f1, 3),
            UP_p=class_stats["UP"]["precision"],
            UP_r=class_stats["UP"]["recall"],
            DOWN_p=class_stats["DOWN"]["precision"],
            DOWN_r=class_stats["DOWN"]["recall"],
            NT_p=class_stats["NO_TRADE"]["precision"],
            NT_r=class_stats["NO_TRADE"]["recall"],
        ))

    fold_df = pd.DataFrame(fold_rows)
    all_y_prob = np.concatenate(all_y_prob, axis=0)
    y_true_arr = np.array(all_y_true)
    y_pred_arr = np.array(all_y_pred)

    # ── confidence-threshold analysis ────────────────────────────────────────
    conf_rows = []
    for t in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75):
        r = confidence_subset_accuracy(y_true_arr, y_pred_arr, all_y_prob, t)
        r["threshold"] = t
        conf_rows.append(r)
    conf_df = pd.DataFrame(conf_rows)[["threshold", "n", "coverage_pct", "acc"]]

    # also: excluding NO_TRADE predictions (i.e. only trade-signal accuracy)
    trade_rows = []
    for t in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
        top_idx  = all_y_prob.argmax(axis=1)
        is_trade = top_idx != label2int["NO_TRADE"]          # only UP/DOWN predictions
        conf_ok  = all_y_prob.max(axis=1) >= t
        mask = is_trade & conf_ok
        if mask.sum() == 0:
            trade_rows.append(dict(threshold=t, n_trades=0, coverage_pct=0.0, acc=np.nan))
            continue
        acc = (y_pred_arr[mask] == y_true_arr[mask]).mean()
        trade_rows.append(dict(
            threshold=t,
            n_trades=int(mask.sum()),
            coverage_pct=round(mask.mean() * 100, 1),
            acc=round(acc, 3),
        ))
    trade_df = pd.DataFrame(trade_rows)

    # ── aggregate confusion matrix ───────────────────────────────────────────
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=TARGET_CLASSES)
    cm_df = pd.DataFrame(cm, index=TARGET_CLASSES, columns=TARGET_CLASSES)

    # ── feature importance ───────────────────────────────────────────────────
    fi = pd.DataFrame({
        "feature": list(feat_importances.keys()),
        "mean_importance": [round(np.mean(v), 4) for v in feat_importances.values()],
        "std_importance":  [round(np.std(v), 4)  for v in feat_importances.values()],
    }).sort_values("mean_importance", ascending=False)

    # ── write report ─────────────────────────────────────────────────────────
    lines = ["# Layer 1 — Day-Type Classifier (5-fold stratified CV)\n"]
    lines.append(f"- Days: **{len(panel)}**")
    lines.append(f"- Features: **{len(FEATURES)}**")
    lines.append(f"- Target classes: {TARGET_CLASSES}")
    lines.append(f"- Stratification axes: IV regime × DTE bucket\n")

    lines.append("## Target distribution\n")
    lines.append(panel["target"].value_counts().to_frame("n").to_markdown() + "\n")

    lines.append("\n## Stratum distribution (IV × DTE)\n")
    lines.append(panel["stratum"].value_counts().to_frame("n").to_markdown() + "\n")

    lines.append("\n## Per-fold results\n")
    lines.append(fold_df.to_markdown(index=False) + "\n")

    lines.append(f"\n## Aggregate CV metrics\n")
    lines.append(f"- Mean accuracy: **{fold_df['accuracy'].mean():.3f}** ± {fold_df['accuracy'].std():.3f}")
    lines.append(f"- Mean macro-F1: **{fold_df['macro_f1'].mean():.3f}** ± {fold_df['macro_f1'].std():.3f}\n")

    lines.append("\n## Per-class accuracy (pooled across folds)\n")
    pooled_stats = macro_stats(y_true_arr, y_pred_arr, TARGET_CLASSES)
    pooled_df = pd.DataFrame(pooled_stats).T
    lines.append(pooled_df.to_markdown() + "\n")

    lines.append("\n## Confidence-threshold analysis (full — incl. NO_TRADE)\n")
    lines.append(conf_df.to_markdown(index=False) + "\n")

    lines.append("\n## Trade-signal subset (only UP/DOWN predictions) by confidence\n")
    lines.append(trade_df.to_markdown(index=False) + "\n")

    lines.append("\n## Confusion matrix (pooled across folds)\n")
    lines.append("Rows = true, columns = predicted\n")
    lines.append(cm_df.to_markdown() + "\n")

    lines.append("\n## Feature importance (mean across 5 folds)\n")
    lines.append(fi.head(20).to_markdown(index=False) + "\n")

    with open(REPORT, "w") as f:
        f.write("\n".join(lines))

    print(f"\nWrote {REPORT}")
    print(f"Mean accuracy: {fold_df['accuracy'].mean():.3f} ± {fold_df['accuracy'].std():.3f}")
    print(f"Mean macro-F1: {fold_df['macro_f1'].mean():.3f}")

    print("\nConfidence-threshold analysis:")
    print(conf_df.to_string(index=False))
    print("\nTrade-signal subset:")
    print(trade_df.to_string(index=False))


if __name__ == "__main__":
    main()
