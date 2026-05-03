"""
Top/Bottom Options Selling — Day-Randomized K-Fold CV
======================================================
Target: success = SL not hit in 90 min (84.6% base rate)
Folds: 5-fold stratified by big-move day presence, day-level random assignment
Models: Decision Tree, RF, XGBoost
Key metric: precision on class=1 (what % of fired signals actually succeed)
            compared to 84.6% baseline (fire on everything)
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             classification_report)
from sklearn.model_selection import StratifiedKFold
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

CSV = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/toptail_labels.csv"

STOCH = [
    "s9_dir", "s14_dir", "s40_dir",
    "s9_d3_dir", "s14_d3_dir", "s40_d3_dir",
    "s9_d1_dir", "s14_d1_dir",
    "s9_bouncing", "s14_bouncing",
    "cascade_70", "cascade_50",
    "level_code", "hour", "prior_s60_dir",
]
OPTS = [
    "iv_sl_5m_dir", "iv_sl_15m_dir", "iv_sk_dir",
    "pe_av_3m_dir", "ce_av_3m_dir",
    "spread_vd_dir", "spread_vd_slope_dir", "ce_deep_otm_vd_dir",
    "gex_neg_m", "gex_pos",
    "is_quad_A", "is_quad_C",
    "straddle_z", "panic_vol",
    "pcr_oi", "otm_pe_oi_delta_dir",
    "strad_slope_dir", "dte",
    "flip_count_30m", "spot_range_30m", "rangebound",
]
EMA = [
    "ema9_dist_dir", "ema20_dist_dir", "ema50_dist_dir",
    "ema20_slope_dir", "above_ema20_dir", "above_ema50_dir",
    "ema9_20_spread_dir",
]
ALL_FEATS = STOCH + OPTS + EMA
INT_COLS  = ["s9_bouncing", "s14_bouncing", "is_quad_A", "is_quad_C",
             "gex_pos", "panic_vol", "rangebound"]


def prep(df, cols):
    X = df[cols].copy()
    for c in INT_COLS:
        if c in X.columns:
            X[c] = X[c].fillna(0).astype(int)
    return X.fillna(X.median())


def score(y_true, y_pred):
    n_fired   = int(y_pred.sum())
    n_success = int(((y_pred == 1) & (y_true == 1)).sum())
    n_avoided = int(((y_pred == 0) & (y_true == 0)).sum())
    n_total   = len(y_true)
    base_rate = float(y_true.mean())
    prec1 = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec1  = recall_score(y_true,  y_pred, pos_label=1, zero_division=0)
    prec0 = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    rec0  = recall_score(y_true,  y_pred, pos_label=0, zero_division=0)
    f1    = f1_score(y_true, y_pred, zero_division=0)
    return dict(
        n_total=n_total, n_fired=n_fired, n_success=n_success,
        n_avoided=n_avoided, base_rate=base_rate,
        prec1=prec1, rec1=rec1, prec0=prec0, rec0=rec0, f1=f1,
    )


def fmt(m):
    lift = m['prec1'] - m['base_rate']
    return (f"fired={m['n_fired']:3d}/{m['n_total']:3d}  "
            f"success_rate={m['prec1']:.1%}  "
            f"(base={m['base_rate']:.1%}, lift={lift:+.1%})  "
            f"avoided_failures={m['n_avoided']}  "
            f"F1={m['f1']:.2f}")


def main():
    df = pd.read_csv(CSV)
    df["ts"]   = pd.to_datetime(df["ts"])
    df["date"] = df["date"].astype(str)
    df = df[df["success"].notna()].copy().reset_index(drop=True)
    y  = df["success"].astype(int)

    base_rate = float(y.mean())
    n_success = int(y.sum())
    n_fail    = int((y == 0).sum())
    n_days    = df["date"].nunique()

    print(f"Dataset : {len(df)} crosses | {n_days} trading days")
    print(f"Success : {n_success} ({base_rate:.1%})  |  Failures: {n_fail} ({1-base_rate:.1%})")
    print(f"Features: {len(ALL_FEATS)} ({len(STOCH)} stoch + {len(OPTS)} opts + {len(EMA)} ema)")
    print(f"\nBaseline (fire on every signal): {base_rate:.1%} success rate")
    print("Goal: find signals that push success rate materially above baseline")
    print("      AND identify failures to avoid (currently 15.4% = 157 bad trades)")

    # ── Day-level stratified folds ────────────────────────────────────────────
    day_df = (df.groupby("date")
               .agg(n_rows=("success","count"), n_fail=("success", lambda x: (x==0).sum()))
               .reset_index())
    day_df["has_fail"] = (day_df["n_fail"] > 0).astype(int)

    K   = 5
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)
    day_folds = list(skf.split(day_df["date"], day_df["has_fail"]))

    print(f"\nFold setup: {K}-fold, stratified by failure-day presence, day-level random")
    for fi, (tr_idx, te_idx) in enumerate(day_folds):
        tr_fail = int(day_df.iloc[tr_idx]["n_fail"].sum())
        te_fail = int(day_df.iloc[te_idx]["n_fail"].sum())
        print(f"  Fold {fi+1}: train {len(tr_idx)} days ({tr_fail} failures)  |  "
              f"test {len(te_idx)} days ({te_fail} failures)")

    # ── Models ────────────────────────────────────────────────────────────────
    def make_models():
        # Failures are minority class (15.4%) — weight them higher
        models = {
            "DTree-d4": DecisionTreeClassifier(
                max_depth=4, min_samples_leaf=5,
                class_weight="balanced", random_state=42),
            "DTree-d6": DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=5,
                class_weight="balanced", random_state=42),
            "RF-500": RandomForestClassifier(
                n_estimators=500, max_depth=6, min_samples_leaf=4,
                class_weight="balanced", random_state=42, n_jobs=-1),
        }
        if HAS_XGB:
            # scale_pos_weight < 1: downweight positives (successes), surface failures
            spw = n_fail / n_success
            models["XGB"] = XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                scale_pos_weight=spw,
                random_state=42, n_jobs=-1, verbosity=0, eval_metric="logloss")
        return models

    results = {}

    print("\n" + "="*75)
    print("FOLD RESULTS")
    print("="*75)

    for fi, (tr_day_idx, te_day_idx) in enumerate(day_folds):
        tr_dates = set(day_df.iloc[tr_day_idx]["date"])
        te_dates = set(day_df.iloc[te_day_idx]["date"])
        tr_mask  = df["date"].isin(tr_dates)
        te_mask  = df["date"].isin(te_dates)

        X_tr = prep(df[tr_mask], ALL_FEATS)
        y_tr = y[tr_mask]
        X_te = prep(df[te_mask], ALL_FEATS)
        y_te = y[te_mask]

        print(f"\n── Fold {fi+1}  "
              f"(train={tr_mask.sum()} rows / {int((y_tr==0).sum())} fail  "
              f"test={te_mask.sum()} rows / {int((y_te==0).sum())} fail) ──")

        for mname, clf in make_models().items():
            clf.fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            m = score(y_te, pred)
            results.setdefault(mname, []).append(m)
            print(f"   {mname:<12}  {fmt(m)}")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    print("\n" + "="*75)
    print(f"AGGREGATE — {K}-FOLD CV (mean ± std)")
    print("="*75)
    summary = {}
    for mname, folds in results.items():
        prec1s = [r["prec1"] for r in folds]
        lifts  = [r["prec1"] - r["base_rate"] for r in folds]
        prec0s = [r["prec0"] for r in folds]
        f1s    = [r["f1"]    for r in folds]
        fired  = [r["n_fired"] for r in folds]
        avoided= [r["n_avoided"] for r in folds]
        summary[mname] = dict(
            prec1_mean=np.mean(prec1s), prec1_std=np.std(prec1s),
            lift_mean=np.mean(lifts),   lift_std=np.std(lifts),
            prec0_mean=np.mean(prec0s), prec0_std=np.std(prec0s),
            f1_mean=np.mean(f1s),       f1_std=np.std(f1s),
        )
        print(f"\n  {mname}")
        print(f"    Success rate when fired : {np.mean(prec1s):.1%} ± {np.std(prec1s):.1%}"
              f"  (lift vs base: {np.mean(lifts):+.1%} ± {np.std(lifts):.1%})")
        print(f"    Failures correctly IDed  : {np.mean(prec0s):.1%} ± {np.std(prec0s):.1%}"
              f"  (when model says avoid, how often right?)")
        print(f"    F1                       : {np.mean(f1s):.2f} ± {np.std(f1s):.2f}")
        print(f"    Signals fired / fold     : {[r['n_fired'] for r in folds]}")
        print(f"    Failures avoided / fold  : {[r['n_avoided'] for r in folds]}")

    # ── In-sample reference ───────────────────────────────────────────────────
    print("\n" + "="*75)
    print("IN-SAMPLE (train=test) — shows overfit ceiling, do NOT use for selection")
    print("="*75)
    X_all = prep(df, ALL_FEATS)
    for mname, clf in make_models().items():
        clf.fit(X_all, y)
        pred = clf.predict(X_all)
        m = score(y, pred)
        gap = m["prec1"] - summary[mname]["prec1_mean"]
        print(f"  {mname:<12}  {fmt(m)}   overfit_gap={gap:+.1%}")

    # ── Best model decision tree rules ────────────────────────────────────────
    print("\n" + "="*75)
    print("DECISION TREE RULES (depth=4, full dataset) — deployable if-else logic")
    print("="*75)
    X_all = prep(df, ALL_FEATS)
    dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                 class_weight="balanced", random_state=42)
    dt.fit(X_all, y)
    print(export_text(dt, feature_names=list(X_all.columns)))

    # ── What the model avoids vs fires ───────────────────────────────────────
    print("="*75)
    print("WHAT THE MODEL FIRES ON vs AVOIDS (full dataset, DTree-d4)")
    print("="*75)
    pred_all = dt.predict(X_all)
    df["pred"] = pred_all
    print(f"\n  Fires (pred=1): {(pred_all==1).sum()} signals  "
          f"success={df[pred_all==1]['success'].mean():.1%}")
    print(f"  Avoids (pred=0): {(pred_all==0).sum()} skipped  "
          f"of which {int(((pred_all==0)&(y==0)).sum())} were genuine failures")
    print(f"\n  Baseline (fire everything): {base_rate:.1%}")
    print(f"  After DTree filter        : {df[pred_all==1]['success'].mean():.1%}  "
          f"({df[pred_all==1]['success'].mean() - base_rate:+.1%} lift)")

    print("\n  Breakdown by cross type (filtered signals):")
    fired_df = df[pred_all == 1]
    for ct, g in fired_df.groupby("cross_type"):
        print(f"    {ct}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\n  Breakdown by hour (filtered signals):")
    for h, g in fired_df.groupby("hour"):
        if len(g) >= 5:
            print(f"    {h}h: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")


if __name__ == "__main__":
    main()
