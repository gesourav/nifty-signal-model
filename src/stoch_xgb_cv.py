"""
Day-randomized K-Fold CV: XGBoost vs Decision Tree
===================================================
Randomizes at the TRADING DAY level, not the row level.
All crosses from the same day stay in the same fold — no intra-day leakage.
Each fold gets a representative mix of all market regimes across Jan-Apr.

Why not chronological splits:
  Each trading day has its own dynamics. Training only on Jan and testing
  on Feb means the model learns Jan's regime and fails when Feb is different.
  Random day assignment gives every fold a realistic mix of all regime types.
"""

import os
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

CSV = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/stoch_opts_extended.csv"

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


def score(y_true, y_pred, tb):
    cap = int((y_pred & (y_true == 1)).sum())
    sel = int(y_pred.sum())
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f = f1_score(y_true, y_pred, zero_division=0)
    return dict(cap=cap, sel=sel, tb=tb, prec=p, rec=r, f1=f)


def fmt(m):
    return (f"cap={m['cap']:2d}/{m['tb']:2d}  sel={m['sel']:3d}  "
            f"prec={m['prec']:.1%}  rec={m['rec']:.1%}  F1={m['f1']:.2f}")


def main():
    df = pd.read_csv(CSV)
    df["ts"]   = pd.to_datetime(df["ts"])
    df["date"] = df["date"].astype(str)
    df = df[df["dir_fwd180"].notna()].copy().reset_index(drop=True)
    y  = df["is_bigmove150"].astype(int)

    # ── Build day-level summary for fold assignment ───────────────────────────
    day_df = (df.groupby("date")
               .agg(n_rows=("is_bigmove150", "count"),
                    n_big=("is_bigmove150", "sum"))
               .reset_index())
    day_df["has_big"] = (day_df["n_big"] > 0).astype(int)

    n_days = len(day_df)
    n_big_moves = int(y.sum())
    print(f"Dataset : {len(df)} rows | {n_big_moves} big moves | {n_days} trading days")
    print(f"Big-move days: {int(day_df['has_big'].sum())} / {n_days}")
    print(f"Features: {len(ALL_FEATS)} ({len(STOCH)} stoch + {len(OPTS)} opts + {len(EMA)} ema)")

    # ── Stratified K-Fold on DAYS (stratify by has_big) ───────────────────────
    # Stratifying ensures each fold gets a proportional share of big-move days
    K = 5
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)
    day_folds = list(skf.split(day_df["date"], day_df["has_big"]))

    print(f"\nFold assignment: {K}-fold stratified by big-move day presence")
    print("(Each fold gets ~equal share of big-move days — no chronological bias)\n")
    for fi, (tr_idx, te_idx) in enumerate(day_folds):
        tr_big = int(day_df.iloc[tr_idx]["n_big"].sum())
        te_big = int(day_df.iloc[te_idx]["n_big"].sum())
        tr_days = int(day_df.iloc[tr_idx]["n_big"].count())
        te_days = int(day_df.iloc[te_idx]["n_big"].count())
        print(f"  Fold {fi+1}: train {tr_days} days ({tr_big} big moves) | "
              f"test {te_days} days ({te_big} big moves)")

    # ── Models ────────────────────────────────────────────────────────────────
    def make_models(pw):
        m = {
            "DTree-d4": DecisionTreeClassifier(
                max_depth=4, min_samples_leaf=5,
                class_weight="balanced", random_state=42),
            "RF-500": RandomForestClassifier(
                n_estimators=500, max_depth=6, min_samples_leaf=4,
                class_weight="balanced", random_state=42, n_jobs=-1),
        }
        if HAS_XGB:
            m["XGB-400"] = XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                scale_pos_weight=pw, random_state=42, n_jobs=-1,
                verbosity=0, eval_metric="logloss")
            m["XGB-shallow"] = XGBClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7, min_child_weight=8,
                scale_pos_weight=pw, random_state=42, n_jobs=-1,
                verbosity=0, eval_metric="logloss")
        return m

    results = {}

    print("=" * 75)
    print("FOLD RESULTS")
    print("=" * 75)

    for fi, (tr_day_idx, te_day_idx) in enumerate(day_folds):
        tr_dates = set(day_df.iloc[tr_day_idx]["date"])
        te_dates = set(day_df.iloc[te_day_idx]["date"])

        tr_mask = df["date"].isin(tr_dates)
        te_mask = df["date"].isin(te_dates)
        X_tr = prep(df[tr_mask], ALL_FEATS)
        y_tr = y[tr_mask]
        X_te = prep(df[te_mask], ALL_FEATS)
        y_te = y[te_mask]

        tb_te = int(y_te.sum())
        pw = float((y_tr == 0).sum()) / max(float((y_tr == 1).sum()), 1)

        print(f"\n── Fold {fi+1}  (train={tr_mask.sum()} rows/{int(y_tr.sum())} big  "
              f"test={te_mask.sum()} rows/{tb_te} big) ──")

        models = make_models(pw)
        for mname, clf in models.items():
            clf.fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            m = score(y_te, pred, tb_te)
            results.setdefault(mname, []).append(m)
            print(f"   {mname:14s}  {fmt(m)}")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print(f"AGGREGATE — {K}-FOLD CV (mean ± std)")
    print("=" * 75)
    summary = {}
    for mname, folds in results.items():
        precs = [r["prec"] for r in folds]
        recs  = [r["rec"]  for r in folds]
        f1s   = [r["f1"]   for r in folds]
        caps  = [r["cap"]  for r in folds]
        tots  = [r["tb"]   for r in folds]
        summary[mname] = dict(
            prec_mean=np.mean(precs), prec_std=np.std(precs),
            rec_mean=np.mean(recs),   rec_std=np.std(recs),
            f1_mean=np.mean(f1s),     f1_std=np.std(f1s),
            caps=caps, tots=tots,
        )
        print(f"\n  {mname}")
        print(f"    Precision : {np.mean(precs):.1%} ± {np.std(precs):.1%}")
        print(f"    Recall    : {np.mean(recs):.1%}  ± {np.std(recs):.1%}")
        print(f"    F1        : {np.mean(f1s):.2f}  ± {np.std(f1s):.2f}")
        print(f"    Captured  : {caps} of {tots}  (total {sum(caps)}/{sum(tots)})")

    # ── Head-to-head comparison ───────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("HEAD-TO-HEAD SUMMARY")
    print("=" * 75)
    print(f"{'Model':<16} {'Precision':>12} {'Recall':>12} {'F1':>8}")
    print("-" * 52)
    for mname, s in sorted(summary.items(), key=lambda x: -x[1]["f1_mean"]):
        print(f"{mname:<16} "
              f"{s['prec_mean']:.1%} ±{s['prec_std']:.1%}  "
              f"{s['rec_mean']:.1%} ±{s['rec_std']:.1%}  "
              f"{s['f1_mean']:.2f} ±{s['f1_std']:.2f}")

    # ── In-sample reference ───────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("IN-SAMPLE REFERENCE  (train=test, shows overfit — do NOT use for ranking)")
    print("=" * 75)
    pw_all = float((y == 0).sum()) / max(float((y == 1).sum()), 1)
    X_all  = prep(df, ALL_FEATS)
    for mname, clf in make_models(pw_all).items():
        clf.fit(X_all, y)
        pred = clf.predict(X_all)
        m = score(y, pred, int(y.sum()))
        gap = m["f1"] - summary[mname]["f1_mean"]
        print(f"  {mname:14s}  {fmt(m)}   overfit_gap={gap:+.2f}")


if __name__ == "__main__":
    main()
