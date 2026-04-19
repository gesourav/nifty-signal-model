"""
Layer 1 v2 — TWO-STAGE classifier.

Stage 1 (gate):  TREND vs NON_TREND       — decide whether to trade at all
Stage 2 (direction): UP vs DOWN on TREND days only

Evaluation: a day gets a trade signal iff Stage 1 says TREND (with conf ≥ τ₁)
AND Stage 2 says UP or DOWN.  Accuracy is measured on those trade-signal days.

Stratification: IV regime × DTE (same as single-stage) across both stages.
Fold assignments are shared so a day used for training in Stage 1 cannot be
tested in Stage 2 from the same fold.
"""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
PANEL_PATH = os.path.join(OUT_DIR, "morning_panel.parquet")
SUM_PATH   = os.path.join(OUT_DIR, "daily_summary.parquet")
REPORT     = os.path.join(OUT_DIR, "13_layer1_two_stage.md")

FEATURES = [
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


def build_stage1_target(df):
    """TREND family → 1, else 0."""
    return df["label"].apply(lambda l: 1 if isinstance(l, str) and "TREND" in l else 0)


def build_stage2_target(df):
    """UP family → 1, DOWN family → 0; NON_TREND rows are NaN (masked out)."""
    out = []
    for lab, net in zip(df["label"], df["day_net"]):
        if not isinstance(lab, str):
            out.append(np.nan); continue
        if "TREND_UP" in lab and net > 0:
            out.append(1)
        elif "TREND_DOWN" in lab and net < 0:
            out.append(0)
        else:
            out.append(np.nan)
    return pd.Series(out, index=df.index)


def build_strata(df, daily_sum):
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


def fit_xgb(X_tr, y_tr, num_class: int, binary: bool = True):
    if binary:
        m = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss",
            random_state=42, verbosity=0, n_jobs=-1,
        )
    else:
        m = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            objective="multi:softprob", eval_metric="mlogloss",
            num_class=num_class,
            random_state=42, verbosity=0, n_jobs=-1,
        )
    m.fit(X_tr, y_tr)
    return m


def main():
    panel = pd.read_parquet(PANEL_PATH)
    panel["date"] = pd.to_datetime(panel["date"])
    summary = pd.read_parquet(SUM_PATH)
    summary["date"] = pd.to_datetime(summary["date"])

    panel = panel.dropna(subset=["label"]).reset_index(drop=True)
    panel["trend"] = build_stage1_target(panel)
    panel["direction"] = build_stage2_target(panel)
    panel["stratum"] = build_strata(panel, summary)
    panel["time_to_first_vwap_touch"] = panel["time_to_first_vwap_touch"].fillna(75)
    panel = panel.dropna(subset=[c for c in FEATURES if c != "time_to_first_vwap_touch"], how="any").reset_index(drop=True)

    print(f"Rows: {len(panel)}")
    print(f"TREND count: {panel['trend'].sum()} / {len(panel)}")
    print(f"Within TREND — UP: {(panel['direction']==1).sum()}, DOWN: {(panel['direction']==0).sum()}")

    X = panel[FEATURES].values
    y_trend = panel["trend"].values.astype(int)
    y_dir   = panel["direction"].values  # may contain NaN for non-trend
    strata  = panel["stratum"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    per_fold = []
    all_date = []
    all_true_trend = []
    all_pred_trend = []
    all_prob_trend = []
    all_true_dir   = []
    all_pred_dir   = []
    all_prob_dir   = []
    feat_imp_s1 = defaultdict(list)
    feat_imp_s2 = defaultdict(list)

    for fold_id, (tr, te) in enumerate(skf.split(X, strata), 1):
        # ── Stage 1: TREND gate ───────────────────────────────────────────────
        m1 = fit_xgb(X[tr], y_trend[tr], num_class=2, binary=True)
        p1 = m1.predict(X[te])
        prob1 = m1.predict_proba(X[te])[:, 1]    # P(TREND)
        for f, v in zip(FEATURES, m1.feature_importances_):
            feat_imp_s1[f].append(float(v))

        # ── Stage 2: direction, trained only on TREND days in train fold ────
        tr_trend_mask = (y_trend[tr] == 1) & (~np.isnan(y_dir[tr]))
        X2_tr = X[tr][tr_trend_mask]
        y2_tr = y_dir[tr][tr_trend_mask].astype(int)

        if len(np.unique(y2_tr)) < 2:
            # fallback: majority class only
            p2 = np.full(len(te), int(np.round(y2_tr.mean())))
            prob2 = np.full(len(te), 0.5)
        else:
            m2 = fit_xgb(X2_tr, y2_tr, num_class=2, binary=True)
            p2 = m2.predict(X[te])
            prob2 = m2.predict_proba(X[te])[:, 1]   # P(UP)
            for f, v in zip(FEATURES, m2.feature_importances_):
                feat_imp_s2[f].append(float(v))

        y2_te = y_dir[te]   # may have NaN

        per_fold.append(dict(
            fold=fold_id, n_test=len(te),
            s1_acc=accuracy_score(y_trend[te], p1),
            s1_f1 =f1_score(y_trend[te], p1, zero_division=0),
            s1_precision=precision_recall_fscore_support(y_trend[te], p1, labels=[1], zero_division=0)[0][0],
            s1_recall  =precision_recall_fscore_support(y_trend[te], p1, labels=[1], zero_division=0)[1][0],
        ))

        all_date.extend(panel["date"].iloc[te].values.tolist())
        all_true_trend.extend(y_trend[te].tolist())
        all_pred_trend.extend(p1.tolist())
        all_prob_trend.extend(prob1.tolist())
        all_true_dir.extend(y2_te.tolist())
        all_pred_dir.extend(p2.tolist())
        all_prob_dir.extend(prob2.tolist())

    per_fold_df = pd.DataFrame(per_fold)

    # ── Combined trade-signal evaluation ─────────────────────────────────────
    # A trade signal fires when:
    #   Stage 1 P(TREND) >= τ₁   AND   Stage 2 P(UP) is either >= τ₂_up or <= (1-τ₂_up)
    # We only count days where the fired direction matches the true direction.

    df_eval = pd.DataFrame(dict(
        date     = all_date,
        trend_tr = all_true_trend,
        trend_pr = all_pred_trend,
        p_trend  = all_prob_trend,
        dir_tr   = all_true_dir,
        dir_pr   = all_pred_dir,
        p_up     = all_prob_dir,
    ))
    # actual direction for evaluation
    df_eval["true_dir_label"] = np.where(df_eval["dir_tr"] == 1, "UP",
                                  np.where(df_eval["dir_tr"] == 0, "DOWN", "NO_TRADE"))

    grid_rows = []
    for tau1 in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        for tau2 in (0.50, 0.55, 0.60, 0.65, 0.70):
            # gate: P(TREND) >= tau1
            gate = df_eval["p_trend"] >= tau1
            # direction fires if P(UP) >= tau2 (UP signal) or P(UP) <= 1-tau2 (DOWN signal)
            up_fire   = gate & (df_eval["p_up"] >= tau2)
            down_fire = gate & (df_eval["p_up"] <= 1 - tau2)
            fire = up_fire | down_fire
            if fire.sum() == 0:
                grid_rows.append(dict(tau_trend=tau1, tau_dir=tau2, n=0, coverage_pct=0.0, acc=np.nan))
                continue
            # For a fired day, we predict UP if up_fire else DOWN
            pred_dir = np.where(up_fire, 1, 0)
            # correct if true dir matches prediction AND the day was actually a trend day
            correct = (df_eval["dir_tr"].values == pred_dir) & (df_eval["trend_tr"].values == 1)
            correct_fire = correct & fire
            acc = correct_fire.sum() / fire.sum()
            grid_rows.append(dict(
                tau_trend=tau1, tau_dir=tau2,
                n=int(fire.sum()),
                coverage_pct=round(fire.mean() * 100, 1),
                acc=round(acc, 3),
            ))

    grid_df = pd.DataFrame(grid_rows)

    # Best operating points
    best_80cov = grid_df[grid_df["coverage_pct"].between(55, 70)].sort_values("acc", ascending=False).head(3)
    best_acc   = grid_df.sort_values("acc", ascending=False).head(5)

    # Confusion matrix at a reasonable operating point (tau1=0.5, tau2=0.6)
    mask_base = (df_eval["p_trend"] >= 0.5) & ((df_eval["p_up"] >= 0.6) | (df_eval["p_up"] <= 0.4))
    preds_base = np.where(df_eval["p_up"] >= 0.6, "UP",
                  np.where(df_eval["p_up"] <= 0.4, "DOWN", "NO_TRADE"))
    true_base  = df_eval["true_dir_label"].values
    cm_df = pd.crosstab(
        pd.Series(true_base[mask_base], name="true"),
        pd.Series(preds_base[mask_base], name="pred"),
    )

    # Feature importances
    fi_s1 = pd.DataFrame({
        "feature": list(feat_imp_s1.keys()),
        "mean_importance": [round(np.mean(v), 4) for v in feat_imp_s1.values()],
    }).sort_values("mean_importance", ascending=False)
    fi_s2 = pd.DataFrame({
        "feature": list(feat_imp_s2.keys()),
        "mean_importance": [round(np.mean(v), 4) for v in feat_imp_s2.values()],
    }).sort_values("mean_importance", ascending=False)

    # ── Report ───────────────────────────────────────────────────────────────
    lines = ["# Layer 1 v2 — Two-Stage Classifier\n"]
    lines.append(f"- Days: **{len(panel)}**")
    lines.append(f"- Stage 1 positive (TREND): {panel['trend'].sum()} / {len(panel)} ({panel['trend'].mean()*100:.1f}%)")
    lines.append(f"- Stage 2 positive (UP within TREND): {(panel['direction']==1).sum()}\n")

    lines.append("## Stage-1 per-fold (TREND vs NON_TREND)\n")
    lines.append(per_fold_df.round(3).to_markdown(index=False) + "\n")
    lines.append(f"\n- Mean accuracy: **{per_fold_df['s1_acc'].mean():.3f}** ± {per_fold_df['s1_acc'].std():.3f}")
    lines.append(f"- Mean F1 (TREND class): **{per_fold_df['s1_f1'].mean():.3f}**\n")

    lines.append("## Combined trade-signal grid (τ_trend × τ_dir)\n")
    lines.append("For each threshold combo: n=days fired, coverage_pct, acc=fraction where trade direction was correct.\n")
    pivot = grid_df.pivot(index="tau_trend", columns="tau_dir", values="acc")
    cov   = grid_df.pivot(index="tau_trend", columns="tau_dir", values="coverage_pct")
    lines.append("\n### Accuracy\n")
    lines.append(pivot.round(3).to_markdown() + "\n")
    lines.append("\n### Coverage %\n")
    lines.append(cov.round(1).to_markdown() + "\n")

    lines.append("\n## Best operating points by accuracy\n")
    lines.append(best_acc.to_markdown(index=False) + "\n")
    lines.append("\n## Best operating points in 55–70% coverage band\n")
    lines.append(best_80cov.to_markdown(index=False) + "\n")

    lines.append("\n## Confusion at τ_trend=0.5, τ_dir=0.6\n")
    lines.append(cm_df.to_markdown() + "\n")

    lines.append("\n## Stage-1 feature importance\n")
    lines.append(fi_s1.head(15).to_markdown(index=False) + "\n")
    lines.append("\n## Stage-2 feature importance (direction on TREND days)\n")
    lines.append(fi_s2.head(15).to_markdown(index=False) + "\n")

    with open(REPORT, "w") as f:
        f.write("\n".join(lines))

    print(f"\nWrote {REPORT}")
    print(f"Stage 1 mean accuracy: {per_fold_df['s1_acc'].mean():.3f} ± {per_fold_df['s1_acc'].std():.3f}")
    print(f"\nBest accuracy operating points:\n{best_acc.to_string(index=False)}")
    print(f"\nBest 55-70% coverage:\n{best_80cov.to_string(index=False)}")


if __name__ == "__main__":
    main()
