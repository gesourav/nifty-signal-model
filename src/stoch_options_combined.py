"""
Combined Stochastic + Options Chain Model
==========================================
Takes the 2-min s60 cross dataset (stoch_bigmove_features.csv) and enriches
each cross with the options chain features that were validated in the previous
cascade model: iv_skew_slope, iv_skew, pe_av, ce_av, gex, dte, pcr_oi.

Then trains a combined decision tree / RF to see if options features improve
the 150pt big-move prediction over stoch-only.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# reuse build_features and load_full from regime_self_eval
sys.path.insert(0, os.path.dirname(__file__))
import importlib.util

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
STOCH_CSV = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/stoch_bigmove_features.csv"
OUT_DIR   = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"


# ── import build_features from regime_self_eval ───────────────────────────────
spec = importlib.util.spec_from_file_location(
    "regime_self_eval",
    os.path.join(os.path.dirname(__file__), "regime_self_eval.py")
)
rse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rse)
build_features = rse.build_features
rolling_regime  = rse.rolling_regime


def load_full(date_str):
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    df = pd.read_csv(path, low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.floor("1min")
    df = df.set_index("Timestamp").sort_index()
    return df.between_time("09:15", "15:30")


def get_opts_at(feat_df: pd.DataFrame, ts: pd.Timestamp) -> dict:
    """Look up the nearest-minute options features for a given timestamp."""
    if feat_df is None or feat_df.empty:
        return {}
    # snap to nearest minute in feat_df
    if ts in feat_df.index:
        row = feat_df.loc[ts]
    else:
        idx = feat_df.index.searchsorted(ts)
        idx = min(idx, len(feat_df) - 1)
        row = feat_df.iloc[idx]

    iv_sl = row.get("iv_skew_slope", np.nan)
    if isinstance(iv_sl, pd.Series):
        iv_sl = iv_sl.iloc[0]

    return {
        "iv_sl":       float(iv_sl) if not isinstance(iv_sl, float) else iv_sl,
        "iv_sk":       float(row.get("iv_skew", np.nan)),
        "pe_av":       float(row.get("pe_av", np.nan)),
        "ce_av":       float(row.get("ce_av", np.nan)),
        "gex":         float(row.get("gex", np.nan)),
        "dte":         float(row.get("dte", np.nan)),
        "pcr_oi":      float(row.get("pcr_oi", np.nan)),
        "strad_slope": float(row.get("strad_slope", np.nan)),
    }


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading stoch features …")
    stoch = pd.read_csv(STOCH_CSV)
    stoch["ts"] = pd.to_datetime(stoch["ts"])
    stoch["date"] = stoch["date"].astype(str)
    print(f"  {len(stoch)} crosses, {stoch['is_bigmove150'].sum()} big moves (≥150pts)")

    print("\nExtracting options features at each cross timestamp …")
    rows = []
    for date_str, grp in stoch.groupby("date"):
        try:
            raw = load_full(date_str)
            feat = build_features(raw)
        except Exception as e:
            feat = None

        for _, r in grp.iterrows():
            opts = get_opts_at(feat, r["ts"])

            # rolling regime: pos/neg pct of iv_slope in last 30 min
            pos_pct, neg_pct = np.nan, np.nan
            if feat is not None and "iv_skew_slope" in feat.columns:
                p, n = rolling_regime(feat["iv_skew_slope"], r["ts"], window=30)
                if p is not None:
                    pos_pct, neg_pct = p, n

            rows.append({**r.to_dict(), **opts, "pos_pct": pos_pct, "neg_pct": neg_pct})

    df = pd.DataFrame(rows)
    print(f"  Done. NaN in iv_sl: {df['iv_sl'].isna().sum()}")

    # ── Direction-adjust options features ────────────────────────────────────
    # For DOWN signals: pe_av and ce_av roles swap; iv_slope sign flips
    # Convention: positive = aligned with signal direction
    is_down = df["direction"] == "DOWN"

    # iv_slope: positive = fear building = bearish. For DOWN: positive is aligned, so keep as-is.
    # For UP: negative slope (fear deflating) = bullish, so flip sign.
    df["iv_sl_dir"] = np.where(is_down, df["iv_sl"], -df["iv_sl"])

    # pe_av: high pe_av = puts elevated = bearish. For DOWN: high is aligned. For UP: flip.
    df["pe_av_dir"] = np.where(is_down, df["pe_av"], 1 - df["pe_av"])

    # ce_av: high ce_av = calls elevated = bullish. For UP: high is aligned. For DOWN: flip.
    df["ce_av_dir"] = np.where(is_down, 1 - df["ce_av"], df["ce_av"])

    # iv_sk: iv_skew = PE_IV - CE_IV. Positive = puts more expensive = bearish.
    # For DOWN: high skew is aligned. For UP: low (or negative) is aligned.
    df["iv_sk_dir"] = np.where(is_down, df["iv_sk"], -df["iv_sk"])

    # GEX: positive = dealer net long gamma = range-bound (suppresses big moves).
    # Negative GEX = reflexive = big moves more likely. So: negate for all.
    df["gex_neg"]   = -df["gex"] / 1e6   # scale to millions for readability

    sub = df[df["dir_fwd180"].notna()].copy()
    for col in ["s9_bouncing", "s14_bouncing"]:
        sub[col] = sub[col].astype(int)
    y = sub["is_bigmove150"].astype(int)
    total_big = y.sum()
    print(f"\nUsable rows: {len(sub)}, big moves: {total_big}")

    # ── Feature sets ─────────────────────────────────────────────────────────
    STOCH_FEATS = [
        "s9_dir", "s14_dir", "s40_dir",
        "s9_d3_dir", "s14_d3_dir", "s40_d3_dir",
        "s9_d1_dir", "s14_d1_dir",
        "s9_bouncing", "s14_bouncing",
        "cascade_70", "cascade_50",
        "level_code", "hour", "prior_s60_dir",
    ]
    OPTS_FEATS = [
        "iv_sl_dir", "iv_sk_dir", "pe_av_dir", "ce_av_dir",
        "gex_neg", "pcr_oi", "strad_slope", "dte",
        "pos_pct", "neg_pct",
    ]
    ALL_FEATS = STOCH_FEATS + OPTS_FEATS

    def prep_X(feats):
        X = sub[feats].copy()
        return X.fillna(X.median())

    def eval_rule(name, mask, y_true=y, tb=total_big):
        sel = mask.sum(); cap = (mask & (y_true == 1)).sum()
        prec = cap/sel if sel else 0; rec = cap/tb if tb else 0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0
        print(f"  {name:60s}  sel={sel:3d}  cap={cap:2d}/{tb}  prec={prec:.1%}  rec={rec:.1%}  F1={f1:.2f}")

    # ── 1. Stoch-only tree (baseline) ─────────────────────────────────────────
    print("\n" + "="*70)
    print("BASELINE: Stoch-only Decision Tree (depth=4)")
    print("="*70)
    Xs = prep_X(STOCH_FEATS)
    dt_s = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                   class_weight="balanced", random_state=42)
    dt_s.fit(Xs, y)
    pred_s = dt_s.predict(Xs)
    print(classification_report(y, pred_s, target_names=["No", "Big≥150"]))

    # ── 2. Options-only tree ──────────────────────────────────────────────────
    sub_valid = sub[sub["iv_sl"].notna()]
    y_valid   = y[sub_valid.index]
    print("="*70)
    print(f"Options-only Decision Tree (depth=4)  [{len(sub_valid)} rows with iv_sl]")
    print("="*70)
    Xo = sub_valid[OPTS_FEATS].fillna(sub_valid[OPTS_FEATS].median())
    dt_o = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                   class_weight="balanced", random_state=42)
    dt_o.fit(Xo, y_valid)
    print(export_text(dt_o, feature_names=OPTS_FEATS))
    print(classification_report(y_valid, dt_o.predict(Xo), target_names=["No", "Big≥150"]))

    # ── 3. Combined tree ──────────────────────────────────────────────────────
    print("="*70)
    print("COMBINED: Stoch + Options Decision Tree (depth=4)")
    print("="*70)
    Xc = prep_X(ALL_FEATS)
    dt_c = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                   class_weight="balanced", random_state=42)
    dt_c.fit(Xc, y)
    print(export_text(dt_c, feature_names=ALL_FEATS))
    pred_c = dt_c.predict(Xc)
    print(classification_report(y, pred_c, target_names=["No", "Big≥150"]))

    # ── 4. Combined RF + importance ───────────────────────────────────────────
    print("="*70)
    print("COMBINED: Random Forest — Feature Importance")
    print("="*70)
    rf = RandomForestClassifier(n_estimators=400, max_depth=6,
                                 min_samples_leaf=4, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    rf.fit(Xc, y)
    imp = pd.Series(rf.feature_importances_, index=ALL_FEATS).sort_values(ascending=False)
    print(imp.to_string())
    print()
    print(classification_report(y, rf.predict(Xc), target_names=["No", "Big≥150"]))

    # ── 5. Manual rules with options gates ────────────────────────────────────
    print("="*70)
    print("MANUAL RULES — adding options gates to best stoch rules")
    print("="*70)
    print()

    # Stoch-only best rules (reference)
    r7 = (sub['s9_dir']>60)&(sub['s14_dir']>60)&(sub['s40_d3_dir']>-10)&(sub['s9_bouncing']==0)
    r8 = r7 & (sub['prior_s60_dir']<50)
    print("REFERENCE (stoch-only):")
    eval_rule("R7  s9>60, s14>60, s40_d3>-10, !bounce", r7)
    eval_rule("R8  R7 + prior_s60<50", r8)

    print()
    print("OPTIONS GATE ALONE:")
    # iv_slope aligned (directionally)
    iv_aligned = sub["iv_sl_dir"] > 0.10
    eval_rule("iv_sl_dir > 0.10 (slope aligned with signal)", iv_aligned)

    iv_strong = sub["iv_sl_dir"] > 0.15
    eval_rule("iv_sl_dir > 0.15 (strong slope)", iv_strong)

    pe_aligned = sub["pe_av_dir"] > 0.40
    eval_rule("pe_av_dir > 0.40 (conviction side elevated)", pe_aligned)

    print()
    print("R7 + OPTIONS GATES:")
    eval_rule("R7 + iv_sl_dir > 0.10", r7 & iv_aligned)
    eval_rule("R7 + iv_sl_dir > 0.15", r7 & iv_strong)
    eval_rule("R7 + pe_av_dir > 0.40", r7 & pe_aligned)
    eval_rule("R7 + iv_sl_dir>0.10 + pe_av_dir>0.40", r7 & iv_aligned & pe_aligned)

    print()
    print("R8 + OPTIONS GATES:")
    eval_rule("R8 + iv_sl_dir > 0.10", r8 & iv_aligned)
    eval_rule("R8 + iv_sl_dir > 0.15", r8 & iv_strong)
    eval_rule("R8 + pe_av_dir > 0.40", r8 & pe_aligned)
    eval_rule("R8 + iv_sl_dir>0.10 + pe_av_dir>0.40", r8 & iv_aligned & pe_aligned)

    print()
    print("TWO-REGIME + OPTIONS GATES:")
    rA = (sub['s9_dir']>65)&(sub['s14_dir']>65)&(sub['s40_dir']>50)&(sub['s9_bouncing']==0)
    rB = (sub['s9_dir']>60)&(sub['s14_dir']>55)&(sub['s40_dir']<50)&(sub['s9_bouncing']==0)
    combined_2r = rA | rB
    eval_rule("RegA OR RegB (stoch only)",   combined_2r)
    eval_rule("(RegA OR RegB) + iv_sl>0.10", combined_2r & iv_aligned)
    eval_rule("(RegA OR RegB) + iv_sl>0.15", combined_2r & iv_strong)
    eval_rule("(RegA OR RegB) + iv_sl>0.10 + prior<50",
              combined_2r & iv_aligned & (sub['prior_s60_dir']<50))

    # ── 6. Sweep iv_sl thresholds to find optimal gate ────────────────────────
    print()
    print("="*70)
    print("SWEEP: iv_sl_dir threshold impact on R7")
    print("="*70)
    for thresh in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        mask = r7 & (sub["iv_sl_dir"] > thresh)
        sel=mask.sum(); cap=(mask&(y==1)).sum()
        if sel==0: continue
        prec=cap/sel; rec=cap/total_big
        f1=2*prec*rec/(prec+rec) if (prec+rec) else 0
        print(f"  iv_sl_dir > {thresh:.2f}  sel={sel:3d}  cap={cap:2d}/{total_big}  prec={prec:.1%}  rec={rec:.1%}  F1={f1:.2f}")

    print()
    print("="*70)
    print("WHAT THE OPTIONS FEATURES ADD — big move hit rate by iv_sl_dir bucket")
    print("="*70)
    sub["iv_sl_dir_bucket"] = pd.cut(sub["iv_sl_dir"],
                                      bins=[-np.inf, -0.20, -0.10, 0.0, 0.10, 0.20, np.inf],
                                      labels=["<-0.2","-0.2→-0.1","-0.1→0","0→0.1","0.1→0.2",">0.2"])
    tbl = sub.groupby("iv_sl_dir_bucket", observed=True).apply(
        lambda g: pd.Series({"n": len(g), "big_move_rate": (y[g.index]==1).mean()}),
        include_groups=False
    )
    print(tbl.to_string())

    # Save enriched CSV
    out_path = os.path.join(OUT_DIR, "stoch_opts_combined.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved enriched dataset: {out_path}")


if __name__ == "__main__":
    main()
