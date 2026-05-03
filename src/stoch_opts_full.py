"""
Full Combined Model — Stochastic + All Validated Options Features
=================================================================
Adds every validated feature from .claude/research docs:
  - GEX × Skew quadrant (A/B/C/D) at each cross
  - DTE-normalised straddle z-score + panic_vol guard (z > 2.5)
  - spread_vd (OI-weighted VWAP-distance spread, continuous conviction)
  - spread_vd_slope (5-min slope — early exhaustion signal)
  - ce_deep_otm_vd (most sensitive OTM bucket)
  - Smoothed ce_av_5m / pe_av_5m (rolling 3-min mean — avoids single-candle spikes)
  - OTM PE OI delta 5m (puts closing = fear peaked)
  - PCR extreme (> 1.8 = fear exhausted)
  - iv_skew 15-min slope (skew velocity, 30–45 min lead)
  - Rangebound detector (flip_count_30m, spot_range_30m)
  - All original stoch features (s9_dir, s14_dir, s40_dir, cascade, prior_s60_dir, …)
"""

import os, sys, importlib.util
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
STOCH_CSV = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/stoch_bigmove_features.csv"
OUT_DIR   = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"

# DTE-specific straddle stats (median, std) from straddle_dte_regime_ranges.md
DTE_STRADDLE_STATS = {
    0: (0.439, 0.229), 1: (0.661, 0.484), 2: (0.773, 0.360),
    3: (0.954, 0.487), 4: (0.897, 0.436), 5: (1.025, 0.608),
    6: (1.055, 0.440),
}
# GEX×Skew quadrant: STEEP when iv_skew > 2.0
SKEW_STEEP_THRESH = 2.0
PANIC_VOL_Z       = 2.5
OTM_PUT_LO, OTM_PUT_HI = 50, 300   # pts OTM for OTM-PE-OI-delta

# ── per-day feature builder ───────────────────────────────────────────────────

def load_raw(date_str):
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    df = pd.read_csv(path, low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.floor("1min")
    df = df.set_index("Timestamp").sort_index()
    return df.between_time("09:15", "15:30")


def build_full_features(df):
    """Return a per-minute DataFrame with every validated feature."""
    spot_ts = df.groupby(level=0)["underlying_price"].mean()

    # rolling accumulators for session VWAP (ce_av / pe_av)
    ce_rv, ce_rp, pe_rv, pe_rp = {}, {}, {}, {}

    rows = {}
    for ts in sorted(df.index.unique()):
        grp = df.loc[ts]
        if isinstance(grp, pd.Series):
            grp = grp.to_frame().T
        sp = spot_ts.get(ts, np.nan)
        if np.isnan(sp):
            continue
        ce = grp[grp["type"] == "CE"]
        pe = grp[grp["type"] == "PE"]
        if len(ce) == 0 or len(pe) == 0:
            continue

        r = {"spot": sp}

        # ── DTE ───────────────────────────────────────────────────────────────
        dte = np.nan
        if "expiry_date" in grp.columns:
            try:
                exp = pd.to_datetime(grp["expiry_date"].iloc[0])
                dte = (exp - ts.normalize()).days
            except:
                pass
        r["dte"] = dte

        # ── OI-weighted IV & PCR ──────────────────────────────────────────────
        ce_oi = ce["oi"].sum(); pe_oi = pe["oi"].sum()
        iv_skew = np.nan; pcr_oi = np.nan
        if ce_oi > 0 and pe_oi > 0:
            ce_iv = (ce["implied_volatility"] * ce["oi"]).sum() / ce_oi
            pe_iv = (pe["implied_volatility"] * pe["oi"]).sum() / pe_oi
            iv_skew = pe_iv - ce_iv
            pcr_oi  = pe_oi / ce_oi
        r["iv_skew"] = iv_skew
        r["pcr_oi"]  = pcr_oi

        # ── GEX ───────────────────────────────────────────────────────────────
        gex = 0.0
        if "gamma" in ce.columns:
            gex += (ce["gamma"] * ce["oi"] * 100).sum()
            gex -= (pe["gamma"] * pe["oi"] * 100).sum()
        r["gex"] = gex

        # ── GEX × Skew quadrant ───────────────────────────────────────────────
        gex_pos   = gex > 0
        skew_steep = (not np.isnan(iv_skew)) and (iv_skew > SKEW_STEEP_THRESH)
        if gex_pos and not skew_steep:
            quad = 0   # A: range — suppress all
        elif gex_pos and skew_steep:
            quad = 1   # B: TRAP — suppress bull
        elif not gex_pos and skew_steep:
            quad = 2   # C: CRASH amplifier — suppress bull
        else:
            quad = 3   # D: stealth — both ok, raise threshold
        r["quadrant"] = quad
        r["is_quad_A"] = int(quad == 0)
        r["is_quad_C"] = int(quad == 2)
        r["gex_pos"]   = int(gex_pos)

        # ── ATM straddle + DTE-normalised z-score ────────────────────────────
        straddle = np.nan
        try:
            ci = (ce["strike"] - sp).abs().values.argmin()
            pi = (pe["strike"] - sp).abs().values.argmin()
            straddle = float(ce.iloc[ci]["last_price"]) + float(pe.iloc[pi]["last_price"])
        except:
            pass
        r["straddle"] = straddle
        straddle_pct = (straddle / sp * 100) if (not np.isnan(straddle) and sp > 0) else np.nan
        r["straddle_pct"] = straddle_pct
        strad_z = np.nan
        if not np.isnan(straddle_pct) and not np.isnan(dte):
            mu, sigma = DTE_STRADDLE_STATS.get(int(min(dte, 6)), (1.0, 0.5))
            strad_z = (straddle_pct - mu) / sigma
        r["straddle_z"] = strad_z
        r["panic_vol"]  = int((not np.isnan(strad_z)) and strad_z > PANIC_VOL_Z)

        # ── Session-VWAP ce_av / pe_av (accumulated across time) ─────────────
        ca = 0
        for _, row in ce.iterrows():
            s = row["strike"]; v = float(row.get("volume", 0) or 0); p = float(row["last_price"])
            ce_rv[s] = ce_rv.get(s, 0) + v
            ce_rp[s] = ce_rp.get(s, 0) + p * v
            if ce_rv[s] > 0 and p > ce_rp[s] / ce_rv[s]:
                ca += 1
        pa = 0
        for _, row in pe.iterrows():
            s = row["strike"]; v = float(row.get("volume", 0) or 0); p = float(row["last_price"])
            pe_rv[s] = pe_rv.get(s, 0) + v
            pe_rp[s] = pe_rp.get(s, 0) + p * v
            if pe_rv[s] > 0 and p > pe_rp[s] / pe_rv[s]:
                pa += 1
        r["ce_av"] = ca / max(len(ce), 1)
        r["pe_av"] = pa / max(len(pe), 1)

        # ── spread_vd (VWAP distance spread — OI-weighted) ───────────────────
        # Uses CSV's average_price column (exchange VWAP); falls back to 0 if absent
        spread_vd = np.nan; ce_deep_otm_vd = np.nan
        if "average_price" in ce.columns and "average_price" in pe.columns:
            try:
                ce2 = ce.copy(); pe2 = pe.copy()
                ce2 = ce2[ce2["average_price"] > 0]
                pe2 = pe2[pe2["average_price"] > 0]
                if len(ce2) > 0 and len(pe2) > 0:
                    ce2["vd"] = (ce2["last_price"] - ce2["average_price"]) / ce2["average_price"]
                    pe2["vd"] = (pe2["last_price"] - pe2["average_price"]) / pe2["average_price"]
                    ce_wt = (ce2["vd"] * ce2["oi"]).sum() / ce2["oi"].sum()
                    pe_wt = (pe2["vd"] * pe2["oi"]).sum() / pe2["oi"].sum()
                    spread_vd = float(ce_wt - pe_wt)
                    # deep OTM CE bucket: CE strikes > 100pts OTM
                    ce_otm = ce2[ce2["strike"] - sp > 100]
                    if len(ce_otm) > 0:
                        ce_deep_otm_vd = float(ce_otm["vd"].mean())
            except:
                pass
        r["spread_vd"]      = spread_vd
        r["ce_deep_otm_vd"] = ce_deep_otm_vd

        # ── OTM PE OI (for delta computation later) ───────────────────────────
        pe_otm = pe[(sp - pe["strike"]).between(OTM_PUT_LO, OTM_PUT_HI)]
        r["otm_pe_oi"] = float(pe_otm["oi"].sum())

        rows[ts] = r

    feat = pd.DataFrame(rows).T
    feat.index = pd.to_datetime(feat.index)

    # ── Rolling / lagged features ─────────────────────────────────────────────
    feat["iv_skew_slope_5m"]  = feat["iv_skew"].diff(5)
    feat["iv_skew_slope_15m"] = feat["iv_skew"].diff(15)
    feat["straddle_slope_5m"] = feat["straddle"].diff(5)
    feat["otm_pe_oi_delta_5m"] = feat["otm_pe_oi"].diff(5)

    # smoothed ce_av / pe_av (3-min rolling mean)
    feat["ce_av_3m"] = feat["ce_av"].rolling(3, min_periods=1).mean()
    feat["pe_av_3m"] = feat["pe_av"].rolling(3, min_periods=1).mean()

    # spread_vd slope (5-min)
    feat["spread_vd_slope"] = feat["spread_vd"].rolling(5, min_periods=2).mean().diff(5)

    # rangebound: ce_av > 0.5 flip count in last 30 min
    def flip_count_30(s):
        if len(s) < 2: return 0
        crosses = (s > 0.5).astype(int)
        return int(crosses.diff().abs().sum())
    feat["flip_count_30m"] = feat["ce_av"].rolling(30, min_periods=5).apply(flip_count_30, raw=False)
    feat["spot_range_30m"]  = feat["spot"].rolling(30, min_periods=5).apply(lambda x: x.max()-x.min(), raw=True)
    feat["rangebound"] = ((feat["flip_count_30m"] >= 4) & (feat["spot_range_30m"] < 100)).astype(int)

    # ── EMA features (on 1-min spot) ─────────────────────────────────────────
    feat["ema9"]  = feat["spot"].ewm(span=9,  adjust=False).mean()
    feat["ema20"] = feat["spot"].ewm(span=20, adjust=False).mean()
    feat["ema50"] = feat["spot"].ewm(span=50, adjust=False).mean()
    feat["ema9_dist"]   = (feat["spot"] - feat["ema9"])  / feat["spot"] * 100
    feat["ema20_dist"]  = (feat["spot"] - feat["ema20"]) / feat["spot"] * 100
    feat["ema50_dist"]  = (feat["spot"] - feat["ema50"]) / feat["spot"] * 100
    feat["ema20_slope"] = feat["ema20"].diff(5) / feat["ema20"] * 100   # % change over 5 min
    feat["above_ema20"] = (feat["spot"] > feat["ema20"]).astype(int)
    feat["above_ema50"] = (feat["spot"] > feat["ema50"]).astype(int)
    # ema9 vs ema20 spread: positive = short-term momentum up
    feat["ema9_20_spread"] = (feat["ema9"] - feat["ema20"]) / feat["spot"] * 100

    return feat


def lookup(feat_df, ts):
    """Return features at nearest minute to ts."""
    if feat_df is None or feat_df.empty:
        return {}
    if ts in feat_df.index:
        row = feat_df.loc[ts]
    else:
        idx = feat_df.index.searchsorted(ts)
        idx = min(idx, len(feat_df) - 1)
        row = feat_df.iloc[idx]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row.to_dict()


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading stoch features …")
    stoch = pd.read_csv(STOCH_CSV)
    stoch["ts"]   = pd.to_datetime(stoch["ts"])
    stoch["date"] = stoch["date"].astype(str)
    print(f"  {len(stoch)} crosses | {stoch['is_bigmove150'].sum()} big moves")

    print("Computing full options feature set per day …")
    enriched = []
    for date_str, grp in stoch.groupby("date"):
        try:
            raw  = load_raw(date_str)
            feat = build_full_features(raw)
        except Exception as e:
            feat = None

        for _, r in grp.iterrows():
            opts = lookup(feat, r["ts"]) if feat is not None else {}
            enriched.append({**r.to_dict(), **opts})

    df = pd.DataFrame(enriched)
    print(f"  Done. Rows: {len(df)}")

    # ── Direction-adjust all options features ────────────────────────────────
    # Convention: higher value = MORE aligned with signal direction
    is_down = (df["direction"] == "DOWN")

    # iv_slope: positive = fear rising = bear. For DOWN keep; for UP flip.
    df["iv_sl_5m_dir"]  = np.where(is_down,  df["iv_skew_slope_5m"],  -df["iv_skew_slope_5m"])
    df["iv_sl_15m_dir"] = np.where(is_down,  df["iv_skew_slope_15m"], -df["iv_skew_slope_15m"])

    # iv_skew level: high = puts more expensive = bear. For DOWN keep; for UP flip.
    df["iv_sk_dir"] = np.where(is_down, df["iv_skew"], -df["iv_skew"])

    # pe_av: high = puts bid = bear. For DOWN keep; for UP flip.
    df["pe_av_dir"]    = np.where(is_down, df["pe_av"],    1 - df["pe_av"])
    df["pe_av_3m_dir"] = np.where(is_down, df["pe_av_3m"], 1 - df["pe_av_3m"])

    # ce_av: high = calls bid = bull. For UP keep; for DOWN flip.
    df["ce_av_dir"]    = np.where(is_down, 1 - df["ce_av"],    df["ce_av"])
    df["ce_av_3m_dir"] = np.where(is_down, 1 - df["ce_av_3m"], df["ce_av_3m"])

    # spread_vd: positive = CE above VWAP = bull. For UP keep; for DOWN flip.
    df["spread_vd_dir"]       = np.where(is_down, -df["spread_vd"],       df["spread_vd"])
    df["spread_vd_slope_dir"] = np.where(is_down, -df["spread_vd_slope"], df["spread_vd_slope"])
    df["ce_deep_otm_vd_dir"]  = np.where(is_down, -df["ce_deep_otm_vd"],  df["ce_deep_otm_vd"])

    # OTM PE OI delta: rising = more puts = bear. For DOWN keep; for UP flip.
    df["otm_pe_oi_delta_dir"] = np.where(is_down, df["otm_pe_oi_delta_5m"], -df["otm_pe_oi_delta_5m"])

    # straddle slope: rising straddle = more vol = uncertainty. Negative for everyone (suppress).
    df["strad_slope_dir"] = -df["straddle_slope_5m"].abs()  # expanding straddle = bad for conviction

    # GEX: negative GEX = amplifying = big moves likely. Use gex_neg = -gex scaled.
    df["gex_neg_m"]  = -df["gex"] / 1e6

    # EMA: positive dist = spot above EMA = bullish. For UP keep; for DOWN flip.
    df["ema9_dist_dir"]    = np.where(is_down, -df["ema9_dist"],    df["ema9_dist"])
    df["ema20_dist_dir"]   = np.where(is_down, -df["ema20_dist"],   df["ema20_dist"])
    df["ema50_dist_dir"]   = np.where(is_down, -df["ema50_dist"],   df["ema50_dist"])
    df["ema20_slope_dir"]  = np.where(is_down, -df["ema20_slope"],  df["ema20_slope"])
    df["above_ema20_dir"]  = np.where(is_down, 1 - df["above_ema20"], df["above_ema20"])
    df["above_ema50_dir"]  = np.where(is_down, 1 - df["above_ema50"], df["above_ema50"])
    df["ema9_20_spread_dir"] = np.where(is_down, -df["ema9_20_spread"], df["ema9_20_spread"])

    # Quadrant: use binary flags (quad_A = range = suppress, quad_C = crash amplifier)
    # is_quad_A and is_quad_C already in df (0/1 ints from build_full_features)

    sub = df[df["dir_fwd180"].notna()].copy()
    for c in ["s9_bouncing", "s14_bouncing", "is_quad_A", "is_quad_C",
              "gex_pos", "panic_vol", "rangebound"]:
        if c in sub.columns:
            sub[c] = sub[c].fillna(0).astype(int)
    y = sub["is_bigmove150"].astype(int)
    total_big = y.sum()
    print(f"\nUsable rows: {len(sub)} | Big moves: {total_big} ({100*total_big/len(sub):.1f}%)")

    # ── Feature sets ─────────────────────────────────────────────────────────
    STOCH = [
        "s9_dir", "s14_dir", "s40_dir",
        "s9_d3_dir", "s14_d3_dir", "s40_d3_dir",
        "s9_d1_dir", "s14_d1_dir",
        "s9_bouncing", "s14_bouncing",
        "cascade_70", "cascade_50",
        "level_code", "hour", "prior_s60_dir",
    ]
    OPTS_CORE = [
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
    EMA_FEATS = [
        "ema9_dist_dir", "ema20_dist_dir", "ema50_dist_dir",
        "ema20_slope_dir", "above_ema20_dir", "above_ema50_dir",
        "ema9_20_spread_dir",
    ]
    ALL      = STOCH + OPTS_CORE
    ALL_EMA  = STOCH + OPTS_CORE + EMA_FEATS

    def prep(cols):
        X = sub[cols].copy()
        return X.fillna(X.median())

    def ev(name, mask, yy=y, tb=total_big):
        sel=mask.sum(); cap=(mask&(yy==1)).sum()
        prec=cap/sel if sel else 0; rec=cap/tb if tb else 0
        f1=2*prec*rec/(prec+rec) if (prec+rec) else 0
        print(f"  {name:65s}  sel={sel:3d}  cap={cap:2d}/{tb}  prec={prec:.1%}  rec={rec:.1%}  F1={f1:.2f}")
        return mask

    # ── Decision Trees ────────────────────────────────────────────────────────
    for label, cols in [("STOCH ONLY (baseline)", STOCH),
                         ("OPTIONS ONLY",          OPTS_CORE),
                         ("COMBINED (all features)", ALL),
                         ("COMBINED + EMA",          ALL_EMA)]:
        print(f"\n{'='*70}")
        print(f"DECISION TREE depth=4 — {label}")
        print(f"{'='*70}")
        X = prep(cols)
        dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                     class_weight="balanced", random_state=42)
        dt.fit(X, y)
        print(export_text(dt, feature_names=list(X.columns)))
        print(classification_report(y, dt.predict(X), target_names=["No", "Big≥150"]))

    # ── Random Forest importance ──────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("RANDOM FOREST — Feature Importance (combined + EMA)")
    print(f"{'='*70}")
    Xall = prep(ALL_EMA)
    rf = RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=4,
                                 class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(Xall, y)
    imp_rf = pd.Series(rf.feature_importances_, index=ALL_EMA).sort_values(ascending=False)
    print(imp_rf.head(25).to_string())
    print()
    print(classification_report(y, rf.predict(Xall), target_names=["No", "Big≥150"]))

    # ── XGBoost ───────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("XGBOOST — combined + EMA")
    print(f"{'='*70}")
    if HAS_XGB:
        scale_pw = float((y == 0).sum()) / float((y == 1).sum())
        xgb = XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            scale_pos_weight=scale_pw,
            random_state=42, n_jobs=-1, verbosity=0,
            eval_metric="logloss",
        )
        xgb.fit(Xall, y)
        pred_xgb = xgb.predict(Xall)
        print(classification_report(y, pred_xgb, target_names=["No", "Big≥150"]))
        imp_xgb = pd.Series(xgb.feature_importances_, index=ALL_EMA).sort_values(ascending=False)
        print("XGB Feature Importance (top 20):")
        print(imp_xgb.head(20).to_string())

        # Side-by-side importance: RF vs XGB
        print(f"\n{'='*70}")
        print("FEATURE IMPORTANCE — RF vs XGB (top 20 by XGB)")
        print(f"{'='*70}")
        cmp = pd.DataFrame({"RF": imp_rf, "XGB": imp_xgb}).sort_values("XGB", ascending=False).head(20)
        print(cmp.to_string(float_format=lambda x: f"{x:.4f}"))

        # EMA-only impact
        print(f"\n--- EMA feature ranks ---")
        for f in EMA_FEATS:
            print(f"  {f:30s}  RF={imp_rf[f]:.4f}  XGB={imp_xgb[f]:.4f}")
    else:
        print("  xgboost not installed — pip install xgboost")

    # ── Manual rules — all knowledge applied ─────────────────────────────────
    print(f"\n{'='*70}")
    print("MANUAL RULES — old best vs new knowledge layers")
    print(f"{'='*70}\n")

    print("REFERENCE (stoch-only best):")
    r7 = (sub["s9_dir"]>60)&(sub["s14_dir"]>60)&(sub["s40_d3_dir"]>-10)&(sub["s9_bouncing"]==0)
    r8 = r7 & (sub["prior_s60_dir"]<50)
    ev("R7 stoch only", r7)
    ev("R8 R7 + reversal day (prior<50)", r8)

    print()
    print("QUADRANT FILTER (A=range suppress, C=crash amplifier):")
    not_range  = sub["is_quad_A"] == 0
    crash_amp  = sub["is_quad_C"] == 1
    ev("Not Quad-A (not range day)", not_range)
    ev("R7 + not Quad-A", r7 & not_range)
    ev("R8 + not Quad-A", r8 & not_range)

    print()
    print("PANIC VOL GUARD:")
    no_panic = sub["panic_vol"] == 0
    ev("No panic vol (strad_z < 2.5)", no_panic)
    ev("R7 + no panic vol", r7 & no_panic)
    ev("R8 + no panic vol", r8 & no_panic)
    ev("R8 + not Quad-A + no panic vol", r8 & not_range & no_panic)

    print()
    print("RANGEBOUND FILTER:")
    not_rb = sub["rangebound"] == 0
    ev("Not rangebound (flip<4 AND range>100)", not_rb)
    ev("R7 + not rangebound", r7 & not_rb)
    ev("R8 + not rangebound", r8 & not_rb)

    print()
    print("SPREAD_VD (continuous conviction):")
    vd_aligned = sub["spread_vd_dir"] > 0.05
    vd_strong  = sub["spread_vd_dir"] > 0.15
    ev("spread_vd_dir > 0.05 (conviction aligned)", vd_aligned)
    ev("spread_vd_dir > 0.15 (strong conviction)",  vd_strong)
    ev("R7 + vd_dir > 0.05", r7 & vd_aligned)
    ev("R8 + vd_dir > 0.05", r8 & vd_aligned)
    ev("R8 + vd_dir > 0.05 + not Quad-A", r8 & vd_aligned & not_range)

    print()
    print("iv_skew 15-min SLOPE (velocity, 30-45 min lead):")
    iv15_aligned = sub["iv_sl_15m_dir"] > 0.05
    iv15_strong  = sub["iv_sl_15m_dir"] > 0.15
    ev("iv_sl_15m_dir > 0.05", iv15_aligned)
    ev("iv_sl_15m_dir > 0.15", iv15_strong)
    ev("R7 + iv_sl_15m > 0.05", r7 & iv15_aligned)
    ev("R8 + iv_sl_15m > 0.05", r8 & iv15_aligned)

    print()
    print("OTM PE OI DELTA + PCR:")
    pcr_ok    = sub["pcr_oi"] < 1.8   # not exhausted
    oi_rising = sub["otm_pe_oi_delta_dir"] > 0  # conviction OI building
    ev("PCR < 1.8 (not exhausted)",   pcr_ok)
    ev("OTM PE OI rising",            oi_rising)
    ev("R7 + PCR<1.8 + OI rising",   r7 & pcr_ok & oi_rising)
    ev("R8 + PCR<1.8 + OI rising",   r8 & pcr_ok & oi_rising)

    print()
    print("BEST COMBO — all knowledge layers stacked:")
    best = r8 & not_range & no_panic & not_rb
    ev("R8 + Quad≠A + no_panic + not_rb", best)

    best2 = r8 & not_range & no_panic
    ev("R8 + Quad≠A + no_panic", best2)

    best3 = r8 & not_range & no_panic & vd_aligned
    ev("R8 + Quad≠A + no_panic + vd>0.05", best3)

    best4 = r8 & not_range & no_panic & iv15_aligned
    ev("R8 + Quad≠A + no_panic + iv15>0.05", best4)

    best5 = r8 & not_range & no_panic & vd_aligned & iv15_aligned
    ev("R8 + Quad≠A + no_panic + vd + iv15", best5)

    # Two-regime stoch with options filters
    print()
    print("TWO-REGIME STOCH + OPTIONS FILTERS:")
    rA = (sub["s9_dir"]>65)&(sub["s14_dir"]>65)&(sub["s40_dir"]>50)&(sub["s9_bouncing"]==0)
    rB = (sub["s9_dir"]>60)&(sub["s14_dir"]>55)&(sub["s40_dir"]<50)&(sub["s9_bouncing"]==0)
    two_r = rA | rB
    ev("RegA OR RegB (stoch only)", two_r)
    ev("(RegA OR RegB) + not Quad-A",             two_r & not_range)
    ev("(RegA OR RegB) + not Quad-A + no_panic",  two_r & not_range & no_panic)
    ev("(RegA OR RegB) + prior<50",               two_r & (sub["prior_s60_dir"]<50))
    ev("(RegA OR RegB) + prior<50 + not Quad-A + no_panic",
       two_r & (sub["prior_s60_dir"]<50) & not_range & no_panic)

    # ── Show impact of each new feature layer independently ──────────────────
    print(f"\n{'='*70}")
    print("INCREMENTAL IMPACT — each options layer added to R8")
    print(f"{'='*70}")
    base_sel = r8.sum(); base_cap = (r8 & (y==1)).sum()
    base_prec = base_cap/base_sel; base_rec = base_cap/total_big
    base_f1 = 2*base_prec*base_rec/(base_prec+base_rec)
    print(f"\n  Baseline R8:  sel={base_sel}  cap={base_cap}/{total_big}  "
          f"prec={base_prec:.1%}  rec={base_rec:.1%}  F1={base_f1:.2f}")
    print()
    ema20_up = sub["ema20_dist_dir"] > 0      # spot on correct side of 20 EMA
    ema20_ext = sub["ema20_dist_dir"] > 0.05  # spot >=0.05% beyond 20 EMA (extended)
    ema_slope = sub["ema20_slope_dir"] > 0    # 20 EMA itself trending in signal direction

    for layer_name, layer_mask in [
        ("+ not Quad-A (range filter)",        not_range),
        ("+ no panic_vol",                     no_panic),
        ("+ not rangebound",                   not_rb),
        ("+ spread_vd_dir > 0.05",             vd_aligned),
        ("+ iv_sl_15m_dir > 0.05",             iv15_aligned),
        ("+ PCR < 1.8",                        pcr_ok),
        ("+ OTM PE OI rising",                 oi_rising),
        ("+ above/below 20 EMA (aligned)",     ema20_up),
        ("+ 20 EMA dist > 0.05% (extended)",   ema20_ext),
        ("+ 20 EMA slope aligned",             ema_slope),
    ]:
        mask = r8 & layer_mask
        sel=mask.sum(); cap=(mask&(y==1)).sum()
        if sel==0: continue
        prec=cap/sel; rec=cap/total_big
        f1=2*prec*rec/(prec+rec) if (prec+rec) else 0
        delta_f1 = f1 - base_f1
        print(f"  R8 {layer_name:45s}  sel={sel:3d}  cap={cap:2d}/{total_big}  "
              f"prec={prec:.1%}  rec={rec:.1%}  F1={f1:.2f}  (ΔF1={delta_f1:+.2f})")

    # Save
    out = os.path.join(OUT_DIR, "stoch_opts_full.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
