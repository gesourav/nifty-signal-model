"""
Stochastic Big Move Model — 150pt threshold, 180-min forward window
===================================================================
Loads all 2-min s60 crosses (from stoch_ml_features.csv), recomputes
the forward directional move over 180 minutes, labels crosses where that
move >= 150pts, then trains a decision tree + random forest to find rules
that best capture these big moves using stochastic cascade features.

Direction-adjusted convention (same as stoch_ml_rules.py):
  For DOWN signals, every feature x → (100-x) so "aligned" always = higher.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report
from collections import defaultdict

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
FEAT_CSV = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/stoch_ml_features.csv"
OUT_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"

FWD_WINDOW_MINS = 180
MOVE_THRESH     = 150


# ── helpers ───────────────────────────────────────────────────────────────────

def load_spot_all(data_dir: str) -> dict[str, pd.Series]:
    """Load all 2026 CSV spot series into a dict keyed by date string."""
    spot_map = {}
    for fname in sorted(os.listdir(data_dir)):
        if not (fname.endswith("_nifty_iv_data.csv") and fname[:4] == "2026"):
            continue
        date_str = fname[:8]
        path = os.path.join(data_dir, fname)
        try:
            df = pd.read_csv(path, usecols=["Timestamp", "underlying_price"])
            df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.floor("1min")
            spot = df.groupby("Timestamp")["underlying_price"].first().sort_index()
            spot = spot.between_time("09:15", "15:29")
            if len(spot) >= 60:
                spot_map[date_str] = spot
        except Exception:
            pass
    return spot_map


def fwd_max_directional(spot: pd.Series, ts: pd.Timestamp, direction: str, window_mins: int) -> float:
    """
    From ts, compute the maximum move in `direction` over the next window_mins minutes.
    direction: 'UP' = max(future) - price_at_ts
               'DOWN' = price_at_ts - min(future)
    Returns NaN if ts not in spot or no future bars.
    """
    if ts not in spot.index:
        # find nearest minute
        idx = spot.index.searchsorted(ts)
        if idx >= len(spot):
            return np.nan
        ts = spot.index[idx]

    entry_px = spot.loc[ts]
    cutoff   = ts + pd.Timedelta(minutes=window_mins)
    future   = spot[(spot.index > ts) & (spot.index <= cutoff)]
    if future.empty:
        return np.nan

    if direction == "UP":
        return float(future.max() - entry_px)
    else:
        return float(entry_px - future.min())


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading spot data …")
    spot_map = load_spot_all(DATA_DIR)
    print(f"  {len(spot_map)} days loaded")

    print("Loading ML features …")
    df = pd.read_csv(FEAT_CSV)
    df["ts"] = pd.to_datetime(df["ts"])
    print(f"  {len(df)} crosses total")

    # ── Recompute forward max move at 180 min ─────────────────────────────────
    print(f"Computing dir_fwd{FWD_WINDOW_MINS} …")
    fwd_vals = []
    for _, row in df.iterrows():
        date_str  = str(row["date"])
        spot      = spot_map.get(date_str)
        if spot is None:
            fwd_vals.append(np.nan)
            continue
        fwd_vals.append(fwd_max_directional(spot, row["ts"], row["direction"], FWD_WINDOW_MINS))

    df[f"dir_fwd{FWD_WINDOW_MINS}"] = fwd_vals
    df["is_bigmove150"] = df[f"dir_fwd{FWD_WINDOW_MINS}"] >= MOVE_THRESH

    n_valid = df[f"dir_fwd{FWD_WINDOW_MINS}"].notna().sum()
    n_big   = df["is_bigmove150"].sum()
    print(f"  Valid crosses (has forward data): {n_valid}")
    print(f"  Big move (≥{MOVE_THRESH}pts in {FWD_WINDOW_MINS}min): {n_big} ({100*n_big/n_valid:.1f}% of valid)")

    # ── Feature matrix ────────────────────────────────────────────────────────
    FEATURE_COLS = [
        "s9_dir", "s14_dir", "s40_dir",
        "s9_d3_dir", "s14_d3_dir", "s40_d3_dir",
        "s9_d1_dir", "s14_d1_dir",
        "s9_bouncing", "s14_bouncing",
        "cascade_70", "cascade_50",
        "level_code", "hour", "prior_s60_dir",
    ]

    sub = df[df[f"dir_fwd{FWD_WINDOW_MINS}"].notna()].copy()
    X   = sub[FEATURE_COLS].copy()
    X["s9_bouncing"]  = X["s9_bouncing"].astype(int)
    X["s14_bouncing"] = X["s14_bouncing"].astype(int)
    y   = sub["is_bigmove150"].astype(int)

    print(f"\nClass balance — 0: {(y==0).sum()}  1: {(y==1).sum()}")

    # ── Decision Tree (depth 3) ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("DECISION TREE (depth=3)")
    print("="*60)
    dt3 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5,
                                  class_weight="balanced", random_state=42)
    dt3.fit(X, y)
    tree_text = export_text(dt3, feature_names=FEATURE_COLS)
    print(tree_text)

    pred3 = dt3.predict(X)
    print(classification_report(y, pred3, target_names=["No big move", "Big move ≥150pt"]))

    # ── Decision Tree (depth 4) ───────────────────────────────────────────────
    print("="*60)
    print("DECISION TREE (depth=4)")
    print("="*60)
    dt4 = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                  class_weight="balanced", random_state=42)
    dt4.fit(X, y)
    tree_text4 = export_text(dt4, feature_names=FEATURE_COLS)
    print(tree_text4)

    pred4 = dt4.predict(X)
    print(classification_report(y, pred4, target_names=["No big move", "Big move ≥150pt"]))

    # ── Random Forest + Feature Importance ───────────────────────────────────
    print("="*60)
    print("RANDOM FOREST — Feature Importance")
    print("="*60)
    rf = RandomForestClassifier(n_estimators=300, max_depth=5,
                                 min_samples_leaf=5, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    rf.fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print(imp.to_string())

    pred_rf = rf.predict(X)
    print()
    print(classification_report(y, pred_rf, target_names=["No big move", "Big move ≥150pt"]))

    # ── Manual rules ─────────────────────────────────────────────────────────
    print("="*60)
    print("MANUAL RULE TESTING")
    print("="*60)

    def eval_rule(name, mask, y_true):
        selected  = mask.sum()
        captured  = (mask & (y_true == 1)).sum()
        total_big = (y_true == 1).sum()
        prec = captured / selected if selected else 0
        rec  = captured / total_big if total_big else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        print(f"{name:45s}  selected={selected:3d}  captured={captured:2d}/{total_big}  "
              f"prec={prec:.1%}  rec={rec:.1%}  F1={f1:.2f}")
        return mask

    # Base: any cross fires
    eval_rule("R0  All crosses (baseline)",
              pd.Series(np.ones(len(sub), dtype=bool), index=sub.index), y)

    # Rule 1: s9 & s14 both >60 (momentum aligned)
    r1 = (sub["s9_dir"] > 60) & (sub["s14_dir"] > 60)
    eval_rule("R1  s9>60 AND s14>60", r1, y)

    # Rule 2: add s40 trending (d3 > 0)
    r2 = r1 & (sub["s40_d3_dir"] > 0)
    eval_rule("R2  R1 AND s40_d3>0", r2, y)

    # Rule 3: add not bouncing
    r3 = r2 & (~sub["s9_bouncing"])
    eval_rule("R3  R2 AND NOT s9_bouncing", r3, y)

    # Rule 4: s9 & s14 >70
    r4 = (sub["s9_dir"] > 70) & (sub["s14_dir"] > 70)
    eval_rule("R4  s9>70 AND s14>70", r4, y)

    r4b = r4 & (sub["s40_d3_dir"] > 0) & (~sub["s9_bouncing"])
    eval_rule("R4b R4 AND s40_d3>0 AND NOT s9_bouncing", r4b, y)

    # Rule 5: cascade_70 >= 2
    r5 = sub["cascade_70"] >= 2
    eval_rule("R5  cascade_70>=2", r5, y)

    r5b = r5 & (~sub["s9_bouncing"])
    eval_rule("R5b cascade_70>=2 AND NOT s9_bouncing", r5b, y)

    # Rule 6: prior_s60 counter (prior trending opposite = reversal day)
    r6 = sub["prior_s60_dir"] < 50   # prior day s60 was trending AGAINST signal dir
    eval_rule("R6  prior_s60_dir < 50 (reversal day)", r6, y)

    r6b = r3 & r6
    eval_rule("R6b R3 AND reversal day", r6b, y)

    # Rule 7: best combo
    r7 = (sub["s9_dir"] > 60) & (sub["s14_dir"] > 60) & \
         (sub["s40_d3_dir"] > -10) & (~sub["s9_bouncing"])
    eval_rule("R7  s9>60 AND s14>60 AND s40_d3>-10 AND !bounce", r7, y)

    # Rule 8: add prior_s60 counter
    r8 = r7 & (sub["prior_s60_dir"] < 50)
    eval_rule("R8  R7 AND prior_s60<50 (reversal day)", r8, y)

    # Rule 9: level 20 crosses only (from oversold/overbought, stronger)
    r9 = r7 & (sub["level_code"] == 20)
    eval_rule("R9  R7 AND level=20 (from extreme)", r9, y)

    # Rule 10: cascade_70==3 (all 3 aligned above 70)
    r10 = sub["cascade_70"] == 3
    eval_rule("R10 cascade_70==3 (all 3 aligned)", r10, y)

    r10b = r10 & (~sub["s9_bouncing"])
    eval_rule("R10b cascade_70==3 AND NOT s9_bouncing", r10b, y)

    # Rule 11: hour <= 11 (morning moves tend to be bigger)
    r11 = r7 & (sub["hour"] <= 11)
    eval_rule("R11 R7 AND hour<=11 (morning)", r11, y)

    # Rule 12: combine cascade + reversal + not bouncing
    r12 = (sub["cascade_70"] >= 2) & (~sub["s9_bouncing"]) & (~sub["s14_bouncing"])
    eval_rule("R12 cascade_70>=2 AND !s9_bounce AND !s14_bounce", r12, y)

    # ── Show all big moves and whether any rule captures them ─────────────────
    print("\n" + "="*60)
    print(f"ALL {MOVE_THRESH}pt+ MOVES — which crosses triggered them?")
    print("="*60)
    big = sub[sub["is_bigmove150"]].copy()
    big = big.sort_values("ts")
    feat_show = ["time", "direction", "level", "s9_dir", "s14_dir", "s40_dir",
                 "s40_d3_dir", "s9_bouncing", "cascade_70", "prior_s60_dir",
                 f"dir_fwd{FWD_WINDOW_MINS}"]
    print(big[feat_show].to_string(index=False))

    # ── Save updated features CSV ─────────────────────────────────────────────
    out_path = os.path.join(OUT_DIR, "stoch_bigmove_features.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
