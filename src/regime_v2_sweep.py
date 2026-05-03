"""
Regime V2 Parameter Sweep
==========================
Tests combinations of LOOKBACK_LEVEL, ENTRY_SCORE, CONFIRM_MIN, and iv_skew_level
to find the configuration that maximises accuracy while maintaining coverage.

Also tests enabling the iv_skew level (4th scoring component) — key V1 quality
finding: BEARISH signals on low-iv_skew days are mechanical VWAP gaps, not real fear.

Run:
    source /Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/.venv/bin/activate
    python src/regime_v2_sweep.py
"""

from __future__ import annotations

import os
import sys
import warnings
import itertools
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"

# ── Inline scoring (parameterised — avoids re-importing V2 for each combo) ───

def score_regime(ce_av, pe_av, iv_vel, iv_skew=np.nan, use_skew_level=False):
    bull = bear = 0

    if not np.isnan(ce_av):
        if   ce_av >= 0.70: bull += 3
        elif ce_av >= 0.55: bull += 2
        elif ce_av >= 0.40: bull += 1
        if   ce_av <= 0.15: bear += 2
        elif ce_av <= 0.35: bear += 1

    if not np.isnan(pe_av):
        if   pe_av >= 0.70: bear += 3
        elif pe_av >= 0.55: bear += 2
        elif pe_av >= 0.40: bear += 1
        if   pe_av <= 0.15: bull += 2
        elif pe_av <= 0.35: bull += 1

    if not np.isnan(iv_vel):
        if   iv_vel < -0.40: bull += 3
        elif iv_vel < -0.10: bull += 2
        elif iv_vel <  0.0:  bull += 1
        if   iv_vel >  0.40: bear += 3
        elif iv_vel >  0.10: bear += 2
        elif iv_vel >  0.0:  bear += 1

    if use_skew_level and not np.isnan(iv_skew):
        if   iv_skew >= 1.5: bear += 1
        elif iv_skew <  0.8: bear -= 1
        if   iv_skew <  0.0: bull += 1

    return bull, bear, bull - bear


def compute_panel(df: pd.DataFrame, lookback_level: int, lookback_vel: int) -> pd.DataFrame:
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    for col in ["strike", "last_price", "average_price", "implied_volatility", "oi", "underlying_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Timestamp", "strike", "last_price"])
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    trade_date  = df["Timestamp"].dt.normalize().iloc[0]
    future_exps = df[df["expiry_date"] >= trade_date]["expiry_date"].dropna().unique()
    if len(future_exps) == 0:
        return pd.DataFrame()
    nearest_exp = min(future_exps)
    df = df[df["expiry_date"] == nearest_exp].copy()

    rows = []
    for ts, grp in df.groupby(pd.Grouper(key="Timestamp", freq="1min")):
        if grp.empty:
            continue
        spot = grp["underlying_price"].iloc[-1]
        if pd.isna(spot) or spot <= 0:
            continue
        ce = grp[grp["type"] == "CE"].copy()
        pe = grp[grp["type"] == "PE"].copy()
        if ce.empty or pe.empty:
            continue

        ce_v = ce[ce["average_price"] > 0]
        pe_v = pe[pe["average_price"] > 0]
        ce_av = (ce_v["last_price"] > ce_v["average_price"]).mean() if len(ce_v) > 2 else np.nan
        pe_av = (pe_v["last_price"] > pe_v["average_price"]).mean() if len(pe_v) > 2 else np.nan

        ce_oi  = ce["oi"].sum()
        pe_oi  = pe["oi"].sum()
        ce_wiv = (ce["implied_volatility"] * ce["oi"]).sum() / ce_oi if ce_oi > 0 else np.nan
        pe_wiv = (pe["implied_volatility"] * pe["oi"]).sum() / pe_oi if pe_oi > 0 else np.nan
        iv_skew = (pe_wiv - ce_wiv) if not (pd.isna(ce_wiv) or pd.isna(pe_wiv)) else np.nan

        rows.append({"timestamp": ts, "spot": spot, "ce_av": ce_av, "pe_av": pe_av, "iv_skew": iv_skew})

    if not rows:
        return pd.DataFrame()

    panel = pd.DataFrame(rows).set_index("timestamp")
    panel["ce_av_fast"]  = panel["ce_av"].rolling(lookback_level, min_periods=2).mean()
    panel["pe_av_fast"]  = panel["pe_av"].rolling(lookback_level, min_periods=2).mean()
    panel["iv_skew_vel"] = panel["iv_skew"].diff(lookback_vel)
    return panel


def run_engine(panel: pd.DataFrame, entry_score: int, reentry_score: int,
               confirm_min: int, exit_score: int, exit_min: int,
               stop_pts: float, min_gap: int, max_entries: int,
               lock_before, lock_after, use_skew_level: bool) -> list[dict]:
    ENTRY_SIGS = {"ENTRY_SELL_PE", "ENTRY_SELL_CE"}

    state = "MIXED"
    entry_cnt = exit_cnt = 0
    warned = first_entry = True
    first_entry = True
    n_entries = 0
    last_entry_ts = None
    last_entry_type = None
    entry_spot_val = None
    events = []

    for ts, row in panel.iterrows():
        ce_av  = row.get("ce_av_fast",  np.nan)
        pe_av  = row.get("pe_av_fast",  np.nan)
        iv_vel = row.get("iv_skew_vel", np.nan)
        iv_sk  = row.get("iv_skew",     np.nan)
        spot   = row.get("spot",        np.nan)

        _, _, net = score_regime(ce_av, pe_av, iv_vel, iv_sk, use_skew_level)

        signal   = None
        ts_time  = ts.time()
        time_ok  = lock_before <= ts_time <= lock_after
        gap_ok   = last_entry_ts is None or (ts - last_entry_ts).total_seconds() / 60 >= min_gap
        entries_ok = n_entries < max_entries and gap_ok

        needed = entry_score if first_entry else reentry_score

        # Stop check
        if state != "MIXED" and entry_spot_val is not None and not pd.isna(spot):
            if last_entry_type == "ENTRY_SELL_PE" and (entry_spot_val - spot) >= stop_pts:
                state = "MIXED"; entry_cnt = exit_cnt = 0; warned = False
                entry_spot_val = last_entry_type = None
                events.append({"timestamp": ts, "signal": "STOP", "spot": spot,
                                "ce_av_fast": ce_av, "pe_av_fast": pe_av,
                                "iv_skew_vel": iv_vel, "net_score": net})
                continue
            if last_entry_type == "ENTRY_SELL_CE" and (spot - entry_spot_val) >= stop_pts:
                state = "MIXED"; entry_cnt = exit_cnt = 0; warned = False
                entry_spot_val = last_entry_type = None
                events.append({"timestamp": ts, "signal": "STOP", "spot": spot,
                                "ce_av_fast": ce_av, "pe_av_fast": pe_av,
                                "iv_skew_vel": iv_vel, "net_score": net})
                continue

        if state == "MIXED":
            if net >= needed:
                entry_cnt += 1; exit_cnt = 0
            elif net <= -needed:
                entry_cnt -= 1; exit_cnt = 0
            else:
                entry_cnt = max(0, entry_cnt - 1) if entry_cnt > 0 else min(0, entry_cnt + 1)

            if entry_cnt >= confirm_min and time_ok and entries_ok:
                sig = "ENTRY_SELL_PE"
                state = "BULL"; entry_cnt = exit_cnt = 0; warned = False
                last_entry_ts = ts; last_entry_type = sig; entry_spot_val = spot
                n_entries += 1; first_entry = False; signal = sig
            elif entry_cnt <= -confirm_min and time_ok and entries_ok:
                sig = "ENTRY_SELL_CE"
                state = "BEAR"; entry_cnt = exit_cnt = 0; warned = False
                last_entry_ts = ts; last_entry_type = sig; entry_spot_val = spot
                n_entries += 1; first_entry = False; signal = sig

        elif state == "BULL":
            if net < exit_score:
                exit_cnt += 1
            else:
                exit_cnt = 0
            if exit_cnt >= 1 and not warned:
                warned = True; signal = "REGIME_MIXED"
            if exit_cnt >= exit_min:
                state = "MIXED"; entry_cnt = exit_cnt = 0; warned = False
                entry_spot_val = None; signal = "EXIT"

        elif state == "BEAR":
            if net > -exit_score:
                exit_cnt += 1
            else:
                exit_cnt = 0
            if exit_cnt >= 1 and not warned:
                warned = True; signal = "REGIME_MIXED"
            if exit_cnt >= exit_min:
                state = "MIXED"; entry_cnt = exit_cnt = 0; warned = False
                entry_spot_val = None; signal = "EXIT"

        if signal is not None:
            events.append({"timestamp": ts, "signal": signal, "spot": spot,
                           "ce_av_fast": ce_av, "pe_av_fast": pe_av,
                           "iv_skew_vel": iv_vel, "net_score": net})

    return events


# ── Data loading ──────────────────────────────────────────────────────────────

def _add_average_price(df):
    if "average_price" in df.columns:
        return df
    df = df.sort_values(["strike", "type", "Timestamp"]).reset_index(drop=True)
    vwap = np.full(len(df), np.nan)
    for (strike, typ), grp in df.groupby(["strike", "type"], sort=False):
        idx   = grp.index.values
        price = grp["last_price"].values.astype(float)
        vol   = grp["volume"].values.astype(float)
        dvol  = np.concatenate([[vol[0]], np.diff(vol)])
        dvol  = np.where(dvol < 0, 0.0, dvol)
        num   = np.cumsum(price * dvol)
        den   = np.cumsum(dvol)
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap[idx] = np.where(den > 0, num / den, price)
    df["average_price"] = vwap
    return df


# ── Evaluation ────────────────────────────────────────────────────────────────

ENTRY_SIGS = {"ENTRY_SELL_PE": "BULLISH", "ENTRY_SELL_CE": "BEARISH"}
EXIT_SIGS  = {"EXIT", "STOP"}


def eval_day(panel, events):
    entry_evt = next((e for e in events if e["signal"] in ENTRY_SIGS), None)
    if entry_evt is None:
        return None

    sig_ts     = pd.Timestamp(entry_evt["timestamp"])
    direction  = ENTRY_SIGS[entry_evt["signal"]]
    entry_spot = float(entry_evt["spot"])

    next_exit = next((e for e in events
                      if pd.Timestamp(e["timestamp"]) > sig_ts and e["signal"] in EXIT_SIGS), None)
    hold_min    = None
    false_break = False
    if next_exit:
        hold_min    = int((pd.Timestamp(next_exit["timestamp"]) - sig_ts).total_seconds() / 60)
        false_break = hold_min <= 20

    future = panel[panel.index >= sig_ts]["spot"].dropna()
    if future.empty:
        return None
    eod_spot  = float(future.iloc[-1])
    spot_move = eod_spot - entry_spot

    correct = (spot_move > 20) if direction == "BULLISH" else (spot_move < -20)
    max_fav  = float((future - entry_spot).max()) if direction == "BULLISH" else float((entry_spot - future).max())

    return dict(direction=direction, correct=int(correct), false_break=int(false_break),
                max_fav=max_fav, signal_time=sig_ts, net_score=entry_evt.get("net_score", np.nan))


# ── Main sweep ────────────────────────────────────────────────────────────────

LOCK_BEFORE = pd.Timestamp("09:30").time()
LOCK_AFTER  = pd.Timestamp("13:30").time()
STOP_PTS    = 75.0
MIN_GAP     = 15
MAX_ENT     = 3

# Pre-cache panels keyed by lookback_level (expensive to recompute)
print("Loading 147 days of data...")
csv_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith("_nifty_iv_data.csv"))

raw_days = []
for fname in csv_files:
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, fname), low_memory=False)
        df = _add_average_price(df)
        raw_days.append((pd.to_datetime(fname[:8], format="%Y%m%d").date(), df))
    except Exception:
        pass
print(f"  Loaded {len(raw_days)} days\n")

# Parameter grid
LOOKBACK_LEVELS = [5, 10, 15]
LOOKBACK_VEL    = 15          # keep fixed
ENTRY_SCORES    = [6, 7]
CONFIRM_MINS    = [3, 5, 8]
USE_SKEW_LEVELS = [False, True]

combos = list(itertools.product(LOOKBACK_LEVELS, ENTRY_SCORES, CONFIRM_MINS, USE_SKEW_LEVELS))
print(f"Running {len(combos)} parameter combinations...\n")

# Panel cache per lookback_level
panel_cache: dict[int, list] = {}
for ll in LOOKBACK_LEVELS:
    print(f"  Building panels with lookback_level={ll}...")
    panels = []
    for date, df in raw_days:
        p = compute_panel(df, ll, LOOKBACK_VEL)
        panels.append((date, p))
    panel_cache[ll] = panels

print()

results = []
for ll, es, cm, usl in combos:
    panels = panel_cache[ll]
    day_results = []
    for date, panel in panels:
        if panel.empty:
            continue
        events = run_engine(panel, es, es + 1, cm, 2, 3,
                            STOP_PTS, MIN_GAP, MAX_ENT,
                            LOCK_BEFORE, LOCK_AFTER, usl)
        r = eval_day(panel, events)
        day_results.append(r)

    n_days    = len(panels)
    traded    = [r for r in day_results if r is not None]
    n_traded  = len(traded)
    if n_traded == 0:
        continue

    cov       = n_traded / n_days * 100
    acc       = np.mean([r["correct"] for r in traded]) * 100
    fb        = np.mean([r["false_break"] for r in traded]) * 100
    avg_fav   = np.mean([r["max_fav"] for r in traded])
    bull_r    = [r for r in traded if r["direction"] == "BULLISH"]
    bear_r    = [r for r in traded if r["direction"] == "BEARISH"]
    bull_acc  = np.mean([r["correct"] for r in bull_r]) * 100 if bull_r else 0.0
    bear_acc  = np.mean([r["correct"] for r in bear_r]) * 100 if bear_r else 0.0

    results.append(dict(
        lookback=ll, entry_score=es, confirm=cm, skew_level=usl,
        n_signals=n_traded, coverage=round(cov, 1), accuracy=round(acc, 1),
        bull_acc=round(bull_acc, 1), bear_acc=round(bear_acc, 1),
        false_break=round(fb, 1), avg_fav=round(avg_fav, 1),
    ))

# ── Output ────────────────────────────────────────────────────────────────────

df_res = pd.DataFrame(results).sort_values("accuracy", ascending=False)

W = 110
print(f"\n{'═' * W}")
print(f"  PARAMETER SWEEP — {len(combos)} combinations  ({len(raw_days)} days)")
print(f"  V7 baseline:  35 signals  24.0% cov  68.6% acc  Bull 76.9%  Bear 63.6%  ~17% fb")
print(f"{'─' * W}")
print(f"  {'Look':>4}  {'Escore':>6}  {'Cnfm':>4}  {'SkewLvl':>7}  {'Sigs':>5}  {'Cov%':>6}  {'Acc%':>6}  {'Bull%':>6}  {'Bear%':>6}  {'FB%':>5}  {'AvgFav':>7}")
print(f"  {'─'*4}  {'─'*6}  {'─'*4}  {'─'*7}  {'─'*5}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*5}  {'─'*7}")

for _, r in df_res.head(25).iterrows():
    sl = "YES" if r["skew_level"] else "no"
    marker = " ◀" if r["accuracy"] > 68 and r["coverage"] > 22 else ""
    print(f"  {r['lookback']:>4}  {r['entry_score']:>6}  {r['confirm']:>4}  {sl:>7}  "
          f"{r['n_signals']:>5}  {r['coverage']:>6}  {r['accuracy']:>6}  "
          f"{r['bull_acc']:>6}  {r['bear_acc']:>6}  {r['false_break']:>5}  {r['avg_fav']:>7}{marker}")

print(f"{'─' * W}")

# Best accuracy with coverage >= 20%
high_cov = df_res[df_res["coverage"] >= 20.0]
if not high_cov.empty:
    best = high_cov.iloc[0]
    print(f"\n  Best (accuracy, coverage >= 20%):  "
          f"lookback={best['lookback']}  entry_score={best['entry_score']}  "
          f"confirm={best['confirm']}  skew_level={'YES' if best['skew_level'] else 'no'}")
    print(f"  → {best['n_signals']} signals  {best['coverage']}% cov  {best['accuracy']}% acc  "
          f"Bull {best['bull_acc']}%  Bear {best['bear_acc']}%  {best['false_break']}% fb")

# Best accuracy with coverage >= 30%
high_cov2 = df_res[df_res["coverage"] >= 30.0]
if not high_cov2.empty:
    best2 = high_cov2.iloc[0]
    print(f"\n  Best (accuracy, coverage >= 30%):  "
          f"lookback={best2['lookback']}  entry_score={best2['entry_score']}  "
          f"confirm={best2['confirm']}  skew_level={'YES' if best2['skew_level'] else 'no'}")
    print(f"  → {best2['n_signals']} signals  {best2['coverage']}% cov  {best2['accuracy']}% acc  "
          f"Bull {best2['bull_acc']}%  Bear {best2['bear_acc']}%  {best2['false_break']}% fb")

print(f"\n{'═' * W}\n")

# Save full table
out_path = os.path.join(SRC_DIR, "..", "temp_files", "regime_v2_sweep.csv")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
df_res.to_csv(out_path, index=False)
print(f"Full sweep saved to: {os.path.normpath(out_path)}")
