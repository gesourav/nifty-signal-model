"""
Top/Bottom Labeling for Options Selling
========================================
For each s60 cross, determines whether selling the 1-strike OTM option
would have been a success — i.e., the stop loss was NOT hit in 90 minutes.

Signal logic:
  UP cross   → potential bottom → sell 1-strike OTM PE (ATM strike - 50)
  DOWN cross → potential top    → sell 1-strike OTM CE (ATM strike + 50)

ATM strike = round(spot / 50) * 50   (Nifty uses 50pt intervals)

Stop loss:
  SL_increase = max(0.30 × initial_premium, 30)
  success = 1 if option premium never exceeds (initial + SL_increase) in 90 min

Outputs:
  research/outputs/toptail_labels.csv    — one row per s60 cross, with label + key features
  research/outputs/toptail_analysis.md   — base rate analysis
"""

import os
import numpy as np
import pandas as pd

DATA_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
STOCH_CSV = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/stoch_opts_extended.csv"
OUT_DIR   = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"

WINDOW_MINS  = 90
SL_MIN_PTS   = 30      # minimum stop increase in rs regardless of premium
SL_PCT       = 0.30    # 30% of initial premium
STRIKE_STEP  = 50      # Nifty strike interval


# ── Helpers ───────────────────────────────────────────────────────────────────

def atm_strike(spot):
    return round(spot / STRIKE_STEP) * STRIKE_STEP


def otm_strike(spot, direction):
    """1-strike OTM for selling: PE for UP cross, CE for DOWN cross."""
    atm = atm_strike(spot)
    return atm - STRIKE_STEP if direction == "UP" else atm + STRIKE_STEP


def load_raw(date_str):
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    df = pd.read_csv(path, low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if df["Timestamp"].dt.hour.min() < 6:      # UTC batch (Jul dates)
        df["Timestamp"] += pd.Timedelta(hours=5, minutes=30)
    df["Timestamp"] = df["Timestamp"].dt.floor("1min")
    df = df.set_index("Timestamp").sort_index()
    return df.between_time("09:15", "15:30")


def get_premium_series(raw, opt_type, strike):
    """Return per-minute last_price series for a specific strike and type."""
    mask = (raw["type"] == opt_type) & (raw["strike"] == strike)
    s = raw[mask]["last_price"]
    if s.empty:
        return pd.Series(dtype=float)
    return s.groupby(level=0).first()   # one value per minute


def compute_label(raw, ts, direction, spot):
    """
    Returns dict with: initial_premium, sl_increase, max_premium_90m,
    success (1/0), and sl_pts_hit_at (first minute where SL hit, or NaN).
    Returns None if option not found.
    """
    opt_type   = "PE" if direction == "UP" else "CE"
    strike     = otm_strike(spot, direction)

    prem_series = get_premium_series(raw, opt_type, strike)
    if prem_series.empty:
        return None

    # Premium at signal time (nearest minute)
    if ts in prem_series.index:
        initial = float(prem_series.loc[ts])
    else:
        idx = prem_series.index.searchsorted(ts)
        if idx >= len(prem_series):
            return None
        initial = float(prem_series.iloc[idx])

    if initial <= 0:
        return None

    sl_increase = max(SL_PCT * initial, SL_MIN_PTS)
    sl_level    = initial + sl_increase

    # Future premium over next WINDOW_MINS
    cutoff  = ts + pd.Timedelta(minutes=WINDOW_MINS)
    future  = prem_series[(prem_series.index > ts) & (prem_series.index <= cutoff)]

    if future.empty:
        return None

    max_prem = float(future.max())
    success  = int(max_prem < sl_level)

    # When did SL first get hit (if it did)?
    sl_hit_min = np.nan
    if not success:
        hit = future[future >= sl_level]
        if not hit.empty:
            sl_hit_min = (hit.index[0] - ts).total_seconds() / 60

    return {
        "opt_type":      opt_type,
        "strike":        strike,
        "initial_prem":  round(initial, 2),
        "sl_increase":   round(sl_increase, 2),
        "sl_level":      round(sl_level, 2),
        "max_prem_90m":  round(max_prem, 2),
        "success":       success,
        "sl_hit_min":    sl_hit_min,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading stoch crosses …")
    crosses = pd.read_csv(STOCH_CSV)
    crosses["ts"]   = pd.to_datetime(crosses["ts"])
    crosses["date"] = crosses["date"].astype(str)
    print(f"  {len(crosses)} crosses across {crosses['date'].nunique()} days")

    records = []
    skipped = 0
    no_option = 0

    for date_str, grp in crosses.groupby("date"):
        try:
            raw = load_raw(date_str)
        except Exception:
            skipped += 1
            continue

        for _, row in grp.iterrows():
            ts        = row["ts"]
            direction = row["direction"]
            spot      = row.get("spot", np.nan)
            if np.isnan(spot):
                # fallback: get spot from raw at signal time
                if ts in raw.index:
                    spot = float(raw.loc[ts, "underlying_price"].iloc[0]
                                 if isinstance(raw.loc[ts, "underlying_price"], pd.Series)
                                 else raw.loc[ts, "underlying_price"])
                else:
                    no_option += 1
                    continue

            lbl = compute_label(raw, ts, direction, spot)
            if lbl is None:
                no_option += 1
                continue

            records.append({**row.to_dict(), **lbl})

    print(f"  Labeled: {len(records)} | No option found: {no_option} | Day load fail: {skipped}")

    df = pd.DataFrame(records)
    df = df[df["success"].notna()].copy()
    df["success"] = df["success"].astype(int)

    # ── Base rate analysis ────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("BASE RATE ANALYSIS — success = SL not hit in 90 min")
    print("="*65)

    total = len(df)
    overall = df["success"].mean()
    print(f"\nOverall:  {overall:.1%}  ({df['success'].sum()}/{total} crosses)")

    print("\nBy year:")
    df["year"] = df["ts"].astype(str).str[:4]
    for yr, g in df.groupby("year"):
        print(f"  {yr}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nBy cross type:")
    for ct, g in df.groupby("cross_type"):
        print(f"  {ct}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nBy hour bucket:")
    df["hour_bucket"] = pd.cut(df["hour"], bins=[8,10,12,14,16],
                                labels=["9-10","10-12","12-14","14-16"])
    for h, g in df.groupby("hour_bucket", observed=True):
        print(f"  {h}h: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nBy prior_s60_dir (reversal vs continuation):")
    bins   = [0, 30, 70, 100]
    labels = ["reversal <30", "mid 30-70", "continuation >70"]
    df["prior_bucket"] = pd.cut(df["prior_s60_dir"], bins=bins, labels=labels)
    for b, g in df.groupby("prior_bucket", observed=True):
        print(f"  {b}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nBy straddle_z bucket (vol regime):")
    df["sz_bucket"] = pd.cut(df["straddle_z"],
                              bins=[-10, 0, 1, 2, 2.5, 10],
                              labels=["<0", "0-1", "1-2", "2-2.5", ">2.5"])
    for b, g in df.groupby("sz_bucket", observed=True):
        print(f"  strad_z {b}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nBy cascade_70 (stochastic alignment):")
    for c, g in df.groupby("cascade_70"):
        print(f"  cascade_70={c}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nBy is_quad_A (range day suppressor):")
    for v, g in df.groupby(df["is_quad_A"].fillna(0).astype(int)):
        label = "Quad-A (range day)" if v == 1 else "Not Quad-A"
        print(f"  {label}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nBy ce_av_3m_dir bucket (options conviction):")
    df["ce_av_bucket"] = pd.cut(df["ce_av_3m_dir"],
                                 bins=[0, 0.3, 0.6, 0.85, 0.95, 1.01],
                                 labels=["<0.3","0.3-0.6","0.6-0.85","0.85-0.95",">0.95"])
    for b, g in df.groupby("ce_av_bucket", observed=True):
        print(f"  ce_av_3m_dir {b}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nBy s40_dir bucket (trend alignment):")
    df["s40_bucket"] = pd.cut(df["s40_dir"],
                               bins=[0, 20, 40, 60, 80, 100],
                               labels=["0-20","20-40","40-60","60-80","80-100"])
    for b, g in df.groupby("s40_bucket", observed=True):
        print(f"  s40_dir {b}: {g['success'].mean():.1%}  ({g['success'].sum()}/{len(g)})")

    print("\nPremium stats (initial premium at signal):")
    print(f"  Mean:   {df['initial_prem'].mean():.1f}")
    print(f"  Median: {df['initial_prem'].median():.1f}")
    print(f"  <30rs:  {(df['initial_prem']<30).sum()} crosses  "
          f"success={df[df['initial_prem']<30]['success'].mean():.1%}")
    print(f"  30-80:  {((df['initial_prem']>=30)&(df['initial_prem']<80)).sum()} crosses  "
          f"success={df[(df['initial_prem']>=30)&(df['initial_prem']<80)]['success'].mean():.1%}")
    print(f"  >80rs:  {(df['initial_prem']>=80).sum()} crosses  "
          f"success={df[df['initial_prem']>=80]['success'].mean():.1%}")

    # ── Combined high-signal conditions ───────────────────────────────────────
    print("\n" + "="*65)
    print("HIGH-SIGNAL COMBINATIONS")
    print("="*65)

    # Which combinations lift success rate the most?
    conditions = {
        "Morning (10-12h)": df["hour"].between(10, 12),
        "Reversal day (prior<30)": df["prior_s60_dir"] < 30,
        "High vol (strad_z>1.5)": df["straddle_z"] > 1.5,
        "Not Quad-A": df["is_quad_A"].fillna(0) == 0,
        "cascade_70>=2": df["cascade_70"] >= 2,
        "ce_av_3m_dir>0.8": df["ce_av_3m_dir"] > 0.8,
        "s40_dir>60": df["s40_dir"] > 60,
        "After 14h": df["hour"] >= 14,
    }

    print(f"\n{'Condition':<45} {'N':>5} {'Success':>8}")
    print("-"*60)
    base_mask = pd.Series(True, index=df.index)
    for name, mask in conditions.items():
        g = df[mask]
        if len(g) > 0:
            print(f"  {name:<43} {len(g):>5}  {g['success'].mean():.1%}")

    print("\nCombined (best conditions stacked):")
    m1 = df["hour"].between(10, 12) & (df["prior_s60_dir"] < 30)
    m2 = m1 & (df["straddle_z"] > 1.5)
    m3 = m2 & (df["is_quad_A"].fillna(0) == 0)
    m4 = m3 & (df["cascade_70"] >= 2)

    for name, mask in [
        ("Morning + reversal day", m1),
        ("+ high vol (strad_z>1.5)", m2),
        ("+ not Quad-A", m3),
        ("+ cascade_70>=2", m4),
    ]:
        g = df[mask]
        if len(g) > 0:
            print(f"  {name:<45} {len(g):>5}  {g['success'].mean():.1%}")

    # ── When does SL get hit, how fast? ──────────────────────────────────────
    failures = df[df["success"] == 0]
    if len(failures) > 0:
        print(f"\nSL hit timing (for {len(failures)} failures):")
        print(f"  Within 15 min: {(failures['sl_hit_min']<=15).sum()} ({(failures['sl_hit_min']<=15).mean():.1%})")
        print(f"  Within 30 min: {(failures['sl_hit_min']<=30).sum()} ({(failures['sl_hit_min']<=30).mean():.1%})")
        print(f"  Within 60 min: {(failures['sl_hit_min']<=60).sum()} ({(failures['sl_hit_min']<=60).mean():.1%})")
        print(f"  After 60 min:  {(failures['sl_hit_min']>60).sum()} ({(failures['sl_hit_min']>60).mean():.1%})")

    # ── Save ──────────────────────────────────────────────────────────────────
    out = os.path.join(OUT_DIR, "toptail_labels.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}  ({len(df)} rows)")
    print(f"Success rate: {df['success'].mean():.1%}  |  Failures: {(df['success']==0).sum()}")


if __name__ == "__main__":
    main()
