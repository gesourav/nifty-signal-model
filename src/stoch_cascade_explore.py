"""
Stochastic Cascade Exploration on Nifty Spot (1-min)
=====================================================
Tests the multi-timeframe stochastic cascade concept on intraday Nifty spot.
4 stochastics (9,3,1), (14,3,1), (40,4,1), (60,10,1) — fast to slow.

Approach: figure out rules empirically from the data rather than imposing them.
Steps:
  1. Extract 1-min spot series from each day's options CSV
  2. Compute 4 stochastic %D lines (smoothed)
  3. Detect all "yellow (60) crosses 20" events (both directions)
  4. At each cross, record the state of the faster stochastics
  5. Measure forward spot move (30, 60 min and EOD)
  6. Report: what fast-stoch configurations lead to real moves vs sideways?
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUT_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/temp_files"

# ── stochastic helpers ───────────────────────────────────────────────────────

def stoch_d(series: pd.Series, period_k: int, smooth_k: int, period_d: int) -> pd.Series:
    """Close-only stochastic %D.  Uses rolling min/max of close as proxy for L/H."""
    lo = series.rolling(period_k, min_periods=period_k).min()
    hi = series.rolling(period_k, min_periods=period_k).max()
    rng = hi - lo
    raw_k = np.where(rng > 0, 100 * (series - lo) / rng, 50.0)
    k = pd.Series(raw_k, index=series.index).rolling(smooth_k, min_periods=1).mean()
    d = k.rolling(period_d, min_periods=1).mean()
    return d


def compute_stochs(spot: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        's9':  stoch_d(spot, 9,  1, 3),
        's14': stoch_d(spot, 14, 1, 3),
        's40': stoch_d(spot, 40, 1, 4),
        's60': stoch_d(spot, 60, 1, 10),
    }, index=spot.index)


# ── load one day ─────────────────────────────────────────────────────────────

def load_spot_series(path: str) -> pd.Series | None:
    try:
        df = pd.read_csv(path)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        # one spot price per minute — take mean across strikes
        spot = (df.groupby('Timestamp')['underlying_price']
                  .mean()
                  .sort_index())
        # trading hours only
        spot = spot.between_time('09:15', '15:30')
        if len(spot) < 80:
            return None
        return spot
    except Exception:
        return None


# ── detect yellow cross-above-20 and cross-below-20 events ───────────────────

def detect_crosses(stochs: pd.DataFrame, spot: pd.Series,
                   min_below_candles: int = 8) -> list[dict]:
    """
    For each day, find all bars where s60 crosses above 20 or below 20.
    Record fast stoch state at the moment of cross.
    Record forward spot moves.
    """
    s60 = stochs['s60']
    s40 = stochs['s40']
    s14 = stochs['s14']
    s9  = stochs['s9']

    events = []
    timestamps = stochs.index.tolist()

    for i in range(1, len(timestamps)):
        prev, now = timestamps[i-1], timestamps[i]
        s60_prev, s60_now = s60.loc[prev], s60.loc[now]

        # ── cross above 20 ───────────────────────────────────────────────────
        if s60_prev < 20 and s60_now >= 20:
            # how long was s60 below 20 before this cross?
            j = i - 1
            while j >= 0 and s60.iloc[j] < 20:
                j -= 1
            candles_below = i - 1 - j

            ev = _build_event(
                direction='UP', cross_level=20,
                ts=now, spot=spot, stochs=stochs, i=i,
                candles_sustained=candles_below,
            )
            events.append(ev)

        # ── cross below 20 ───────────────────────────────────────────────────
        elif s60_prev >= 20 and s60_now < 20:
            j = i - 1
            while j >= 0 and s60.iloc[j] >= 20:
                j -= 1
            candles_above = i - 1 - j

            ev = _build_event(
                direction='DOWN', cross_level=20,
                ts=now, spot=spot, stochs=stochs, i=i,
                candles_sustained=candles_above,
            )
            events.append(ev)

        # ── cross above 80 ───────────────────────────────────────────────────
        elif s60_prev < 80 and s60_now >= 80:
            j = i - 1
            while j >= 0 and s60.iloc[j] < 80:
                j -= 1
            candles_below80 = i - 1 - j

            ev = _build_event(
                direction='UP80', cross_level=80,
                ts=now, spot=spot, stochs=stochs, i=i,
                candles_sustained=candles_below80,
            )
            events.append(ev)

        # ── cross below 80 ───────────────────────────────────────────────────
        elif s60_prev >= 80 and s60_now < 80:
            j = i - 1
            while j >= 0 and s60.iloc[j] >= 80:
                j -= 1
            candles_above80 = i - 1 - j

            ev = _build_event(
                direction='DOWN80', cross_level=80,
                ts=now, spot=spot, stochs=stochs, i=i,
                candles_sustained=candles_above80,
            )
            events.append(ev)

    return events


def _build_event(direction, cross_level, ts, spot, stochs, i, candles_sustained):
    s9_val  = stochs['s9'].iloc[i]
    s14_val = stochs['s14'].iloc[i]
    s40_val = stochs['s40'].iloc[i]
    s60_val = stochs['s60'].iloc[i]
    entry_spot = spot.iloc[i]

    # forward moves
    all_spots = spot.values
    all_ts    = spot.index
    fwd30 = fwd60 = fwd_eod = np.nan
    try:
        idx30 = spot.index.searchsorted(ts + pd.Timedelta(minutes=30))
        if idx30 < len(all_spots):
            fwd30 = all_spots[idx30] - entry_spot
    except Exception:
        pass
    try:
        idx60 = spot.index.searchsorted(ts + pd.Timedelta(minutes=60))
        if idx60 < len(all_spots):
            fwd60 = all_spots[idx60] - entry_spot
    except Exception:
        pass
    # eod = last candle of the day
    fwd_eod = all_spots[-1] - entry_spot

    # classify fast-stoch zone at cross moment
    def zone(v):
        if v >= 80: return 'HIGH'
        if v <= 20: return 'LOW'
        return 'MID'

    return {
        'ts': ts,
        'direction': direction,
        'cross_level': cross_level,
        'candles_sustained': candles_sustained,
        's9': round(s9_val, 1),
        's14': round(s14_val, 1),
        's40': round(s40_val, 1),
        's60': round(s60_val, 1),
        's9_zone': zone(s9_val),
        's14_zone': zone(s14_val),
        's40_zone': zone(s40_val),
        'entry_spot': round(entry_spot, 1),
        'fwd30': round(fwd30, 1) if not np.isnan(fwd30) else np.nan,
        'fwd60': round(fwd60, 1) if not np.isnan(fwd60) else np.nan,
        'fwd_eod': round(fwd_eod, 1) if not np.isnan(fwd_eod) else np.nan,
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    files = sorted([
        f for f in os.listdir(DATA_DIR) if f.endswith('_nifty_iv_data.csv')
    ])
    print(f"Found {len(files)} day files. Extracting spot + computing stochastics...")

    all_events = []
    ok = fail = 0
    for fname in files:
        date_str = fname[:8]
        path = os.path.join(DATA_DIR, fname)
        spot = load_spot_series(path)
        if spot is None:
            fail += 1
            continue
        stochs = compute_stochs(spot)
        evs = detect_crosses(stochs, spot)
        for e in evs:
            e['date'] = date_str
        all_events.extend(evs)
        ok += 1

    print(f"  Processed: {ok}  Failed: {fail}")
    print(f"  Total cross events: {len(all_events)}")

    df = pd.DataFrame(all_events)
    df.to_csv(f"{OUT_DIR}/stoch_cascade_events.csv", index=False)

    # ── analysis: cross-above-20 (potential bull) ────────────────────────────
    bull = df[df['direction'] == 'UP'].copy()
    bear = df[df['direction'] == 'DOWN'].copy()
    exit_bull = df[df['direction'] == 'DOWN80'].copy()
    enter_bull80 = df[df['direction'] == 'UP80'].copy()

    print(f"\n{'='*70}")
    print(f"  s60 CROSS ABOVE 20 events: {len(bull)}")
    print(f"{'='*70}")
    _analyze_group(bull, expected='UP', label='Bull (s60 crosses above 20)')

    print(f"\n{'='*70}")
    print(f"  s60 CROSS BELOW 20 events: {len(bear)}")
    print(f"{'='*70}")
    _analyze_group(bear, expected='DOWN', label='Bear (s60 crosses below 20)')

    print(f"\n{'='*70}")
    print(f"  s60 CROSS BELOW 80 events (momentum exit): {len(exit_bull)}")
    print(f"{'='*70}")
    _analyze_group(exit_bull, expected='DOWN', label='s60 exits overbought (cross below 80)')

    # ── breakout quality by fast-stoch zone ─────────────────────────────────
    print(f"\n{'='*70}")
    print("  BULL EVENT breakdown by fast-stoch zone at cross moment")
    print(f"  (how does s9/s14 state predict outcome?)")
    print(f"{'='*70}")
    _zone_breakdown(bull, expected='UP')

    print(f"\n{'='*70}")
    print("  BEAR EVENT breakdown by fast-stoch zone at cross moment")
    print(f"{'='*70}")
    _zone_breakdown(bear, expected='DOWN')

    # ── sustained period filter ──────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  BULL: effect of how long s60 was below 20 before cross")
    print(f"{'='*70}")
    _sustained_breakdown(bull, expected='UP')

    print(f"\n{'='*70}")
    print("  BEAR: effect of how long s60 was above 20 before cross below 20")
    print(f"{'='*70}")
    _sustained_breakdown(bear, expected='DOWN')

    print(f"\nFull event table saved to: {OUT_DIR}/stoch_cascade_events.csv")


def _analyze_group(df: pd.DataFrame, expected: str, label: str):
    if len(df) == 0:
        print("  No events.")
        return
    threshold = 20
    if expected == 'UP':
        correct30  = (df['fwd30']  > threshold).mean()
        correct60  = (df['fwd60']  > threshold).mean()
        correct_eod = (df['fwd_eod'] > threshold).mean()
        avg30  = df['fwd30'].mean()
        avg60  = df['fwd60'].mean()
    else:
        correct30  = (df['fwd30']  < -threshold).mean()
        correct60  = (df['fwd60']  < -threshold).mean()
        correct_eod = (df['fwd_eod'] < -threshold).mean()
        avg30  = df['fwd30'].mean()
        avg60  = df['fwd60'].mean()
    print(f"  n={len(df)}   acc@30m={correct30*100:.1f}%   acc@60m={correct60*100:.1f}%   "
          f"acc@EOD={correct_eod*100:.1f}%   avg_fwd30={avg30:+.1f}   avg_fwd60={avg60:+.1f}")


def _zone_breakdown(df: pd.DataFrame, expected: str):
    """Break down by combination of s9_zone + s14_zone."""
    threshold = 20
    target_zone = 'HIGH' if expected == 'UP' else 'LOW'
    opposite_zone = 'LOW' if expected == 'UP' else 'HIGH'

    groups = {
        f'Both HIGH (s9+s14 in {target_zone})': df[(df['s9_zone'] == target_zone) & (df['s14_zone'] == target_zone)],
        f's9 HIGH, s14 MID/LOW':               df[(df['s9_zone'] == target_zone) & (df['s14_zone'] != target_zone)],
        f'Both MID':                            df[(df['s9_zone'] == 'MID') & (df['s14_zone'] == 'MID')],
        f's9 LOW/MID, s14 LOW/MID ({opposite_zone} aligned)': df[(df['s9_zone'] != target_zone) & (df['s14_zone'] != target_zone)],
    }
    for label, grp in groups.items():
        if len(grp) == 0:
            continue
        if expected == 'UP':
            acc60 = (grp['fwd60'] > threshold).mean()
            avg60 = grp['fwd60'].mean()
        else:
            acc60 = (grp['fwd60'] < -threshold).mean()
            avg60 = grp['fwd60'].mean()
        print(f"  [{label}]  n={len(grp)}  acc@60m={acc60*100:.1f}%  avg_fwd60={avg60:+.1f}")


def _sustained_breakdown(df: pd.DataFrame, expected: str):
    threshold = 20
    bins = [(0, 5), (5, 15), (15, 30), (30, 999)]
    labels = ['<5 candles', '5–15 candles', '15–30 candles', '>30 candles']
    for (lo, hi), lbl in zip(bins, labels):
        grp = df[(df['candles_sustained'] >= lo) & (df['candles_sustained'] < hi)]
        if len(grp) == 0:
            continue
        if expected == 'UP':
            acc60 = (grp['fwd60'] > threshold).mean()
            avg60 = grp['fwd60'].mean()
        else:
            acc60 = (grp['fwd60'] < -threshold).mean()
            avg60 = grp['fwd60'].mean()
        print(f"  [{lbl}]  n={len(grp)}  acc@60m={acc60*100:.1f}%  avg_fwd60={avg60:+.1f}")


if __name__ == '__main__':
    main()
