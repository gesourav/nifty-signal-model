"""
Stochastic Cascade on ATM Option Premiums (1-min)
==================================================
Tests the cascade concept on ATM CE and PE last_price time series.
Option premiums have directional intraday character (CE premium stays
depressed when market is falling, PE when market is rising) — unlike
spot which oscillates continuously.

Signal logic tested:
  CE premium BULL: s60 crosses above 20, s9 > 70 AND s14 > 70
    → CE premium recovering from session lows = market reversing upward
    → Nifty should move UP → correct if fwd60 > +20 pts
  PE premium BULL: s60 crosses above 20, s9 > 70 AND s14 > 70
    → PE premium recovering = fear building = market reversing DOWN
    → Nifty should move DOWN → correct if fwd60 < -20 pts
  (Symmetric bear signals = crosses below 20 with fast ones low)
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUT_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/temp_files"


def stoch_d(series: pd.Series, period_k: int, smooth_k: int, period_d: int) -> pd.Series:
    lo = series.rolling(period_k, min_periods=period_k).min()
    hi = series.rolling(period_k, min_periods=period_k).max()
    rng = hi - lo
    raw_k = np.where(rng > 0.01, 100 * (series - lo) / rng, 50.0)
    k = pd.Series(raw_k, index=series.index).rolling(smooth_k, min_periods=1).mean()
    return k.rolling(period_d, min_periods=1).mean()


def compute_stochs(series: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        's9':  stoch_d(series, 9,  1, 3),
        's14': stoch_d(series, 14, 1, 3),
        's40': stoch_d(series, 40, 1, 4),
        's60': stoch_d(series, 60, 1, 10),
    }, index=series.index)


def load_day(path: str):
    """Returns (ce_atm, pe_atm, spot_series) all indexed by 1-min timestamp."""
    try:
        df = pd.read_csv(path)
        df['Timestamp'] = pd.to_datetime(df['Timestamp']).dt.floor('1min')
        df = df.set_index('Timestamp').sort_index()
        df = df.between_time('09:15', '15:30')
        if len(df) < 100:
            return None, None, None

        # spot per minute (mean across strikes at same timestamp)
        spot = df.groupby(level=0)['underlying_price'].mean()

        # ATM strike per minute = closest strike to spot
        def atm_series(side: str):
            sub = df[df['type'] == side].copy()
            result = {}
            for ts, grp in sub.groupby(level=0):
                sp = spot.get(ts, np.nan)
                if np.isnan(sp) or len(grp) == 0:
                    continue
                pos = (grp['strike'] - sp).abs().values.argmin()
                price = grp['last_price'].iloc[pos]
                if price > 0:
                    result[ts] = price
            return pd.Series(result)

        ce_atm = atm_series('CE')
        pe_atm = atm_series('PE')

        if len(ce_atm) < 60 or len(pe_atm) < 60:
            return None, None, None
        return ce_atm, pe_atm, spot
    except Exception as e:
        print(f"  ERROR loading {path}: {e}")
        return None, None, None


def detect_crosses_premium(premium: pd.Series, spot: pd.Series,
                            label: str, expected_spot_dir: str) -> list[dict]:
    """
    Detect s60 cross-above-20 events on a premium series.
    expected_spot_dir: 'UP' or 'DOWN' — what spot should do when this premium recovers.
    """
    stochs = compute_stochs(premium)
    s60 = stochs['s60']
    s9  = stochs['s9']
    s14 = stochs['s14']
    s40 = stochs['s40']

    events = []
    idx_list = stochs.index.tolist()

    for i in range(1, len(idx_list)):
        prev_ts, now_ts = idx_list[i-1], idx_list[i]
        s60_prev, s60_now = s60.iloc[i-1], s60.iloc[i]

        for cross_dir, from_val, to_val in [
            ('UP20',   s60_prev < 20, s60_now >= 20),
            ('DOWN20', s60_prev >= 20, s60_now < 20),
            ('UP80',   s60_prev < 80, s60_now >= 80),
            ('DOWN80', s60_prev >= 80, s60_now < 80),
        ]:
            if not (from_val and to_val):
                continue

            # candles sustained in prior zone
            j = i - 1
            if cross_dir in ('UP20', 'DOWN80'):
                while j >= 0 and (s60.iloc[j] < 20 if cross_dir == 'UP20' else s60.iloc[j] >= 80):
                    j -= 1
            else:
                while j >= 0 and (s60.iloc[j] >= 20 if cross_dir == 'DOWN20' else s60.iloc[j] < 80):
                    j -= 1
            sustained = i - 1 - j

            # forward spot moves
            entry_spot = spot.loc[now_ts] if now_ts in spot.index else np.nan
            def fwd(mins):
                t2 = now_ts + pd.Timedelta(minutes=mins)
                idx2 = spot.index.searchsorted(t2)
                return spot.iloc[idx2] - entry_spot if idx2 < len(spot) else np.nan

            fwd30  = fwd(30)
            fwd60  = fwd(60)
            fwd_eod = spot.iloc[-1] - entry_spot if not np.isnan(entry_spot) else np.nan

            events.append({
                'premium_type': label,
                'expected_spot': expected_spot_dir,
                'cross': cross_dir,
                'ts': now_ts,
                'sustained': sustained,
                's9': round(s9.iloc[i], 1),
                's14': round(s14.iloc[i], 1),
                's40': round(s40.iloc[i], 1),
                's60': round(s60_now, 1),
                'entry_spot': round(entry_spot, 1) if not np.isnan(entry_spot) else np.nan,
                'fwd30':  round(fwd30, 1)  if not np.isnan(fwd30)  else np.nan,
                'fwd60':  round(fwd60, 1)  if not np.isnan(fwd60)  else np.nan,
                'fwd_eod': round(fwd_eod, 1) if not np.isnan(fwd_eod) else np.nan,
            })
    return events


def main():
    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('_nifty_iv_data.csv')])
    print(f"Found {len(files)} files. Computing ATM premium stochastics...")

    all_events = []
    ok = fail = 0
    for fname in files:
        date_str = fname[:8]
        path = os.path.join(DATA_DIR, fname)
        ce, pe, spot = load_day(path)
        if ce is None:
            fail += 1
            continue
        # CE premium recovery → bullish for spot (calls being bought back)
        evs_ce = detect_crosses_premium(ce, spot, label='CE', expected_spot_dir='UP')
        # PE premium recovery → bearish for spot (puts being bought back)
        evs_pe = detect_crosses_premium(pe, spot, label='PE', expected_spot_dir='DOWN')
        for e in evs_ce + evs_pe:
            e['date'] = date_str
        all_events.extend(evs_ce + evs_pe)
        ok += 1
        if ok % 20 == 0:
            print(f"  {ok}/{len(files)} days processed...")

    print(f"  Done. OK={ok} Fail={fail}. Total events: {len(all_events)}")
    df = pd.DataFrame(all_events)
    df.to_csv(f"{OUT_DIR}/stoch_premium_events.csv", index=False)

    # ── Summary ──────────────────────────────────────────────────────────────
    for ptype in ['CE', 'PE']:
        expected = 'UP' if ptype == 'CE' else 'DOWN'
        sub = df[(df['premium_type'] == ptype)]
        print(f"\n{'='*70}")
        print(f"  {ptype} PREMIUM STOCHASTIC CROSSES")
        print(f"{'='*70}")

        for cross in ['UP20', 'DOWN20', 'UP80', 'DOWN80']:
            grp = sub[sub['cross'] == cross]
            if len(grp) == 0:
                continue
            _report(grp, cross, ptype, expected)

    # ── The key signal: UP20 cross with fast stochs high ─────────────────────
    print(f"\n{'='*70}")
    print("  KEY SIGNAL: CE UP20 cross (s60 crosses above 20)")
    print("  → Fast stoch zone analysis (what s9/s14 state predicts spot UP)")
    print(f"{'='*70}")
    ce_up20 = df[(df['premium_type'] == 'CE') & (df['cross'] == 'UP20')]
    _fast_zone_analysis(ce_up20, expected='UP')

    print(f"\n{'='*70}")
    print("  KEY SIGNAL: PE UP20 cross (s60 crosses above 20)")
    print("  → Fast stoch zone analysis (what s9/s14 state predicts spot DOWN)")
    print(f"{'='*70}")
    pe_up20 = df[(df['premium_type'] == 'PE') & (df['cross'] == 'UP20')]
    _fast_zone_analysis(pe_up20, expected='DOWN')

    # ── Sustained period filter ───────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  CE UP20: effect of sustained time below 20 before cross")
    print(f"{'='*70}")
    _sustained(ce_up20, expected='UP')

    print(f"\n{'='*70}")
    print("  PE UP20: effect of sustained time below 20 before cross")
    print(f"{'='*70}")
    _sustained(pe_up20, expected='DOWN')

    # ── Crosses per day ───────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  Event frequency (cross events per day)")
    print(f"{'='*70}")
    for cross in ['UP20', 'DOWN20', 'UP80', 'DOWN80']:
        n = len(df[df['cross'] == cross])
        print(f"  {cross}: {n} total = {n/ok:.1f}/day")

    print(f"\nFull events saved to {OUT_DIR}/stoch_premium_events.csv")


def _report(grp, cross, ptype, expected):
    n = len(grp)
    th = 20
    if expected == 'UP':
        acc60  = (grp['fwd60'] > th).mean()
        acc_eod = (grp['fwd_eod'] > th).mean()
        avg60  = grp['fwd60'].mean()
    else:
        acc60  = (grp['fwd60'] < -th).mean()
        acc_eod = (grp['fwd_eod'] < -th).mean()
        avg60  = grp['fwd60'].mean()
    per_day = n / 147
    print(f"  {cross:8s}  n={n:4d} ({per_day:.1f}/day)  acc@60m={acc60*100:.1f}%  "
          f"acc@EOD={acc_eod*100:.1f}%  avg_fwd60={avg60:+.1f}")


def _fast_zone_analysis(grp, expected):
    th = 20
    configs = {
        's9>70 & s14>70 (both HIGH)': grp[(grp['s9'] > 70) & (grp['s14'] > 70)],
        's9>70 & s14>70 & s40>70':    grp[(grp['s9'] > 70) & (grp['s14'] > 70) & (grp['s40'] > 70)],
        's9>80 & s14>80':              grp[(grp['s9'] > 80) & (grp['s14'] > 80)],
        's9>80 & s14>80 & s40>80':     grp[(grp['s9'] > 80) & (grp['s14'] > 80) & (grp['s40'] > 80)],
        's9<50 or s14<50 (weak fast)': grp[(grp['s9'] < 50) | (grp['s14'] < 50)],
        's9<30 & s14<30 (fast LOW)':   grp[(grp['s9'] < 30) & (grp['s14'] < 30)],
    }
    for label, sub in configs.items():
        if len(sub) == 0:
            continue
        if expected == 'UP':
            acc60 = (sub['fwd60'] > th).mean()
            avg60 = sub['fwd60'].mean()
        else:
            acc60 = (sub['fwd60'] < -th).mean()
            avg60 = sub['fwd60'].mean()
        print(f"  [{label}]  n={len(sub)}  acc@60m={acc60*100:.1f}%  avg_fwd60={avg60:+.1f}")


def _sustained(grp, expected):
    th = 20
    for (lo, hi), lbl in [((0,5),'<5'), ((5,15),'5-15'), ((15,30),'15-30'), ((30,999),'>30')]:
        sub = grp[(grp['sustained'] >= lo) & (grp['sustained'] < hi)]
        if len(sub) == 0:
            continue
        if expected == 'UP':
            acc60 = (sub['fwd60'] > th).mean()
            avg60 = sub['fwd60'].mean()
        else:
            acc60 = (sub['fwd60'] < -th).mean()
            avg60 = sub['fwd60'].mean()
        print(f"  [{lbl} candles below 20]  n={len(sub)}  acc@60m={acc60*100:.1f}%  avg_fwd60={avg60:+.1f}")


if __name__ == '__main__':
    main()
