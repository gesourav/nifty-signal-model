"""
Stochastic Dual-Timeframe Analysis — NIFTY50 Spot Only
=======================================================
Source: YYYYMMDD_nifty_iv_data.csv  →  underlying_price column (1 value per minute).
Prior day loaded from the SAME csv calendar — no date assumptions.

4 stochastics (close-only, rolling min/max as H/L proxy) on 1-min and 2-min series:
  s9  (9,  1, 3)   fastest
  s14 (14, 1, 3)
  s40 (40, 1, 4)
  s60 (60, 1, 10)  trigger / "permission giver"

Signal types tracked on 1-min s60:
  ↑20  cross above 20  — bull from oversold
  ↓20  cross below 20  — bear into oversold
  ↑80  cross above 80  — trend bull breakout
  ↓80  cross below 80  — bear warning from overbought

Filters compared:
  cascade   s40 >= 70 (bull) / <= 30 (bear)
  2m_conf   2-min s60 fires same cross on same day (no time limit)
  s9_gas    s9 >= 77 (bull) / <= 23 (bear) — still has momentum
"""

import os
import numpy as np
import pandas as pd
from collections import defaultdict

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUT_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"

BIG_MOVE     = 60   # pts fwd60 to count as TP
S9_GAS_BULL  = 77
S9_GAS_BEAR  = 23
CASCADE_BULL = 70
CASCADE_BEAR = 30


# ── data loading ──────────────────────────────────────────────────────────────

def load_spot_1min(date_str: str) -> pd.Series | None:
    """Load underlying_price from YYYYMMDD_nifty_iv_data.csv → 1-min spot series."""
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, usecols=['Timestamp', 'underlying_price'])
        df['Timestamp'] = pd.to_datetime(df['Timestamp']).dt.floor('1min')
        spot = df.groupby('Timestamp')['underlying_price'].first().sort_index()
        spot = spot.between_time('09:15', '15:29')
        return spot if len(spot) >= 60 else None
    except Exception:
        return None


# ── stochastics (close-only; rolling min/max as H/L proxy) ───────────────────

def stoch_close(series: pd.Series, period_k: int, smooth_k: int, period_d: int) -> pd.Series:
    lo = series.rolling(period_k, min_periods=period_k).min()
    hi = series.rolling(period_k, min_periods=period_k).max()
    rng = hi - lo
    raw_k = np.where(rng > 0, 100.0 * (series - lo) / rng, 50.0)
    k = pd.Series(raw_k, index=series.index).rolling(smooth_k, min_periods=1).mean()
    return k.rolling(period_d, min_periods=1).mean()


def compute_stochs(spot: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        's9':  stoch_close(spot, 9,  1, 3),
        's14': stoch_close(spot, 14, 1, 3),
        's40': stoch_close(spot, 40, 1, 4),
        's60': stoch_close(spot, 60, 1, 10),
    })


def resample_spot_2min(spot: pd.Series) -> pd.Series:
    """Resample 1-min spot to 2-min close (last value in each 2-min window)."""
    return spot.resample('2min', origin='start').last().dropna()


# ── cross detection ───────────────────────────────────────────────────────────

def detect_crosses(stochs: pd.DataFrame) -> list[dict]:
    """
    Detect s60 level crosses and mark when each signal is invalidated.
    A signal is invalidated when s60 crosses back through the same level
    in the opposite direction (e.g. ↑20 is killed by the next ↓20).
    The 2-min confirmation must arrive BEFORE the invalidation.
    """
    s60 = stochs['s60'].values
    ts_list = stochs.index.tolist()
    crosses = []
    for i in range(1, len(s60)):
        p, c = s60[i - 1], s60[i]
        ts = ts_list[i]
        if   p < 20  and c >= 20: crosses.append({'ts': ts, 'dir': 'UP',   'level': 20})
        elif p >= 20 and c < 20:  crosses.append({'ts': ts, 'dir': 'DOWN', 'level': 20})
        elif p < 80  and c >= 80: crosses.append({'ts': ts, 'dir': 'UP',   'level': 80})
        elif p >= 80 and c < 80:  crosses.append({'ts': ts, 'dir': 'DOWN', 'level': 80})

    # For each cross, find its invalidation: next cross at same level, opposite direction
    inv_dir = {'UP': 'DOWN', 'DOWN': 'UP'}
    for i, cross in enumerate(crosses):
        kill_dir = inv_dir[cross['dir']]
        kill_ts  = None
        for j in range(i + 1, len(crosses)):
            if crosses[j]['level'] == cross['level'] and crosses[j]['dir'] == kill_dir:
                kill_ts = crosses[j]['ts']
                break
        cross['invalidated_at'] = kill_ts  # None = valid until EOD

    return crosses


# ── forward move ─────────────────────────────────────────────────────────────

def fwd(spot: pd.Series, ts, mins: int) -> float:
    if ts not in spot.index:
        return np.nan
    entry = float(spot.loc[ts])
    target = ts + pd.Timedelta(minutes=mins)
    idx = spot.index.searchsorted(target)
    if idx < len(spot):
        return round(float(spot.iloc[idx]) - entry, 2)
    return np.nan


# ── main processing ───────────────────────────────────────────────────────────

def build_calendar():
    """Return sorted list of all date_strs that have a nifty_iv_data.csv file."""
    files = sorted([
        f[:8] for f in os.listdir(DATA_DIR)
        if f.endswith('_nifty_iv_data.csv') and len(f) == 26
    ])
    return files


def process_days(target_dates: list[str], all_dates: list[str]) -> pd.DataFrame:
    records = []
    for date_str in target_dates:
        spot_curr = load_spot_1min(date_str)
        if spot_curr is None:
            continue

        # Prior day: nearest available date in calendar before this one
        idx = all_dates.index(date_str)
        spot_prior = None
        for j in range(idx - 1, max(idx - 5, -1), -1):
            spot_prior = load_spot_1min(all_dates[j])
            if spot_prior is not None:
                break

        # Concatenate for stochastic seeding
        spot_combined = (
            pd.concat([spot_prior, spot_curr]).sort_index()
            if spot_prior is not None else spot_curr.copy()
        )

        # 1-min stochastics on combined → slice to current day
        stochs_1m = compute_stochs(spot_combined).loc[spot_curr.index[0]:]

        # 2-min: resample combined → stochs → slice to current day
        spot_2m_combined = resample_spot_2min(spot_combined)
        stochs_2m_full   = compute_stochs(spot_2m_combined)
        spot_2m_curr     = resample_spot_2min(spot_curr)
        stochs_2m        = stochs_2m_full.loc[spot_2m_curr.index[0]:]

        crosses_1m = detect_crosses(stochs_1m)
        crosses_2m = detect_crosses(stochs_2m)

        # 2-min cross lookup: (dir, level) → sorted timestamps
        lk: dict[tuple, list] = defaultdict(list)
        for c in crosses_2m:
            lk[(c['dir'], c['level'])].append(c['ts'])

        for cross in crosses_1m:
            ts  = cross['ts']
            d   = cross['dir']
            lv  = cross['level']
            ct  = ('↑' if d == 'UP' else '↓') + str(lv)

            if ts not in stochs_1m.index:
                continue

            row  = stochs_1m.loc[ts]
            s9v  = float(row['s9'])
            s14v = float(row['s14'])
            s40v = float(row['s40'])
            s60v = float(row['s60'])

            f30  = fwd(spot_curr, ts, 30)
            f60  = fwd(spot_curr, ts, 60)
            f90  = fwd(spot_curr, ts, 90)
            f_eod = round(float(spot_curr.iloc[-1]) - float(spot_curr.loc[ts]), 2) if ts in spot_curr.index else np.nan

            # 2-min confirmation: first same-type cross at or after 1-min ts,
            # but ONLY if it arrives before the 1-min signal is invalidated.
            # (If 1-min reverts through the level before 2-min fires, the signal is dead.)
            inv_ts = cross.get('invalidated_at')  # when 1-min killed this signal
            conf_ts, conf_delay = None, np.nan
            for c2_ts in lk[(d, lv)]:
                if c2_ts >= ts:
                    if inv_ts is None or c2_ts < inv_ts:
                        conf_ts    = c2_ts
                        conf_delay = round((c2_ts - ts).total_seconds() / 60, 1)
                    break  # only the first 2-min cross counts; if it's after invalidation → not confirmed

            is_bull    = (d == 'UP')
            cascade_ok = s40v >= CASCADE_BULL if is_bull else s40v <= CASCADE_BEAR
            s9_gas     = s9v  >= S9_GAS_BULL  if is_bull else s9v  <= S9_GAS_BEAR

            is_tp = np.nan
            if not np.isnan(f60):
                is_tp = bool(f60 > BIG_MOVE) if is_bull else bool(f60 < -BIG_MOVE)

            dir_f60 = f60 if is_bull else (-f60 if not np.isnan(f60) else np.nan)

            records.append({
                'date': date_str,
                'ts': ts,
                'time': ts.strftime('%H:%M'),
                'cross_type': ct,
                'direction': d,
                'level': lv,
                's9': round(s9v, 1),
                's14': round(s14v, 1),
                's40': round(s40v, 1),
                's60': round(s60v, 1),
                'cascade_ok': cascade_ok,
                's9_gas': s9_gas,
                'confirm_2m': conf_ts is not None,
                'confirm_2m_ts': conf_ts.strftime('%H:%M') if conf_ts else '',
                'confirm_delay_min': conf_delay,
                'invalidated_at': inv_ts.strftime('%H:%M') if inv_ts else 'EOD',
                'spot_at_signal': round(float(spot_curr.loc[ts]), 1) if ts in spot_curr.index else np.nan,
                'fwd30': f30,
                'fwd60': f60,
                'fwd90': f90,
                'fwd_eod': f_eod,
                'dir_fwd60': dir_f60,
                'is_tp': is_tp,
            })

    return pd.DataFrame(records)


# ── analysis helpers ──────────────────────────────────────────────────────────

def summarise(sub: pd.DataFrame, label: str) -> dict:
    n = len(sub)
    if n == 0:
        return {'label': label, 'n': 0, 'tp': 0, 'prec': np.nan, 'avg_dir_fwd60': np.nan}
    tp = int(sub['is_tp'].sum())
    return {
        'label': label, 'n': n, 'tp': tp,
        'prec': tp / n * 100,
        'avg_dir_fwd60': sub['dir_fwd60'].mean(),
    }


def print_filter_table(dv: pd.DataFrame, filters: list[tuple]):
    print(f"  {'Filter':<34} {'N':>5}  {'TP':>4}  {'Flat/FP':>7}  {'Prec%':>7}  {'AvgDirF60':>10}")
    print("  " + "-" * 68)
    for label, sub in filters:
        s = summarise(sub, label)
        fp = s['n'] - s['tp']
        prec = f"{s['prec']:6.1f}%" if not np.isnan(s['prec']) else '    —'
        avg  = f"{s['avg_dir_fwd60']:+9.1f}" if s['n'] > 0 else '       —'
        print(f"  {label:<34} {s['n']:>5}  {s['tp']:>4}  {fp:>7}  {prec}  {avg}")


# ── day detail view ───────────────────────────────────────────────────────────

def print_day_detail(df: pd.DataFrame, date_str: str):
    day = df[df['date'] == date_str]
    if day.empty:
        print(f"  No data for {date_str}")
        return
    spot_open  = day['spot_at_signal'].iloc[0] if len(day) > 0 else '?'
    print(f"\n{'='*80}")
    print(f"  {date_str}  |  prior_day_seeded=True")
    print(f"{'='*80}")
    hdr = f"  {'Time':<7} {'Cross':<5} {'s9':>6} {'s14':>6} {'s40':>6} {'s60':>6} {'Spot':>8}  {'f30':>7} {'f60':>7} {'f90':>7}  {'1m-valid-til':<13} {'2m-confirm':<11} {'delay':>5}  {'TP?'}"
    print(hdr)
    print("  " + "-" * 103)
    for _, r in day.iterrows():
        f30s = f"{r['fwd30']:+.1f}" if not pd.isna(r['fwd30']) else '    —'
        f60s = f"{r['fwd60']:+.1f}" if not pd.isna(r['fwd60']) else '    —'
        f90s = f"{r['fwd90']:+.1f}" if not pd.isna(r['fwd90']) else '    —'
        inv  = r.get('invalidated_at', 'EOD')
        conf = r['confirm_2m_ts'] if r['confirm_2m'] else 'NOT conf'
        dly  = f"{r['confirm_delay_min']:.0f}m" if not pd.isna(r['confirm_delay_min']) else ''
        tp   = '✓ TP' if r['is_tp'] else ('FP/Flat' if r['is_tp'] == False else '—')
        print(f"  {r['time']:<7} {r['cross_type']:<5} {r['s9']:>6.1f} {r['s14']:>6.1f} "
              f"{r['s40']:>6.1f} {r['s60']:>6.1f} {r['spot_at_signal']:>8.1f}  "
              f"{f30s:>7} {f60s:>7} {f90s:>7}  {inv:<13} {conf:<11} {dly:>5}  {tp}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    all_dates   = build_calendar()
    dates_2026  = [d for d in all_dates if d[:4] == '2026']
    print(f"CSV calendar: {len(all_dates)} total days  |  2026: {len(dates_2026)} days")

    df = process_days(dates_2026, all_dates)
    df.to_csv(os.path.join(OUT_DIR, 'stoch_dual_tf.csv'), index=False)
    print(f"Processed: {df['date'].nunique()} days  |  Total 1-min crosses: {len(df)}")
    print(f"Saved → research/outputs/stoch_dual_tf.csv\n")

    dv = df.dropna(subset=['is_tp']).copy()

    CROSS_TYPES = ['↑20', '↓20', '↑80', '↓80']

    filters = [
        ('All 1-min signals',        dv),
        ('+ Cascade (s40)',          dv[dv['cascade_ok']]),
        ('+ 2-min confirm',          dv[dv['confirm_2m']]),
        ('+ s9 not-out-of-gas',      dv[dv['s9_gas']]),
        ('+ Cascade + 2-min',        dv[dv['cascade_ok'] & dv['confirm_2m']]),
        ('+ Cascade + s9-gas',       dv[dv['cascade_ok'] & dv['s9_gas']]),
        ('+ 2-min + s9-gas',         dv[dv['confirm_2m'] & dv['s9_gas']]),
        ('+ All 3 (Casc+2m+s9gas)',  dv[dv['cascade_ok'] & dv['confirm_2m'] & dv['s9_gas']]),
    ]

    print("=" * 72)
    print("  NIFTY50 SPOT — STOCHASTIC DUAL-TIMEFRAME  (2026, CSV source)")
    print(f"  Big move >{BIG_MOVE}pts/60min | s9 gas >={S9_GAS_BULL}/≤{S9_GAS_BEAR} | cascade s40 >={CASCADE_BULL}/≤{CASCADE_BEAR}")
    print("=" * 72)
    print_filter_table(dv, filters)

    print(f"\n  {'─'*68}")
    print("  BREAKDOWN BY CROSS TYPE")
    print(f"  {'Cross':<7} {'N':>5}  {'TP':>4}  {'Prec%':>7}  {'AvgDirF60':>10}  {'2m-Rate':>8}  {'s9Gas%':>7}")
    for ct in CROSS_TYPES:
        sub = dv[dv['cross_type'] == ct]
        if len(sub) == 0: continue
        s  = summarise(sub, ct)
        cr = sub['confirm_2m'].mean() * 100
        gr = sub['s9_gas'].mean() * 100
        print(f"  {ct:<7} {s['n']:>5}  {s['tp']:>4}  {s['prec']:>6.1f}%  {s['avg_dir_fwd60']:>+9.1f}  {cr:>7.1f}%  {gr:>6.1f}%")

    print(f"\n  {'─'*68}")
    print("  PRECISION % BY CROSS TYPE × FILTER")
    col_labels  = ['All', '+Casc', '+2m', '+s9g', '+C+2m', '+C+s9', '+2m+s9', '+All3']
    filter_subs = [f[1] for f in filters]
    print(f"  {'':7}", end='')
    for cl in col_labels: print(f"  {cl:>7}", end='')
    print()
    for ct in CROSS_TYPES:
        print(f"  {ct:<7}", end='')
        for fsub in filter_subs:
            sub = fsub[fsub['cross_type'] == ct]
            if len(sub) == 0: print(f"  {'—':>7}", end='')
            else: print(f"  {sub['is_tp'].sum()/len(sub)*100:>6.0f}%", end='')
        print()

    print(f"\n  {'─'*68}")
    print("  2-MIN CONFIRMATION: SIGNAL FATE")
    confirmed   = dv[dv['confirm_2m']]
    unconfirmed = dv[~dv['confirm_2m']]
    a_p = dv['is_tp'].mean() * 100
    c_p = confirmed['is_tp'].mean()   * 100 if len(confirmed)   > 0 else 0
    u_p = unconfirmed['is_tp'].mean() * 100 if len(unconfirmed) > 0 else 0
    print(f"  All 1-min       (n={len(dv):3d}): prec={a_p:.1f}%  avg_dir_f60={dv['dir_fwd60'].mean():+.1f}")
    print(f"  2-min confirmed (n={len(confirmed):3d}): prec={c_p:.1f}%  avg_dir_f60={confirmed['dir_fwd60'].mean():+.1f}")
    print(f"  NOT confirmed   (n={len(unconfirmed):3d}): prec={u_p:.1f}%  avg_dir_f60={unconfirmed['dir_fwd60'].mean():+.1f}")
    kept = len(confirmed) / len(dv) * 100 if len(dv) > 0 else 0
    print(f"\n  → Kept {kept:.0f}% of signals. Precision {a_p:.1f}% → {c_p:.1f}%  (+{c_p-a_p:.1f}pp)")

    print(f"\n  {'─'*68}")
    print("  2-MIN CONFIRM DELAY (bucket → precision)")
    print(f"  {'Delay':>12}  {'N':>5}  {'TP%':>7}  {'AvgDirF60':>10}")
    for (lo, hi), lbl in [((0,2),'0–2 min'),((2,5),'2–5 min'),((5,10),'5–10 min'),((10,20),'10–20 min'),((20,9999),'>20 min')]:
        sub = confirmed[confirmed['confirm_delay_min'].between(lo, hi, inclusive='left')]
        if len(sub) == 0: continue
        print(f"  {lbl:>12}  {len(sub):>5}  {sub['is_tp'].mean()*100:>6.1f}%  {sub['dir_fwd60'].mean():>+9.1f}")

    print(f"\n  {'─'*68}")
    print(f"  s9 GAS ANALYSIS (>={S9_GAS_BULL}/≤{S9_GAS_BEAR})")
    print(f"  {'Cross':<7}  {'Gas-N':>6}  {'Gas-TP%':>8}  {'Gas-AvgF':>9}  {'NoGas-N':>7}  {'NoGas-TP%':>10}  {'NoGas-AvgF':>11}")
    for ct in CROSS_TYPES:
        sub = dv[dv['cross_type'] == ct]
        g   = sub[sub['s9_gas']]
        ng  = sub[~sub['s9_gas']]
        def ps(x): return f"{len(x):>6}  {x['is_tp'].mean()*100:>7.1f}%  {x['dir_fwd60'].mean():>+8.1f}" if len(x) else f"{'—':>6}  {'—':>7}   {'—':>8}"
        print(f"  {ct:<7}  {ps(g)}  {ps(ng)}")

    print(f"\n  {'─'*68}")
    print(f"  BIG MOVE CAPTURE (days with ≥1 TP)")
    total = dv['date'].nunique()
    for lbl, mask in [
        ('All 1-min',          dv['date'].notna()),
        ('+ 2-min confirm',    dv['confirm_2m']),
        ('+ Cascade',          dv['cascade_ok']),
        ('+ s9 gas',           dv['s9_gas']),
        ('+ Cascade + 2-min',  dv['cascade_ok'] & dv['confirm_2m']),
        ('+ All 3 filters',    dv['cascade_ok'] & dv['confirm_2m'] & dv['s9_gas']),
    ]:
        dc = dv[mask & dv['is_tp'].astype(bool)]['date'].nunique()
        print(f"  {lbl:<22}  {dc:>3}/{total} days  ({dc/total*100:.0f}%)")

    print(f"\n  {'─'*68}")
    print("  2-MIN CONFIRM RATE: TPs vs Flat/FP per cross type")
    print(f"  {'Cross':<7}  {'TP-n':>5}  {'TP-2m%':>8}  {'FlatFP-n':>8}  {'FlatFP-2m%':>11}")
    for ct in CROSS_TYPES:
        sub  = dv[dv['cross_type'] == ct]
        tp_s = sub[sub['is_tp'].astype(bool)]
        fp_s = sub[~sub['is_tp'].astype(bool)]
        cr_tp = f"{tp_s['confirm_2m'].mean()*100:.0f}%" if len(tp_s) else "—"
        cr_fp = f"{fp_s['confirm_2m'].mean()*100:.0f}%" if len(fp_s) else "—"
        print(f"  {ct:<7}  {len(tp_s):>5}  {cr_tp:>8}  {len(fp_s):>8}  {cr_fp:>11}")

    print(f"\n{'='*72}\n")

    # ── per-day detail for the two requested dates ──────────────────────────
    print_day_detail(df, '20260429')
    print_day_detail(df, '20260430')


if __name__ == '__main__':
    main()
