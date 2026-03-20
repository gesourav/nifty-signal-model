"""
Historical Baseline Builder for V14
====================================
Processes all available nifty_iv_data CSVs to compute "normal" levels of:
  - ATM straddle premium (as % of spot) by DTE and time-of-day
  - Average IV by DTE and time-of-day
  - IV percentile thresholds by DTE
  - Expected hourly straddle decay rate by DTE

Output: models/historical_baseline.pkl

Usage:
    python build_historical_baseline.py
"""

import os
import time
import warnings
from glob import glob

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

DATA_DIR = (
    '/Users/souravsmacbook/Desktop/python_projects/fin/'
    'algo_trading/daily_data/all_intraday_data'
)
OUTPUT_PATH = (
    '/Users/souravsmacbook/Desktop/python_projects/fin/'
    'nifty-signal-model/models/historical_baseline.pkl'
)

TIME_BUCKETS = [
    '09:15', '09:45', '10:15', '10:45', '11:15', '11:45',
    '12:15', '12:45', '13:15', '13:45', '14:15', '14:45', '15:15',
]

_BUCKET_MINUTES = []
for _b in TIME_BUCKETS:
    _h, _m = map(int, _b.split(':'))
    _BUCKET_MINUTES.append(_h * 60 + _m)


def _assign_time_bucket(time_str):
    h, m = map(int, time_str.split(':'))
    total = h * 60 + m
    best_idx = 0
    best_diff = abs(total - _BUCKET_MINUTES[0])
    for idx, bm in enumerate(_BUCKET_MINUTES[1:], 1):
        diff = abs(total - bm)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx
    return TIME_BUCKETS[best_idx]


def extract_atm_data(csv_path, verbose=False):
    """
    Lightweight extraction of ATM straddle premium, IV, spot, and DTE
    from a single CSV.  Skips the full-chain aggregates that V13 computes.
    """
    fname = os.path.basename(csv_path)
    date_str = fname.split('_')[0]

    try:
        df = pd.read_csv(csv_path)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    except Exception as e:
        if verbose:
            print(f"  ERROR reading {fname}: {e}")
        return None

    try:
        trade_date = pd.to_datetime(date_str, format='%Y%m%d')
        expiry_date = pd.to_datetime(df['expiry_date'].iloc[0])
        dte = max(0, (expiry_date - trade_date).days)
    except Exception:
        dte = 5

    strikes = sorted(df['strike'].unique())
    if len(strikes) < 5:
        return None
    strike_diffs = np.diff(strikes)
    strike_step = int(np.median(strike_diffs[strike_diffs > 0]))

    df['minute'] = df['Timestamp'].dt.floor('T')
    df = df.drop_duplicates(
        subset=['minute', 'strike', 'type', 'expiry_date'], keep='last',
    )

    timestamps = sorted(df['minute'].unique())

    rows = []
    for ts in timestamps:
        snap = df[df['minute'] == ts]
        if len(snap) == 0:
            continue

        spot = snap['underlying_price'].iloc[0]
        atm_strike = round(spot / strike_step) * strike_step

        ce_atm = snap[(snap['type'] == 'CE') & (snap['strike'] == atm_strike)]
        pe_atm = snap[(snap['type'] == 'PE') & (snap['strike'] == atm_strike)]

        if len(ce_atm) == 0 or len(pe_atm) == 0:
            continue

        ce_last = ce_atm['last_price'].iloc[0]
        pe_last = pe_atm['last_price'].iloc[0]
        ce_iv = ce_atm['implied_volatility'].iloc[0]
        pe_iv = pe_atm['implied_volatility'].iloc[0]

        if pd.isna(ce_last) or pd.isna(pe_last) or ce_last <= 0 or pe_last <= 0:
            continue

        straddle = ce_last + pe_last
        straddle_pct = straddle / spot * 100
        avg_iv = np.nan
        if not (pd.isna(ce_iv) or pd.isna(pe_iv)):
            avg_iv = (ce_iv + pe_iv) / 2

        rows.append({
            'timestamp': ts,
            'date': date_str,
            'dte': dte,
            'spot': spot,
            'atm_straddle_premium': straddle,
            'atm_straddle_pct': straddle_pct,
            'ce_atm_last': ce_last,
            'pe_atm_last': pe_last,
            'ce_atm_iv': ce_iv,
            'pe_atm_iv': pe_iv,
            'avg_iv': avg_iv,
        })

    if not rows:
        return None

    result = pd.DataFrame(rows)
    result['time_of_day'] = pd.to_datetime(result['timestamp']).dt.strftime('%H:%M')

    if verbose:
        print(f"  {fname}: {len(result)} rows, DTE={dte}, "
              f"straddle_pct={result['atm_straddle_pct'].median():.3f}%")

    return result


def build_baseline(data_dir=DATA_DIR, output_path=OUTPUT_PATH, verbose=True):
    T0 = time.time()

    if verbose:
        print("=" * 72)
        print("  HISTORICAL BASELINE BUILDER (V14)")
        print("=" * 72)

    files = sorted(glob(os.path.join(data_dir, '*_nifty_iv_data.csv')))
    if verbose:
        print(f"\n  Found {len(files)} data files")

    all_data = []
    for i, fpath in enumerate(files):
        result = extract_atm_data(fpath, verbose=False)
        if result is not None:
            all_data.append(result)

        if verbose and ((i + 1) % 20 == 0 or i == len(files) - 1):
            n_ok = len(all_data)
            print(f"  [{i+1}/{len(files)}] processed — "
                  f"{n_ok} valid so far ({time.time()-T0:.0f}s)")

    if not all_data:
        raise ValueError("No data extracted from any file")

    combined = pd.concat(all_data, ignore_index=True)
    combined['time_bucket'] = combined['time_of_day'].apply(_assign_time_bucket)

    if verbose:
        print(f"\n  Total rows: {len(combined):,}")
        print(f"  Date range: {combined['date'].min()} to {combined['date'].max()}")
        print(f"  Unique days: {combined['date'].nunique()}")
        print(f"  DTE distribution:")
        for dte in sorted(combined['dte'].unique()):
            n_days = combined[combined['dte'] == dte]['date'].nunique()
            print(f"    DTE={dte}: {n_days} days")

    # ------------------------------------------------------------------
    # 1. Straddle premium (% of spot) by DTE + time bucket
    # ------------------------------------------------------------------
    straddle_by_dte_time = combined.groupby(['dte', 'time_bucket']).agg(
        straddle_pct_p25=('atm_straddle_pct', lambda x: x.quantile(0.25)),
        straddle_pct_median=('atm_straddle_pct', 'median'),
        straddle_pct_p75=('atm_straddle_pct', lambda x: x.quantile(0.75)),
        straddle_pct_p90=('atm_straddle_pct', lambda x: x.quantile(0.90)),
        straddle_pct_mean=('atm_straddle_pct', 'mean'),
        straddle_pct_std=('atm_straddle_pct', 'std'),
        n_samples=('atm_straddle_pct', 'count'),
    ).reset_index()

    # ------------------------------------------------------------------
    # 2. IV by DTE + time bucket
    # ------------------------------------------------------------------
    iv_by_dte_time = combined.groupby(['dte', 'time_bucket']).agg(
        iv_p25=('avg_iv', lambda x: x.quantile(0.25)),
        iv_median=('avg_iv', 'median'),
        iv_p75=('avg_iv', lambda x: x.quantile(0.75)),
        iv_p90=('avg_iv', lambda x: x.quantile(0.90)),
        iv_mean=('avg_iv', 'mean'),
        iv_std=('avg_iv', 'std'),
    ).reset_index()

    # ------------------------------------------------------------------
    # 3. Overall IV distribution by DTE (for real-time percentile ranking)
    # ------------------------------------------------------------------
    iv_distributions = {}
    for dte in sorted(combined['dte'].unique()):
        dte_data = combined[combined['dte'] == dte]['avg_iv'].dropna()
        if len(dte_data) >= 10:
            iv_distributions[int(dte)] = {
                'values': np.sort(dte_data.values),
                'p10': float(dte_data.quantile(0.10)),
                'p25': float(dte_data.quantile(0.25)),
                'p50': float(dte_data.quantile(0.50)),
                'p75': float(dte_data.quantile(0.75)),
                'p90': float(dte_data.quantile(0.90)),
                'mean': float(dte_data.mean()),
                'std': float(dte_data.std()),
            }

    # ------------------------------------------------------------------
    # 4. Hourly decay rate by DTE
    # ------------------------------------------------------------------
    decay_rates = []
    for (date, dte), grp in combined.groupby(['date', 'dte']):
        if len(grp) < 20:
            continue
        grp = grp.sort_values('timestamp')
        ts = pd.to_datetime(grp['timestamp'])
        hours_from_open = (ts - ts.iloc[0]).dt.total_seconds() / 3600

        first_30 = grp[hours_from_open <= 0.5]['atm_straddle_pct'].median()
        last_30_mask = hours_from_open >= (hours_from_open.max() - 0.5)
        last_30 = grp[last_30_mask]['atm_straddle_pct'].median()

        if pd.notna(first_30) and pd.notna(last_30) and first_30 > 0:
            total_hours = hours_from_open.max()
            if total_hours > 0:
                decay_rates.append({
                    'date': date,
                    'dte': dte,
                    'hourly_decay_pct_pts': (first_30 - last_30) / total_hours,
                    'total_decay_pct': (first_30 - last_30) / first_30 * 100,
                    'open_straddle_pct': first_30,
                    'close_straddle_pct': last_30,
                })

    decay_df = pd.DataFrame(decay_rates) if decay_rates else pd.DataFrame()

    if len(decay_df) > 0:
        decay_by_dte = decay_df.groupby('dte').agg(
            hourly_decay_median=('hourly_decay_pct_pts', 'median'),
            hourly_decay_mean=('hourly_decay_pct_pts', 'mean'),
            hourly_decay_std=('hourly_decay_pct_pts', 'std'),
            total_decay_median=('total_decay_pct', 'median'),
            total_decay_mean=('total_decay_pct', 'mean'),
            n_days=('date', 'count'),
        ).reset_index()
    else:
        decay_by_dte = pd.DataFrame()

    # ------------------------------------------------------------------
    # Assemble and save
    # ------------------------------------------------------------------
    baseline = {
        'straddle_by_dte_time': straddle_by_dte_time,
        'iv_by_dte_time': iv_by_dte_time,
        'iv_distributions': iv_distributions,
        'decay_by_dte': decay_by_dte,
        'raw_decay': decay_df,
        'date_range': (combined['date'].min(), combined['date'].max()),
        'n_days': int(combined['date'].nunique()),
        'n_files': len(files),
        'build_time': time.strftime('%Y-%m-%d %H:%M:%S'),
    }

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    joblib.dump(baseline, output_path)

    if verbose:
        print(f"\n  --- BASELINE SUMMARY ---")
        print(f"  Straddle by DTE+Time: {len(straddle_by_dte_time)} entries")
        print(f"  IV by DTE+Time: {len(iv_by_dte_time)} entries")
        print(f"  IV distributions: {len(iv_distributions)} DTEs")
        print(f"  Decay rates: {len(decay_df)} day-observations")

        if len(decay_by_dte) > 0:
            print(f"\n  Straddle % of spot by DTE (opening 30min median):")
            for _, row in decay_by_dte.iterrows():
                dte_mask = decay_df['dte'] == row['dte']
                open_med = decay_df.loc[dte_mask, 'open_straddle_pct'].median()
                print(f"    DTE={int(row['dte'])}: opens ~{open_med:.3f}%, "
                      f"decays {row['hourly_decay_median']:.4f}%/hr, "
                      f"total {row['total_decay_median']:.1f}% "
                      f"({int(row['n_days'])} days)")

        print(f"\n  IV distribution by DTE:")
        for dte in sorted(iv_distributions.keys()):
            d = iv_distributions[dte]
            print(f"    DTE={dte}: median={d['p50']:.2f}, "
                  f"p25={d['p25']:.2f}, p75={d['p75']:.2f}, p90={d['p90']:.2f}")

        print(f"\n  Saved to: {output_path}")
        print(f"  Total time: {time.time()-T0:.0f}s")
        print("=" * 72)

    return baseline


if __name__ == '__main__':
    build_baseline()
