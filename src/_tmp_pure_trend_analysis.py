"""
Pure trend day analysis — stochastic cascade + iv_skew_slope
Tests: Apr 21, Apr 17, Apr 13 (uptrend) and Mar 27, Mar 13, Mar 11 (downtrend)
Each day uses prior day's EOD s60 as seed for continuous context.
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"

DAYS = [
    # (target_day, prior_day, expected_direction)
    ('20260421', '20260420', 'UP'),
    ('20260417', '20260416', 'UP'),
    ('20260413', '20260410', 'UP'),
    ('20260327', '20260325', 'DOWN'),
    ('20260313', '20260312', 'DOWN'),
    ('20260311', '20260310', 'DOWN'),
]


def stoch_d(series: pd.Series, period_k: int, smooth_k: int, period_d: int) -> pd.Series:
    lo = series.rolling(period_k, min_periods=period_k).min()
    hi = series.rolling(period_k, min_periods=period_k).max()
    rng = hi - lo
    raw_k = np.where(rng > 0, 100 * (series - lo) / rng, 50.0)
    k = pd.Series(raw_k, index=series.index).rolling(smooth_k, min_periods=1).mean()
    return k.rolling(period_d, min_periods=1).mean()


def compute_stochs(spot: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        's9':  stoch_d(spot, 9,  1, 3),
        's14': stoch_d(spot, 14, 1, 3),
        's40': stoch_d(spot, 40, 1, 4),
        's60': stoch_d(spot, 60, 1, 10),
    }, index=spot.index)


def load_day_full(date_str: str):
    """Load full day: spot, iv_skew (OI-weighted PE_IV - CE_IV), pcr_oi."""
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    if not os.path.exists(path):
        return None, None
    df = pd.read_csv(path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp']).dt.floor('1min')
    df = df.set_index('Timestamp').sort_index()
    df = df.between_time('09:15', '15:30')
    if len(df) < 80:
        return None, None

    spot = df.groupby(level=0)['underlying_price'].mean()

    # iv_skew = OI-weighted PE_IV - CE_IV per minute
    skew_records = {}
    pcr_records = {}
    for ts, grp in df.groupby(level=0):
        ce = grp[grp['type'] == 'CE']
        pe = grp[grp['type'] == 'PE']
        if len(ce) == 0 or len(pe) == 0:
            continue
        ce_oi = ce['oi'].sum()
        pe_oi = pe['oi'].sum()
        if ce_oi > 0 and pe_oi > 0:
            ce_iv_w = (ce['implied_volatility'] * ce['oi']).sum() / ce_oi
            pe_iv_w = (pe['implied_volatility'] * pe['oi']).sum() / pe_oi
            skew_records[ts] = pe_iv_w - ce_iv_w
            pcr_records[ts] = pe_oi / ce_oi

    iv_skew = pd.Series(skew_records)
    pcr_oi = pd.Series(pcr_records)
    iv_skew_slope = iv_skew.diff(5)  # 5-candle change

    feats = pd.DataFrame({
        'spot': spot,
        'iv_skew': iv_skew,
        'iv_skew_slope': iv_skew_slope,
        'pcr_oi': pcr_oi,
    }).dropna(subset=['spot'])

    return feats, spot


def analyze_day(target: str, prior: str, direction: str):
    prior_feats, prior_spot = load_day_full(prior)
    target_feats, target_spot = load_day_full(target)

    if prior_feats is None or target_feats is None:
        print(f"  ERROR: missing data for {target} or {prior}")
        return

    # Compute s60 seed from prior day
    prior_stochs = compute_stochs(prior_feats['spot'])
    prior_eod_s60 = prior_stochs['s60'].iloc[-1]
    prior_eod_s40 = prior_stochs['s40'].iloc[-1]
    prior_eod_s14 = prior_stochs['s14'].iloc[-1]
    prior_eod_s9  = prior_stochs['s9'].iloc[-1]

    # Combine prior + target spot for continuous stoch computation
    combined_spot = pd.concat([prior_feats['spot'], target_feats['spot']]).sort_index()
    combined_stochs = compute_stochs(combined_spot)

    # Slice to target day only
    target_mask = combined_stochs.index.date == pd.Timestamp(target).date()
    day_stochs = combined_stochs[target_mask]
    day_spot = combined_spot[target_mask]

    open_price = day_spot.iloc[0]
    close_price = day_spot.iloc[-1]
    day_move = close_price - open_price
    day_high = day_spot.max()
    day_low = day_spot.min()

    print(f"\n{'='*80}")
    print(f"  {target} — Expected {direction}trend")
    print(f"  Open={open_price:.0f}  Close={close_price:.0f}  Move={day_move:+.0f}  "
          f"Range={day_high - day_low:.0f}")
    print(f"  Prior day ({prior}) EOD: s60={prior_eod_s60:.1f}  s40={prior_eod_s40:.1f}  "
          f"s14={prior_eod_s14:.1f}  s9={prior_eod_s9:.1f}")
    print(f"{'='*80}")

    # Detect all s60 crosses
    s60 = day_stochs['s60']
    s9  = day_stochs['s9']
    s14 = day_stochs['s14']
    s40 = day_stochs['s40']
    idx = day_stochs.index.tolist()

    crosses = []
    for i in range(1, len(idx)):
        prev_ts, now_ts = idx[i-1], idx[i]
        s60p, s60n = s60.iloc[i-1], s60.iloc[i]

        for cross_type, cond in [
            ('↑ABOVE 20', s60p < 20 and s60n >= 20),
            ('↓BELOW 20', s60p >= 20 and s60n < 20),
            ('↑ABOVE 80', s60p < 80 and s60n >= 80),
            ('↓BELOW 80', s60p >= 80 and s60n < 80),
        ]:
            if not cond:
                continue

            # Get options features at this moment
            ts_feats = target_feats.reindex([now_ts])
            iv_skew_val = ts_feats['iv_skew'].iloc[0] if len(ts_feats) > 0 else np.nan
            iv_slope = ts_feats['iv_skew_slope'].iloc[0] if len(ts_feats) > 0 else np.nan
            pcr = ts_feats['pcr_oi'].iloc[0] if len(ts_feats) > 0 else np.nan

            # fwd60 spot move
            fwd_idx = day_spot.index.searchsorted(now_ts + pd.Timedelta(minutes=60))
            fwd60 = day_spot.iloc[fwd_idx] - day_spot.loc[now_ts] if fwd_idx < len(day_spot) else np.nan

            # Verdict based on rules
            if cross_type == '↑ABOVE 20':
                if not np.isnan(iv_slope):
                    verdict = 'BULL SIGNAL ✓' if iv_slope < 0 else 'FALSE (skip)'
                else:
                    verdict = 'NO FEAT DATA'
            elif cross_type == '↓BELOW 80':
                if not np.isnan(iv_slope):
                    verdict = 'BEAR WARN ✓' if iv_slope > 0 else 'FALSE (skip)'
                else:
                    verdict = 'NO FEAT DATA'
            elif cross_type == '↓BELOW 20':
                if not np.isnan(iv_slope):
                    verdict = 'BEAR CONFIRM ✓' if iv_slope > 0 else 'FALSE (skip)'
                else:
                    verdict = 'NO FEAT DATA'
            elif cross_type == '↑ABOVE 80':
                verdict = 'TREND ENTRY (bull zone)'
            else:
                verdict = '—'

            crosses.append({
                'ts': now_ts,
                'cross': cross_type,
                's9': round(s9.iloc[i], 1),
                's14': round(s14.iloc[i], 1),
                's40': round(s40.iloc[i], 1),
                's60': round(s60n, 1),
                'iv_skew': round(iv_skew_val, 3) if not np.isnan(iv_skew_val) else np.nan,
                'iv_slope': round(iv_slope, 3) if not np.isnan(iv_slope) else np.nan,
                'pcr': round(pcr, 3) if not np.isnan(pcr) else np.nan,
                'fwd60': round(fwd60, 1) if not np.isnan(fwd60) else np.nan,
                'verdict': verdict,
            })

    if crosses:
        print(f"  {'Time':<8} {'Cross':<14} {'s9':>5} {'s14':>5} {'s40':>5} {'s60':>5}  "
              f"{'iv_skew':>8} {'iv_slope':>10} {'pcr':>6} {'fwd60':>7}  Verdict")
        print(f"  {'-'*8} {'-'*14} {'-'*5} {'-'*5} {'-'*5} {'-'*5}  "
              f"{'-'*8} {'-'*10} {'-'*6} {'-'*7}  {'-'*20}")
        for c in crosses:
            ts_str = pd.Timestamp(c['ts']).strftime('%H:%M')
            iv_s = f"{c['iv_skew']:.3f}" if not np.isnan(c['iv_skew']) else '  N/A'
            sl_s = f"{c['iv_slope']:+.3f}" if not np.isnan(c['iv_slope']) else '   N/A'
            pcr_s = f"{c['pcr']:.3f}" if not np.isnan(c['pcr']) else ' N/A'
            fwd_s = f"{c['fwd60']:+.1f}" if not np.isnan(c['fwd60']) else '  N/A'
            print(f"  {ts_str:<8} {c['cross']:<14} {c['s9']:>5} {c['s14']:>5} "
                  f"{c['s40']:>5} {c['s60']:>5}  {iv_s:>8} {sl_s:>10} {pcr_s:>6} "
                  f"{fwd_s:>7}  {c['verdict']}")
    else:
        print("  No s60 crosses detected this day.")

    # Snapshot s60 level every 30 min to show trend behavior
    print(f"\n  s60 level snapshots (every 30min):")
    snap_times = pd.date_range(
        f"{target[:4]}-{target[4:6]}-{target[6:8]} 09:15",
        f"{target[:4]}-{target[4:6]}-{target[6:8]} 15:30",
        freq='30min'
    )
    for t in snap_times:
        closest_idx = s60.index.searchsorted(t)
        if closest_idx >= len(s60):
            continue
        actual_ts = s60.index[closest_idx]
        s60_val = s60.iloc[closest_idx]
        spot_val = day_spot.iloc[closest_idx] if closest_idx < len(day_spot) else np.nan
        # iv_skew at this time
        if actual_ts in target_feats.index:
            iv_s = target_feats.loc[actual_ts, 'iv_skew']
            iv_sl = target_feats.loc[actual_ts, 'iv_skew_slope']
            print(f"    {actual_ts.strftime('%H:%M')}  spot={spot_val:.0f}  s60={s60_val:.1f}  "
                  f"iv_skew={iv_s:.3f}  iv_slope={iv_sl:+.3f}")
        else:
            print(f"    {actual_ts.strftime('%H:%M')}  spot={spot_val:.0f}  s60={s60_val:.1f}")


def main():
    print("Pure Trend Day Analysis — Stochastic Cascade + iv_skew_slope")
    print("="*80)
    print("Testing hypothesis: on pure trend days, s60 stays in zone (>80 or <20)")
    print("and iv_skew_slope confirms the trend direction all day.")
    print()

    for target, prior, direction in DAYS:
        analyze_day(target, prior, direction)

    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")


if __name__ == '__main__':
    main()
