"""
Volatile/choppy day analysis — Apr 20, Mar 20, Mar 16
Pattern: sharp moves in both directions, multiple direction reversals intraday
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"

DAYS = [
    ('20260420', '20260417', 'VOLATILE', 'Down→up 9:25→sharp fall 9:45→sharp up 12:50→fall'),
    ('20260320', '20260319', 'VOLATILE', 'Volatile'),
    ('20260316', '20260313', 'VOLATILE', 'Volatile'),
]


def stoch_d(series, k, sk, d):
    lo = series.rolling(k, min_periods=k).min()
    hi = series.rolling(k, min_periods=k).max()
    rng = hi - lo
    raw_k = np.where(rng > 0, 100 * (series - lo) / rng, 50.0)
    k_s = pd.Series(raw_k, index=series.index).rolling(sk, min_periods=1).mean()
    return k_s.rolling(d, min_periods=1).mean()


def compute_stochs(spot):
    return pd.DataFrame({
        's9':  stoch_d(spot, 9,  1, 3),
        's14': stoch_d(spot, 14, 1, 3),
        's40': stoch_d(spot, 40, 1, 4),
        's60': stoch_d(spot, 60, 1, 10),
    }, index=spot.index)


def load_full(date_str):
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    df = pd.read_csv(path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp']).dt.floor('1min')
    df = df.set_index('Timestamp').sort_index()
    return df.between_time('09:15', '15:30')


def build_features(df):
    spot_ts = df.groupby(level=0)['underlying_price'].mean()
    iv_skew_r, pcr_r, ce_atm_r, pe_atm_r = {}, {}, {}, {}
    ce_oi_r, pe_oi_r = {}, {}
    ce_av_r, pe_av_r = {}, {}
    ce_run_vol, ce_run_pv = {}, {}
    pe_run_vol, pe_run_pv = {}, {}

    for ts in sorted(df.index.unique()):
        grp = df.loc[ts]
        if isinstance(grp, pd.Series):
            grp = grp.to_frame().T
        sp = spot_ts.get(ts, np.nan)
        if np.isnan(sp):
            continue

        ce = grp[grp['type'] == 'CE']
        pe = grp[grp['type'] == 'PE']
        if len(ce) == 0 or len(pe) == 0:
            continue

        ce_oi = ce['oi'].sum()
        pe_oi = pe['oi'].sum()
        if ce_oi > 0 and pe_oi > 0:
            ce_iv = (ce['implied_volatility'] * ce['oi']).sum() / ce_oi
            pe_iv = (pe['implied_volatility'] * pe['oi']).sum() / pe_oi
            iv_skew_r[ts] = pe_iv - ce_iv
            pcr_r[ts] = pe_oi / ce_oi
            ce_oi_r[ts] = ce_oi
            pe_oi_r[ts] = pe_oi

        ce_atm_idx = (ce['strike'] - sp).abs().values.argmin()
        pe_atm_idx = (pe['strike'] - sp).abs().values.argmin()
        ce_atm_r[ts] = ce.iloc[ce_atm_idx]['last_price']
        pe_atm_r[ts] = pe.iloc[pe_atm_idx]['last_price']

        ce_above = 0
        for _, row in ce.iterrows():
            s = row['strike']
            v = row.get('volume', 0) or 0
            p = row['last_price']
            ce_run_vol[s] = ce_run_vol.get(s, 0) + v
            ce_run_pv[s] = ce_run_pv.get(s, 0) + p * v
            if ce_run_vol[s] > 0 and p > ce_run_pv[s] / ce_run_vol[s]:
                ce_above += 1
        pe_above = 0
        for _, row in pe.iterrows():
            s = row['strike']
            v = row.get('volume', 0) or 0
            p = row['last_price']
            pe_run_vol[s] = pe_run_vol.get(s, 0) + v
            pe_run_pv[s] = pe_run_pv.get(s, 0) + p * v
            if pe_run_vol[s] > 0 and p > pe_run_pv[s] / pe_run_vol[s]:
                pe_above += 1
        ce_av_r[ts] = ce_above / max(len(ce), 1)
        pe_av_r[ts] = pe_above / max(len(pe), 1)

    iv_skew = pd.Series(iv_skew_r)
    return pd.DataFrame({
        'spot': spot_ts,
        'iv_skew': iv_skew,
        'iv_skew_slope': iv_skew.diff(5),
        'pcr_oi': pd.Series(pcr_r),
        'ce_av': pd.Series(ce_av_r),
        'pe_av': pd.Series(pe_av_r),
        'atm_ce': pd.Series(ce_atm_r),
        'atm_pe': pd.Series(pe_atm_r),
        'straddle': pd.Series(ce_atm_r) + pd.Series(pe_atm_r),
        'ce_oi': pd.Series(ce_oi_r),
        'pe_oi': pd.Series(pe_oi_r),
    })


def print_timeline(feats, stochs, spot, date_str):
    """Full timeline at 5-min intervals showing all s60 cross events."""
    print(f"\n  {'Time':<6} {'spot':>6} {'s60':>5} {'s9':>5} {'s14':>5} {'s40':>5}  "
          f"{'skew':>7} {'slope':>7} {'pcr':>6} {'ce_av':>6} {'pe_av':>6} "
          f"{'strad':>6} {'strad%':>6}  verdict")

    prev_s60 = None
    snap = pd.date_range(
        f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} 09:15",
        f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} 15:30",
        freq='5min'
    )
    for t in snap:
        idx = stochs.index.searchsorted(t)
        if idx >= len(stochs):
            continue
        ts = stochs.index[idx]
        sp = spot.iloc[idx]
        s60_v = stochs['s60'].iloc[idx]
        s9_v = stochs['s9'].iloc[idx]
        s14_v = stochs['s14'].iloc[idx]
        s40_v = stochs['s40'].iloc[idx]
        f = feats.reindex([ts])
        iv_s = f['iv_skew'].iloc[0] if len(f) else np.nan
        iv_sl = f['iv_skew_slope'].iloc[0] if len(f) else np.nan
        pcr = f['pcr_oi'].iloc[0] if len(f) else np.nan
        ce_av = f['ce_av'].iloc[0] if len(f) else np.nan
        pe_av = f['pe_av'].iloc[0] if len(f) else np.nan
        strad = f['straddle'].iloc[0] if len(f) else np.nan
        strad_pct = strad / sp * 100 if not np.isnan(strad) and sp > 0 else np.nan

        # detect s60 cross events
        cross = ''
        if prev_s60 is not None:
            if prev_s60 < 20 <= s60_v:
                cross = '↑20'
            elif prev_s60 >= 20 > s60_v:
                cross = '↓20'
            elif prev_s60 < 80 <= s60_v:
                cross = '↑80'
            elif prev_s60 >= 80 > s60_v:
                cross = '↓80'

        # verdict
        verdict = ''
        if cross:
            skip_iv_window = ts.hour == 9 and ts.minute < 25
            if skip_iv_window:
                verdict = f'[{cross}] skip (opening window)'
            elif np.isnan(iv_sl):
                verdict = f'[{cross}] iv_slope=NaN'
            elif cross in ('↑20', '↑80'):
                # bull signal
                if cross == '↑80':
                    # TREND ENTRY — needs slope < -0.25
                    if iv_sl < -0.25:
                        s40_ok = s40_v > 70
                        verdict = f'[{cross}] TREND ENTRY ✓ (slope={iv_sl:+.3f}, s40={s40_v:.0f}{"✓" if s40_ok else "✗"})'
                    else:
                        verdict = f'[{cross}] skip (slope={iv_sl:+.3f} not <-0.25)'
                else:
                    # ↑20 reversal
                    if iv_sl < -0.15 and s40_v > 70:
                        verdict = f'[{cross}] BULL ENTRY ✓ (slope={iv_sl:+.3f}, s40={s40_v:.0f})'
                    elif iv_sl > 0.15:
                        verdict = f'[{cross}] skip (slope={iv_sl:+.3f} fear building)'
                    elif s40_v <= 70:
                        verdict = f'[{cross}] skip (s40={s40_v:.0f} weak)'
                    else:
                        verdict = f'[{cross}] ambiguous (slope={iv_sl:+.3f})'
            elif cross in ('↓80', '↓20'):
                # bear signal
                if cross == '↓20':
                    if iv_sl > 0.15 and s40_v < 30:
                        verdict = f'[{cross}] BEAR CONFIRM ✓ (slope={iv_sl:+.3f}, s40={s40_v:.0f})'
                    elif iv_sl < -0.15:
                        verdict = f'[{cross}] skip (slope={iv_sl:+.3f} fear deflating)'
                    else:
                        verdict = f'[{cross}] ambiguous (slope={iv_sl:+.3f})'
                else:
                    # ↓80
                    if iv_sl > 0.15 and s40_v < 30:
                        verdict = f'[{cross}] BEAR WARN ✓ (slope={iv_sl:+.3f}, s40={s40_v:.0f})'
                    elif iv_sl < -0.15:
                        verdict = f'[{cross}] skip (slope={iv_sl:+.3f} fear deflating)'
                    else:
                        verdict = f'[{cross}] ambiguous (slope={iv_sl:+.3f})'

        prev_s60 = s60_v

        flag = ' <<<' if cross else ''
        print(f"  {ts.strftime('%H:%M'):<6} {sp:>6.0f} {s60_v:>5.1f} {s9_v:>5.1f} "
              f"{s14_v:>5.1f} {s40_v:>5.1f}  "
              f"{iv_s:>7.3f} {iv_sl:>+7.3f} {pcr:>6.3f} {ce_av:>6.3f} {pe_av:>6.3f} "
              f"{strad:>6.1f} {strad_pct:>5.2f}%  {verdict}{flag}")


def print_iv_slope_distribution(feats, date_str):
    """Distribution of iv_slope sign for consolidation detection."""
    slopes = feats['iv_skew_slope'].dropna()
    # exclude opening 10 min
    market_open = pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} 09:25")
    slopes = slopes[slopes.index >= market_open]
    n = len(slopes)
    if n == 0:
        print("  No slopes available")
        return
    pos = (slopes > 0.15).sum()
    neg = (slopes < -0.15).sum()
    flat = n - pos - neg
    print(f"\n  iv_slope sign distribution (excluding opening 10min, threshold=0.15):")
    print(f"  Positive (bear): {pos}/{n} = {100*pos/n:.0f}%")
    print(f"  Negative (bull): {neg}/{n} = {100*neg/n:.0f}%")
    print(f"  Flat (ambiguous): {flat}/{n} = {100*flat/n:.0f}%")
    dom = max(pos, neg) / n * 100
    if dom > 65:
        print(f"  → TREND DAY signature (dominant direction {dom:.0f}%)")
    elif dom < 45:
        print(f"  → CONSOLIDATION signature (no direction dominates, max={dom:.0f}%)")
    else:
        print(f"  → MIXED/VOLATILE (dominant direction {dom:.0f}%)")


def print_s60_cross_summary(feats, stochs, spot, date_str):
    """Print all s60 crosses with forward returns."""
    prev_s60 = None
    crosses = []
    for i, (ts, row) in enumerate(stochs.iterrows()):
        s60_v = row['s60']
        if prev_s60 is not None:
            cross_type = None
            if prev_s60 < 20 <= s60_v:
                cross_type = '↑20'
            elif prev_s60 >= 20 > s60_v:
                cross_type = '↓20'
            elif prev_s60 < 80 <= s60_v:
                cross_type = '↑80'
            elif prev_s60 >= 80 > s60_v:
                cross_type = '↓80'
            if cross_type:
                sp_now = spot.iloc[i] if i < len(spot) else np.nan
                fwd60_idx = spot.index.searchsorted(ts + pd.Timedelta(minutes=60))
                fwd60 = spot.iloc[fwd60_idx] - sp_now if fwd60_idx < len(spot) else np.nan
                f = feats.reindex([ts])
                iv_sl = f['iv_skew_slope'].iloc[0] if len(f) else np.nan
                s40_v = row['s40']
                crosses.append((ts, cross_type, sp_now, s40_v, iv_sl, fwd60))
        prev_s60 = s60_v

    print(f"\n  All s60 crosses (n={len(crosses)}):")
    print(f"  {'Time':<6} {'cross':<5} {'spot':>6} {'s40':>5} {'iv_slope':>9} {'fwd60':>7}  signal?")
    skip_ts = pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} 09:25")
    for ts, ct, sp, s40, iv_sl, fwd60 in crosses:
        if ts < skip_ts:
            sig = 'skip (opening)'
        elif np.isnan(iv_sl):
            sig = 'iv_slope=NaN'
        elif ct in ('↑20', '↑80'):
            thr = -0.25 if ct == '↑80' else -0.15
            s40_thr = 70
            if iv_sl < thr and s40 > s40_thr:
                sig = f'FIRE {"TREND" if ct=="↑80" else "BULL"} ✓'
            elif iv_sl > 0.15:
                sig = f'skip (slope={iv_sl:+.3f})'
            elif s40 <= s40_thr:
                sig = f'skip (s40={s40:.0f})'
            else:
                sig = f'ambiguous (slope={iv_sl:+.3f})'
        else:
            s40_thr = 30
            thr = 0.15
            if iv_sl > thr and s40 < s40_thr:
                sig = f'FIRE BEAR ✓'
            elif iv_sl < -0.15:
                sig = f'skip (slope={iv_sl:+.3f})'
            else:
                sig = f'ambiguous (slope={iv_sl:+.3f})'
        fwd_str = f'{fwd60:+.1f}' if not np.isnan(fwd60) else 'n/a'
        iv_str = f'{iv_sl:+.3f}' if not np.isnan(iv_sl) else '  NaN'
        print(f"  {ts.strftime('%H:%M'):<6} {ct:<5} {sp:>6.0f} {s40:>5.1f} {iv_str:>9} {fwd_str:>7}  {sig}")


def main():
    for target, prior, day_type, desc in DAYS:
        prior_path = os.path.join(DATA_DIR, f"{prior}_nifty_iv_data.csv")
        if not os.path.exists(prior_path):
            print(f"\n  WARNING: prior day {prior} not found, skipping {target}")
            continue
        target_path = os.path.join(DATA_DIR, f"{target}_nifty_iv_data.csv")
        if not os.path.exists(target_path):
            print(f"\n  WARNING: target day {target} not found, skipping")
            continue

        prior_df = load_full(prior)
        target_df = load_full(target)
        prior_spot = prior_df.groupby(level=0)['underlying_price'].mean()
        target_spot = target_df.groupby(level=0)['underlying_price'].mean()

        combined = pd.concat([prior_spot, target_spot]).sort_index()
        all_stochs = compute_stochs(combined)
        mask = all_stochs.index.date == pd.Timestamp(target).date()
        day_stochs = all_stochs[mask]
        day_spot = combined[mask]

        print(f"\n{'='*100}")
        print(f"  {target} — {day_type}: {desc}")
        open_p = day_spot.iloc[0]
        close_p = day_spot.iloc[-1]
        high_p = day_spot.max()
        low_p = day_spot.min()
        print(f"  Open={open_p:.0f}  Close={close_p:.0f}  High={high_p:.0f}  Low={low_p:.0f}  "
              f"Range={high_p-low_p:.0f}  Move={close_p-open_p:+.0f}")
        print(f"{'='*100}")

        print(f"  Building features...")
        feats = build_features(target_df)

        print_iv_slope_distribution(feats, target)
        print_s60_cross_summary(feats, day_stochs, day_spot, target)
        print_timeline(feats, day_stochs, day_spot, target)


if __name__ == '__main__':
    main()
