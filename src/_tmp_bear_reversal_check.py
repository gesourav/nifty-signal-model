"""
Mar 27 and Mar 13 deep dive — same lens as Mar 11
Focus: reversal attempts, s40 level, straddle expansion, ce_av/pe_av
"""
import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"

DAYS = [
    ('20260327', '20260325', 'DOWN', -252),
    ('20260313', '20260312', 'DOWN', -299),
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

    # VWAP fraction: ce_av, pe_av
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

        # VWAP fraction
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


def print_reversal_snapshot(ts_str, feats, stochs, spot, date_str, label):
    t = pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} {ts_str}")
    idx = stochs.index.searchsorted(t)
    if idx >= len(stochs):
        idx = len(stochs) - 1
    actual = stochs.index[idx]
    sp = spot.iloc[idx]
    s9 = stochs['s9'].iloc[idx]
    s14 = stochs['s14'].iloc[idx]
    s40 = stochs['s40'].iloc[idx]
    s60 = stochs['s60'].iloc[idx]

    fwd30_idx = spot.index.searchsorted(actual + pd.Timedelta(minutes=30))
    fwd60_idx = spot.index.searchsorted(actual + pd.Timedelta(minutes=60))
    fwd30 = spot.iloc[fwd30_idx] - sp if fwd30_idx < len(spot) else np.nan
    fwd60 = spot.iloc[fwd60_idx] - sp if fwd60_idx < len(spot) else np.nan

    f = feats.reindex([actual])
    iv_s = f['iv_skew'].iloc[0] if len(f) else np.nan
    iv_sl = f['iv_skew_slope'].iloc[0] if len(f) else np.nan
    pcr = f['pcr_oi'].iloc[0] if len(f) else np.nan
    ce_av = f['ce_av'].iloc[0] if len(f) else np.nan
    pe_av = f['pe_av'].iloc[0] if len(f) else np.nan
    strad = f['straddle'].iloc[0] if len(f) else np.nan
    atm_ce = f['atm_ce'].iloc[0] if len(f) else np.nan
    atm_pe = f['atm_pe'].iloc[0] if len(f) else np.nan

    # straddle as % of spot
    strad_pct = strad / sp * 100 if not np.isnan(strad) and sp > 0 else np.nan

    print(f"\n  ── {label} ──  {actual.strftime('%H:%M')}  spot={sp:.0f}")
    print(f"     stochs:  s9={s9:.1f}  s14={s14:.1f}  s40={s40:.1f}  s60={s60:.1f}")
    print(f"     skew:    iv_skew={iv_s:.3f}  slope={iv_sl:+.3f}  pcr={pcr:.3f}")
    print(f"     VWAP:    ce_av={ce_av:.3f}  pe_av={pe_av:.3f}")
    print(f"     premium: CE={atm_ce:.1f}  PE={atm_pe:.1f}  "
          f"straddle={strad:.1f} ({strad_pct:.2f}% of spot)")
    print(f"     forward: fwd30={fwd30:+.1f}  fwd60={fwd60:+.1f}")

    # Verdict using Mar 11 learnings
    s40_ok = s40 > 70
    strad_expanding = True  # need session context — will note
    skew_ok = not np.isnan(iv_sl) and iv_sl < -0.1

    verdict_parts = []
    if s9 > 80 and s14 > 80:
        if s40 > 70:
            verdict_parts.append("CASCADE FULL (s9/s14/s40 all high) ✓")
        else:
            verdict_parts.append(f"CASCADE PARTIAL (s40={s40:.0f} not >70) ✗")
    else:
        verdict_parts.append(f"FAST STOCHS WEAK (s9={s9:.0f} s14={s14:.0f}) ✗")

    if not np.isnan(iv_sl):
        if iv_sl < -0.1:
            verdict_parts.append("iv_slope negative (fear deflating) ✓")
        elif iv_sl > 0.1:
            verdict_parts.append("iv_slope positive (fear building) ✗")
        else:
            verdict_parts.append("iv_slope flat (ambiguous)")

    if not np.isnan(ce_av):
        if ce_av < 0.1:
            verdict_parts.append(f"ce_av={ce_av:.3f} (calls universally below VWAP) ✗")
        elif ce_av > 0.25:
            verdict_parts.append(f"ce_av={ce_av:.3f} (calls recovering VWAP) ✓")

    for v in verdict_parts:
        print(f"     → {v}")


def print_timeline(feats, stochs, spot, date_str):
    print(f"\n  {'Time':<6} {'spot':>6} {'s60':>5} {'s9':>5} {'s14':>5} {'s40':>5}  "
          f"{'skew':>7} {'slope':>7} {'pcr':>6} {'ce_av':>6} {'pe_av':>6} "
          f"{'strad':>6} {'strad%':>7}")
    snap = pd.date_range(
        f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} 09:15",
        f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} 15:30",
        freq='15min'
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
        zone = ' BEAR' if s60_v <= 20 else (' BULL' if s60_v >= 80 else '')
        print(f"  {ts.strftime('%H:%M'):<6} {sp:>6.0f} {s60_v:>5.1f} {s9_v:>5.1f} "
              f"{s14_v:>5.1f} {s40_v:>5.1f}  "
              f"{iv_s:>7.3f} {iv_sl:>+7.3f} {pcr:>6.3f} {ce_av:>6.3f} {pe_av:>6.3f} "
              f"{strad:>6.1f} {strad_pct:>6.2f}%{zone}")


def main():
    for target, prior, direction, move in DAYS:
        prior_df = load_full(prior)
        target_df = load_full(target)
        prior_spot = prior_df.groupby(level=0)['underlying_price'].mean()
        target_spot = target_df.groupby(level=0)['underlying_price'].mean()

        combined = pd.concat([prior_spot, target_spot]).sort_index()
        all_stochs = compute_stochs(combined)
        mask = all_stochs.index.date == pd.Timestamp(target).date()
        day_stochs = all_stochs[mask]
        day_spot = combined[mask]

        print(f"\n{'='*80}")
        print(f"  {target} — DOWN {move}pts")
        print(f"  Open={day_spot.iloc[0]:.0f}  Close={day_spot.iloc[-1]:.0f}  "
              f"High={day_spot.max():.0f}  Low={day_spot.min():.0f}  "
              f"Range={day_spot.max()-day_spot.min():.0f}")
        print(f"{'='*80}")

        print(f"\nBuilding features for {target}...")
        feats = build_features(target_df)
        print("Done.")

        print_timeline(feats, day_stochs, day_spot, target)

        print(f"\n  KEY REVERSAL ATTEMPTS:")

        if target == '20260327':
            # Reversal attempts: 10:29, 11:03, 11:46, 12:25, 13:49, 14:52
            for ts_s, lbl in [
                ('10:29', 'Attempt ↑20 (10:29)'),
                ('11:03', 'Attempt ↑20 (11:03)'),
                ('11:46', 'Attempt ↑20 (11:46)'),
                ('12:25', 'Attempt ↑20 (12:25)'),
                ('12:34', 'Brief ↑80 spike (12:34)'),
                ('13:49', 'Attempt ↑20 (13:49)'),
            ]:
                print_reversal_snapshot(ts_s, feats, day_stochs, day_spot, target, lbl)

        elif target == '20260313':
            # Mar 13: false bull spike at 11:01-11:34, bear resumed at 12:15
            for ts_s, lbl in [
                ('10:52', 'Attempt ↑20 (10:52) — before false spike'),
                ('11:01', 'Spike ↑80 (11:01) — false bull TREND ENTRY'),
                ('11:34', 'Spike ↑80 (11:34) — second spike peak'),
                ('12:15', 'Bear resume ↓20 (12:15) — the real bear signal'),
                ('13:32', 'Attempt ↑20 (13:32)'),
                ('14:07', 'Attempt ↑20 (14:07)'),
            ]:
                print_reversal_snapshot(ts_s, feats, day_stochs, day_spot, target, lbl)


if __name__ == '__main__':
    main()
