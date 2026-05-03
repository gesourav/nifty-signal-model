"""
Sideways/consolidation day deep dive
Apr 22 (prior: Apr 21) and Feb 10 (prior: Feb 9)

Looking for: what do stochastic cascade + iv_slope look like on days
where market goes nowhere? How does the framework behave — does it
correctly sit out, or does it fire false signals all day?
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"

DAYS = [
    ('20260422', '20260421'),
    ('20260210', '20260209'),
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


def get_dte(df):
    """Get DTE from expiry_date column."""
    if 'expiry_date' not in df.columns:
        return None
    exp = pd.to_datetime(df['expiry_date'].dropna().iloc[0])
    day_date = df.index[0].date()
    return (exp.date() - day_date).days


def build_features(df):
    spot_ts = df.groupby(level=0)['underlying_price'].mean()
    iv_skew_r, pcr_r, ce_atm_r, pe_atm_r = {}, {}, {}, {}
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

        ce_atm_r[ts] = ce.iloc[(ce['strike'] - sp).abs().values.argmin()]['last_price']
        pe_atm_r[ts] = pe.iloc[(pe['strike'] - sp).abs().values.argmin()]['last_price']

        for _, row in ce.iterrows():
            s = row['strike']; v = row.get('volume', 0) or 0; p = row['last_price']
            ce_run_vol[s] = ce_run_vol.get(s, 0) + v
            ce_run_pv[s]  = ce_run_pv.get(s, 0) + p * v
            ce_av_r[ts]    = ce_av_r.get(ts, 0)
            if ce_run_vol[s] > 0 and p > ce_run_pv[s] / ce_run_vol[s]:
                ce_av_r[ts] = ce_av_r.get(ts, 0) + 1
        for _, row in pe.iterrows():
            s = row['strike']; v = row.get('volume', 0) or 0; p = row['last_price']
            pe_run_vol[s] = pe_run_vol.get(s, 0) + v
            pe_run_pv[s]  = pe_run_pv.get(s, 0) + p * v
            pe_av_r[ts]    = pe_av_r.get(ts, 0)
            if pe_run_vol[s] > 0 and p > pe_run_pv[s] / pe_run_vol[s]:
                pe_av_r[ts] = pe_av_r.get(ts, 0) + 1
        ce_av_r[ts] = ce_av_r.get(ts, 0) / max(len(ce), 1)
        pe_av_r[ts] = pe_av_r.get(ts, 0) / max(len(pe), 1)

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
    })


def print_timeline(feats, stochs, spot, date_str, dte):
    print(f"\n  {'Time':<6} {'spot':>6} {'s60':>5} {'s9':>5} {'s14':>5} {'s40':>5}  "
          f"{'skew':>7} {'slope':>7} {'pcr':>6} {'ce_av':>6} {'pe_av':>6} "
          f"{'strad':>6} {'strad%':>7}  signal?")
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
        s9_v  = stochs['s9'].iloc[idx]
        s14_v = stochs['s14'].iloc[idx]
        s40_v = stochs['s40'].iloc[idx]
        f = feats.reindex([ts])
        iv_s  = f['iv_skew'].iloc[0] if len(f) else np.nan
        iv_sl = f['iv_skew_slope'].iloc[0] if len(f) else np.nan
        pcr   = f['pcr_oi'].iloc[0] if len(f) else np.nan
        ce_av = f['ce_av'].iloc[0] if len(f) else np.nan
        pe_av = f['pe_av'].iloc[0] if len(f) else np.nan
        strad = f['straddle'].iloc[0] if len(f) else np.nan
        strad_pct = strad / sp * 100 if not np.isnan(strad) and sp > 0 else np.nan

        # Apply current rule logic — would we signal at this candle?
        signal = ''
        if s60_v >= 20 and stochs['s60'].iloc[max(0, idx-1)] < 20:  # just crossed above 20
            if not np.isnan(iv_sl):
                if iv_sl < -0.15 and s40_v > 70:
                    signal = '→ BULL ✓'
                elif iv_sl > 0.15:
                    signal = '  (skip-bull: slope+)'
                else:
                    signal = '  (skip-bull: s40/slope weak)'
        elif s60_v < 80 and stochs['s60'].iloc[max(0, idx-1)] >= 80:  # just crossed below 80
            if not np.isnan(iv_sl):
                if iv_sl > 0.15 and s40_v < 30:
                    signal = '→ BEAR ✓'
                elif iv_sl < -0.15:
                    signal = '  (skip-bear: slope-)'
                else:
                    signal = '  (skip-bear: s40/slope weak)'
        elif s60_v < 20 and stochs['s60'].iloc[max(0, idx-1)] >= 20:  # just crossed below 20
            if not np.isnan(iv_sl):
                if iv_sl > 0.15 and s40_v < 30:
                    signal = '→ BEAR CONFIRM ✓'
                else:
                    signal = '  (skip-bear)'

        zone = ' BULL' if s60_v >= 80 else (' BEAR' if s60_v <= 20 else '')
        print(f"  {ts.strftime('%H:%M'):<6} {sp:>6.0f} {s60_v:>5.1f} {s9_v:>5.1f} "
              f"{s14_v:>5.1f} {s40_v:>5.1f}  "
              f"{iv_s:>7.3f} {iv_sl:>+7.3f} {pcr:>6.3f} {ce_av:>6.3f} {pe_av:>6.3f} "
              f"{strad:>6.1f} {strad_pct:>6.2f}%{zone}  {signal}")


def detect_all_crosses(feats, stochs, spot, date_str):
    """Detect every s60 cross and show what rule says + what happened."""
    s60 = stochs['s60']
    idx_list = stochs.index.tolist()
    crosses = []

    for i in range(1, len(idx_list)):
        prev_ts, now_ts = idx_list[i-1], idx_list[i]
        s60p, s60n = s60.iloc[i-1], s60.iloc[i]
        s40n = stochs['s40'].iloc[i]
        s9n  = stochs['s9'].iloc[i]
        s14n = stochs['s14'].iloc[i]

        cross_type = None
        if s60p < 20 and s60n >= 20:   cross_type = '↑ABOVE 20'
        elif s60p >= 20 and s60n < 20: cross_type = '↓BELOW 20'
        elif s60p < 80 and s60n >= 80: cross_type = '↑ABOVE 80'
        elif s60p >= 80 and s60n < 80: cross_type = '↓BELOW 80'
        if cross_type is None:
            continue

        f = feats.reindex([now_ts])
        iv_sl = f['iv_skew_slope'].iloc[0] if len(f) else np.nan
        ce_av = f['ce_av'].iloc[0] if len(f) else np.nan
        pe_av = f['pe_av'].iloc[0] if len(f) else np.nan
        strad = f['straddle'].iloc[0] if len(f) else np.nan
        sp    = spot.iloc[i]

        fwd30_i = spot.index.searchsorted(now_ts + pd.Timedelta(minutes=30))
        fwd60_i = spot.index.searchsorted(now_ts + pd.Timedelta(minutes=60))
        fwd30 = spot.iloc[fwd30_i] - sp if fwd30_i < len(spot) else np.nan
        fwd60 = spot.iloc[fwd60_i] - sp if fwd60_i < len(spot) else np.nan

        # Rule verdict
        if cross_type == '↑ABOVE 20':
            if np.isnan(iv_sl): verdict = 'NO DATA'
            elif iv_sl < -0.15 and s40n > 70: verdict = 'BULL SIGNAL'
            elif iv_sl > 0.15:  verdict = 'skip (slope+, fear)'
            else:               verdict = 'skip (slope flat/s40 weak)'
        elif cross_type == '↓BELOW 80':
            if np.isnan(iv_sl): verdict = 'NO DATA'
            elif iv_sl > 0.15 and s40n < 30: verdict = 'BEAR WARN'
            elif iv_sl < -0.15: verdict = 'skip (slope-, no fear)'
            else:               verdict = 'skip (slope flat/s40 weak)'
        elif cross_type == '↓BELOW 20':
            if np.isnan(iv_sl): verdict = 'NO DATA'
            elif iv_sl > 0.15 and s40n < 30: verdict = 'BEAR CONFIRM'
            elif iv_sl < -0.15: verdict = 'skip (slope-, no fear)'
            else:               verdict = 'skip (slope flat/s40 weak)'
        elif cross_type == '↑ABOVE 80':
            verdict = 'TREND ENTRY (bull zone)'
        else:
            verdict = '—'

        crosses.append(dict(
            ts=now_ts, cross=cross_type,
            s9=round(s9n,1), s14=round(s14n,1), s40=round(s40n,1), s60=round(s60n,1),
            iv_slope=round(iv_sl,3) if not np.isnan(iv_sl) else np.nan,
            ce_av=round(ce_av,3) if not np.isnan(ce_av) else np.nan,
            pe_av=round(pe_av,3) if not np.isnan(pe_av) else np.nan,
            strad=round(strad,1) if not np.isnan(strad) else np.nan,
            fwd30=round(fwd30,1) if not np.isnan(fwd30) else np.nan,
            fwd60=round(fwd60,1) if not np.isnan(fwd60) else np.nan,
            verdict=verdict,
        ))

    return crosses


def main():
    for target, prior in DAYS:
        prior_df  = load_full(prior)
        target_df = load_full(target)
        prior_spot  = prior_df.groupby(level=0)['underlying_price'].mean()
        target_spot = target_df.groupby(level=0)['underlying_price'].mean()

        combined   = pd.concat([prior_spot, target_spot]).sort_index()
        all_stochs = compute_stochs(combined)
        mask       = all_stochs.index.date == pd.Timestamp(target).date()
        day_stochs = all_stochs[mask]
        day_spot   = combined[mask]

        dte = get_dte(target_df)
        day_of_week = pd.Timestamp(target).strftime('%A')

        open_p  = day_spot.iloc[0]
        close_p = day_spot.iloc[-1]
        move    = close_p - open_p
        hi      = day_spot.max()
        lo      = day_spot.min()
        rng     = hi - lo

        print(f"\n{'='*90}")
        print(f"  {target} ({day_of_week}) — SIDEWAYS")
        print(f"  Open={open_p:.0f}  Close={close_p:.0f}  Move={move:+.0f}  "
              f"Range={rng:.0f}  High={hi:.0f}  Low={lo:.0f}")
        print(f"  DTE={dte}  Prior day={prior}")
        prior_s60_eod = all_stochs[all_stochs.index.date == pd.Timestamp(prior).date()]['s60'].iloc[-1]
        print(f"  Prior day s60 EOD: {prior_s60_eod:.1f}")
        print(f"{'='*90}")

        print(f"\nBuilding features...")
        feats = build_features(target_df)
        print("Done.")

        # Straddle open/close
        strad_open  = feats['straddle'].dropna().iloc[0]
        strad_close = feats['straddle'].dropna().iloc[-1]
        strad_open_pct  = strad_open  / open_p  * 100
        strad_close_pct = strad_close / close_p * 100
        print(f"\n  Straddle: open={strad_open:.1f} ({strad_open_pct:.2f}%)  "
              f"close={strad_close:.1f} ({strad_close_pct:.2f}%)  "
              f"change={strad_close-strad_open:+.1f}")

        # iv_skew arc
        skew_open  = feats['iv_skew'].dropna().iloc[0]
        skew_close = feats['iv_skew'].dropna().iloc[-1]
        skew_min   = feats['iv_skew'].min()
        skew_max   = feats['iv_skew'].max()
        print(f"  iv_skew arc: open={skew_open:.3f}  min={skew_min:.3f}  "
              f"max={skew_max:.3f}  close={skew_close:.3f}")

        print_timeline(feats, day_stochs, day_spot, target, dte)

        # All s60 crosses with verdicts
        crosses = detect_all_crosses(feats, day_stochs, day_spot, target)
        print(f"\n  ALL s60 CROSSES ({len(crosses)} total):")
        print(f"  {'Time':<6} {'Cross':<14} {'s9':>5} {'s14':>5} {'s40':>5} {'s60':>5}  "
              f"{'slope':>7} {'ce_av':>6} {'pe_av':>6} {'strad':>6}  "
              f"{'fwd30':>6} {'fwd60':>6}  Verdict")
        print(f"  {'-'*6} {'-'*14} {'-'*5} {'-'*5} {'-'*5} {'-'*5}  "
              f"{'-'*7} {'-'*6} {'-'*6} {'-'*6}  "
              f"{'-'*6} {'-'*6}  {'-'*25}")
        for c in crosses:
            sl_s  = f"{c['iv_slope']:+.3f}" if not np.isnan(c['iv_slope']) else '   N/A'
            f30   = f"{c['fwd30']:+.1f}"    if not np.isnan(c['fwd30'])    else '   N/A'
            f60   = f"{c['fwd60']:+.1f}"    if not np.isnan(c['fwd60'])    else '   N/A'
            strad = f"{c['strad']:.1f}"     if not np.isnan(c['strad'])    else '  N/A'
            print(f"  {pd.Timestamp(c['ts']).strftime('%H:%M'):<6} {c['cross']:<14} "
                  f"{c['s9']:>5} {c['s14']:>5} {c['s40']:>5} {c['s60']:>5}  "
                  f"{sl_s:>7} {c['ce_av']:>6.3f} {c['pe_av']:>6.3f} {strad:>6}  "
                  f"{f30:>6} {f60:>6}  {c['verdict']}")

        # Count signals fired vs skipped
        fired  = [c for c in crosses if 'SIGNAL' in c['verdict'] or 'WARN' in c['verdict'] or 'CONFIRM' in c['verdict'] or 'ENTRY' in c['verdict']]
        skipped = [c for c in crosses if 'skip' in c['verdict']]
        print(f"\n  Summary: {len(crosses)} total crosses → "
              f"{len(fired)} would fire, {len(skipped)} skipped, "
              f"{len(crosses)-len(fired)-len(skipped)} no data")
        if fired:
            print(f"  *** FIRED signals (should be 0 on sideways day) ***")
            for c in fired:
                f60 = f"{c['fwd60']:+.1f}" if not np.isnan(c['fwd60']) else 'N/A'
                print(f"    {pd.Timestamp(c['ts']).strftime('%H:%M')} {c['cross']} "
                      f"slope={c['iv_slope']:+.3f} s40={c['s40']} → {c['verdict']}  fwd60={f60}")


if __name__ == '__main__':
    main()
