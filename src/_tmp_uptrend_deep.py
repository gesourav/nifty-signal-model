"""
Apr 21, Apr 17, Apr 13 — uptrend day deep dive
Looking for: what makes a bear reversal attempt FAIL on a bull day?
Symmetric question to what we solved for downtrend days.

On uptrend days, s60 repeatedly tries to cross ↓BELOW 80 and ↓BELOW 20.
We need: when does that signal a real reversal vs just a pullback?
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"

DAYS = [
    ('20260421', '20260420', 'UP', +169),
    ('20260417', '20260416', 'UP', +223),
    ('20260413', '20260410', 'UP', +183),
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
    })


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
        zone = ' BULL' if s60_v >= 80 else (' BEAR' if s60_v <= 20 else '')
        print(f"  {ts.strftime('%H:%M'):<6} {sp:>6.0f} {s60_v:>5.1f} {s9_v:>5.1f} "
              f"{s14_v:>5.1f} {s40_v:>5.1f}  "
              f"{iv_s:>7.3f} {iv_sl:>+7.3f} {pcr:>6.3f} {ce_av:>6.3f} {pe_av:>6.3f} "
              f"{strad:>6.1f} {strad_pct:>6.2f}%{zone}")


def print_snap(ts_str, feats, stochs, spot, date_str, label):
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
    iv_s  = f['iv_skew'].iloc[0] if len(f) else np.nan
    iv_sl = f['iv_skew_slope'].iloc[0] if len(f) else np.nan
    pcr   = f['pcr_oi'].iloc[0] if len(f) else np.nan
    ce_av = f['ce_av'].iloc[0] if len(f) else np.nan
    pe_av = f['pe_av'].iloc[0] if len(f) else np.nan
    strad = f['straddle'].iloc[0] if len(f) else np.nan
    atm_ce = f['atm_ce'].iloc[0] if len(f) else np.nan
    atm_pe = f['atm_pe'].iloc[0] if len(f) else np.nan
    strad_pct = strad / sp * 100 if not np.isnan(strad) and sp > 0 else np.nan

    print(f"\n  ── {label}")
    print(f"     {actual.strftime('%H:%M')}  spot={sp:.0f}")
    print(f"     stochs:  s9={s9:.1f}  s14={s14:.1f}  s40={s40:.1f}  s60={s60:.1f}")
    print(f"     skew:    iv_skew={iv_s:.3f}  slope={iv_sl:+.3f}  pcr={pcr:.3f}")
    print(f"     VWAP:    ce_av={ce_av:.3f}  pe_av={pe_av:.3f}")
    print(f"     premium: CE={atm_ce:.1f}  PE={atm_pe:.1f}  "
          f"straddle={strad:.1f} ({strad_pct:.2f}%)")
    print(f"     forward: fwd30={fwd30:+.1f}  fwd60={fwd60:+.1f}")

    # Symmetric verdict to downtrend rules
    bear_cascade_ok = s40 < 30
    iv_fear_building = not np.isnan(iv_sl) and iv_sl > 0.1
    pe_av_rising = not np.isnan(pe_av) and pe_av > 0.3
    ce_av_falling = not np.isnan(ce_av) and ce_av < 0.8

    verdict_parts = []
    if s9 < 20 and s14 < 20:
        if s40 < 30:
            verdict_parts.append(f"CASCADE FULL DOWN (s9/s14/s40 all low) ✓ → REAL BEAR")
        else:
            verdict_parts.append(f"CASCADE PARTIAL (s40={s40:.0f} not <30) ✗ → pullback only")
    else:
        verdict_parts.append(f"FAST STOCHS NOT LOW (s9={s9:.0f} s14={s14:.0f}) ✗")

    if not np.isnan(iv_sl):
        if iv_sl > 0.1:
            verdict_parts.append(f"iv_slope positive +{iv_sl:.3f} (fear building) → BEAR confirmed")
        elif iv_sl < -0.1:
            verdict_parts.append(f"iv_slope negative {iv_sl:.3f} (fear deflating) → pullback only, skip")
        else:
            verdict_parts.append(f"iv_slope flat {iv_sl:+.3f} → ambiguous")

    if not np.isnan(pe_av):
        if pe_av > 0.5:
            verdict_parts.append(f"pe_av={pe_av:.3f} (PEs above VWAP — put buying) → bearish")
        else:
            verdict_parts.append(f"pe_av={pe_av:.3f} (PEs not above VWAP) → not bearish")

    for v in verdict_parts:
        print(f"     → {v}")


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

        open_p = day_spot.iloc[0]
        close_p = day_spot.iloc[-1]

        print(f"\n{'='*85}")
        print(f"  {target} — UP +{move}pts")
        print(f"  Open={open_p:.0f}  Close={close_p:.0f}  "
              f"High={day_spot.max():.0f}  Low={day_spot.min():.0f}  "
              f"Range={day_spot.max()-day_spot.min():.0f}")
        print(f"{'='*85}")

        print(f"\nBuilding features...")
        feats = build_features(target_df)
        print("Done.")

        print_timeline(feats, day_stochs, day_spot, target)

        print(f"\n  BEAR REVERSAL ATTEMPTS (s60 ↓BELOW 80 or ↓BELOW 20):")

        if target == '20260421':
            # Apr 21: s60 crossed below 80 at 10:25, 11:26, 12:41, 14:35
            # and below 20 at 11:40, 13:05, 13:51, 14:13
            for ts_s, lbl in [
                ('10:25', '↓BELOW 80 (10:25) — first bear warn'),
                ('11:26', '↓BELOW 80 (11:26)'),
                ('11:40', '↓BELOW 20 (11:40) — deep pullback'),
                ('11:45', '↑ABOVE 20 (11:45) — recovery after deep pull'),
                ('13:05', '↓BELOW 20 (13:05) — second deep pull'),
                ('13:17', '↑ABOVE 20 (13:17) — recovery'),
                ('13:51', '↓BELOW 20 (13:51)'),
                ('14:25', '↑ABOVE 80 (14:25) — late bull entry'),
            ]:
                print_snap(ts_s, feats, day_stochs, day_spot, target, lbl)

        elif target == '20260417':
            # Apr 17: s60 crossed below 80 multiple times, briefly below 20 at 12:39
            for ts_s, lbl in [
                ('09:32', '↓BELOW 80 (09:32) — immediate pullback from open'),
                ('10:39', '↓BELOW 80 (10:39)'),
                ('12:01', '↓BELOW 80 (12:01)'),
                ('12:39', '↓BELOW 20 (12:39) — deepest pull of the day'),
                ('13:04', '↑ABOVE 20 (13:04) — recovery'),
                ('14:31', '↓BELOW 80 (14:31) — late'),
            ]:
                print_snap(ts_s, feats, day_stochs, day_spot, target, lbl)

        elif target == '20260413':
            # Apr 13: complex day — gap down at open, recovered, then uptrend
            # Morning: ↓BELOW 80 at 09:16, ↓BELOW 20 at 09:22 (opening gap)
            # Recovery: ↑ABOVE 80 at 10:23
            # Multiple ↓BELOW 80 attempts: 11:30, 12:05, 12:57, 14:09
            for ts_s, lbl in [
                ('09:16', '↓BELOW 80 (09:16) — gap open bear'),
                ('09:22', '↓BELOW 20 (09:22) — deep gap low'),
                ('10:05', '↑ABOVE 20 (10:05) — recovery attempt'),
                ('10:23', '↑ABOVE 80 (10:23) — re-enters bull zone'),
                ('11:30', '↓BELOW 80 (11:30) — first afternoon pull'),
                ('11:32', '↑ABOVE 80 (11:32) — immediate recovery'),
                ('12:05', '↓BELOW 80 (12:05)'),
                ('12:57', '↓BELOW 80 (12:57) — sustained pull'),
                ('14:09', '↓BELOW 80 (14:09)'),
                ('15:13', '↓BELOW 20 (15:13) — EOD fall'),
            ]:
                print_snap(ts_s, feats, day_stochs, day_spot, target, lbl)


if __name__ == '__main__':
    main()
