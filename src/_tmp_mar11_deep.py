"""
Mar 11 deep dive — 3 reversal attempts on a downtrend day
Prior day (Mar 10) provides continuous s60 seed.

Focus: at each ↑ABOVE 20 cross (09:34, 12:08, 13:26), what do
full options chain features say? Why did the 13:26 attempt fail
despite s9/s14 > 80?

Features per snapshot:
  stochastics: s9, s14, s40, s60
  iv_skew, iv_skew_slope (5-candle diff)
  pcr_oi
  ce_av, pe_av  (fraction of strikes above session VWAP)
  atm_ce_price, atm_pe_price, atm_straddle
  atm_ce_stoch_s60, atm_pe_stoch_s60
  atm_ce_iv, atm_pe_iv
  gex_net (gamma exposure: sum of delta*gamma*oi, signed CE-PE)
  spot_vwap_gap (spot - rolling VWAP)
  oi_delta_ce, oi_delta_pe  (OI change from session start)
"""

import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
PRIOR_DATE  = '20260310'
TARGET_DATE = '20260311'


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


def load_full(date_str: str):
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    df = pd.read_csv(path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp']).dt.floor('1min')
    df = df.set_index('Timestamp').sort_index()
    df = df.between_time('09:15', '15:30')
    return df


def build_minute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build per-minute aggregate features from raw options chain."""
    records = {}

    # Session VWAP per side (for ce_av/pe_av)
    ce_df = df[df['type'] == 'CE'].copy()
    pe_df = df[df['type'] == 'PE'].copy()

    spot_ts = df.groupby(level=0)['underlying_price'].mean()

    # Running VWAP per strike
    # ce_av = fraction of strikes where last_price > session VWAP at that moment
    def session_vwap_fraction(side_df):
        """Per minute: fraction of strikes trading above their session VWAP so far."""
        result = {}
        running_vol = {}  # strike -> cumulative volume
        running_vwap_num = {}  # strike -> cumulative price*volume

        for ts in sorted(side_df.index.unique()):
            grp = side_df.loc[ts]
            if isinstance(grp, pd.Series):
                grp = grp.to_frame().T

            above_count = 0
            total_count = 0
            for _, row in grp.iterrows():
                strike = row['strike']
                price = row['last_price']
                vol = row.get('volume', 0)
                if pd.isna(vol):
                    vol = 0
                running_vol[strike] = running_vol.get(strike, 0) + vol
                running_vwap_num[strike] = running_vwap_num.get(strike, 0) + price * vol

                if running_vol[strike] > 0:
                    vwap = running_vwap_num[strike] / running_vol[strike]
                    if price > vwap:
                        above_count += 1
                total_count += 1

            if total_count > 0:
                result[ts] = above_count / total_count
        return pd.Series(result)

    ce_av = session_vwap_fraction(ce_df)
    pe_av = session_vwap_fraction(pe_df)

    # Per minute: iv_skew, pcr_oi, atm prices, atm IV, GEX
    iv_skew_records = {}
    pcr_records = {}
    atm_ce_price = {}
    atm_pe_price = {}
    atm_ce_iv = {}
    atm_pe_iv = {}
    gex_records = {}
    total_ce_oi = {}
    total_pe_oi = {}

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

        ce_oi_sum = ce['oi'].sum()
        pe_oi_sum = pe['oi'].sum()

        if ce_oi_sum > 0 and pe_oi_sum > 0:
            ce_iv_w = (ce['implied_volatility'] * ce['oi']).sum() / ce_oi_sum
            pe_iv_w = (pe['implied_volatility'] * pe['oi']).sum() / pe_oi_sum
            iv_skew_records[ts] = pe_iv_w - ce_iv_w
            pcr_records[ts] = pe_oi_sum / ce_oi_sum
            total_ce_oi[ts] = ce_oi_sum
            total_pe_oi[ts] = pe_oi_sum

        # ATM strike
        ce_atm_idx = (ce['strike'] - sp).abs().values.argmin()
        pe_atm_idx = (pe['strike'] - sp).abs().values.argmin()
        atm_ce_price[ts] = ce.iloc[ce_atm_idx]['last_price']
        atm_pe_price[ts] = pe.iloc[pe_atm_idx]['last_price']
        atm_ce_iv[ts] = ce.iloc[ce_atm_idx]['implied_volatility']
        atm_pe_iv[ts] = pe.iloc[pe_atm_idx]['implied_volatility']

        # GEX proxy = sum(gamma * oi * spot^2 / 100) for CE - PE
        if 'gamma' in ce.columns:
            ce_gex = (ce['gamma'] * ce['oi'] * sp**2 / 100).sum()
            pe_gex = (pe['gamma'] * pe['oi'] * sp**2 / 100).sum()
            gex_records[ts] = ce_gex - pe_gex

    iv_skew = pd.Series(iv_skew_records)
    iv_skew_slope = iv_skew.diff(5)
    pcr = pd.Series(pcr_records)
    ce_atm = pd.Series(atm_ce_price)
    pe_atm = pd.Series(atm_pe_price)
    ce_atm_iv = pd.Series(atm_ce_iv)
    pe_atm_iv = pd.Series(atm_pe_iv)
    gex = pd.Series(gex_records)
    ce_oi_s = pd.Series(total_ce_oi)
    pe_oi_s = pd.Series(total_pe_oi)

    # ATM stochastic s60 on premium series
    ce_stoch_s60 = stoch_d(ce_atm.reindex(spot_ts.index).ffill(), 60, 1, 10)
    pe_stoch_s60 = stoch_d(pe_atm.reindex(spot_ts.index).ffill(), 60, 1, 10)

    # Straddle premium
    straddle = ce_atm + pe_atm

    out = pd.DataFrame({
        'spot': spot_ts,
        'iv_skew': iv_skew,
        'iv_skew_slope': iv_skew_slope,
        'pcr_oi': pcr,
        'ce_av': ce_av,
        'pe_av': pe_av,
        'atm_ce': ce_atm,
        'atm_pe': pe_atm,
        'straddle': straddle,
        'atm_ce_iv': ce_atm_iv,
        'atm_pe_iv': pe_atm_iv,
        'gex': gex,
        'ce_oi': ce_oi_s,
        'pe_oi': pe_oi_s,
        'ce_stoch_s60': ce_stoch_s60,
        'pe_stoch_s60': pe_stoch_s60,
    })
    return out


def print_snapshot(ts_str: str, feats: pd.DataFrame, stochs: pd.DataFrame,
                   spot: pd.Series, label: str):
    ts = pd.Timestamp(f"2026-03-11 {ts_str}")
    # find nearest minute in index
    idx = stochs.index.searchsorted(ts)
    if idx >= len(stochs):
        idx = len(stochs) - 1

    actual_ts = stochs.index[idx]
    sp = spot.iloc[idx]

    s9  = stochs['s9'].iloc[idx]
    s14 = stochs['s14'].iloc[idx]
    s40 = stochs['s40'].iloc[idx]
    s60 = stochs['s60'].iloc[idx]

    # forward 30, 60 min spot move
    fwd30_idx = spot.index.searchsorted(actual_ts + pd.Timedelta(minutes=30))
    fwd60_idx = spot.index.searchsorted(actual_ts + pd.Timedelta(minutes=60))
    fwd30 = spot.iloc[fwd30_idx] - sp if fwd30_idx < len(spot) else np.nan
    fwd60 = spot.iloc[fwd60_idx] - sp if fwd60_idx < len(spot) else np.nan

    f = feats.reindex([actual_ts])
    iv_s = f['iv_skew'].iloc[0] if len(f) > 0 else np.nan
    iv_sl = f['iv_skew_slope'].iloc[0] if len(f) > 0 else np.nan
    pcr = f['pcr_oi'].iloc[0] if len(f) > 0 else np.nan
    ce_av = f['ce_av'].iloc[0] if len(f) > 0 else np.nan
    pe_av = f['pe_av'].iloc[0] if len(f) > 0 else np.nan
    atm_ce = f['atm_ce'].iloc[0] if len(f) > 0 else np.nan
    atm_pe = f['atm_pe'].iloc[0] if len(f) > 0 else np.nan
    straddle = f['straddle'].iloc[0] if len(f) > 0 else np.nan
    ce_iv = f['atm_ce_iv'].iloc[0] if len(f) > 0 else np.nan
    pe_iv = f['atm_pe_iv'].iloc[0] if len(f) > 0 else np.nan
    gex = f['gex'].iloc[0] if len(f) > 0 else np.nan
    ce_s60 = f['ce_stoch_s60'].iloc[0] if len(f) > 0 else np.nan
    pe_s60 = f['pe_stoch_s60'].iloc[0] if len(f) > 0 else np.nan

    print(f"\n{'─'*70}")
    print(f"  [{label}]  {actual_ts.strftime('%H:%M')}  spot={sp:.0f}")
    print(f"{'─'*70}")
    print(f"  STOCHASTICS (spot):  s9={s9:.1f}  s14={s14:.1f}  s40={s40:.1f}  s60={s60:.1f}")
    print(f"  ATM PREMIUM stoch:   CE_s60={ce_s60:.1f}  PE_s60={pe_s60:.1f}")
    print(f"  IV:                  skew={iv_s:.3f}  slope={iv_sl:+.3f}  ce_iv={ce_iv:.2f}  pe_iv={pe_iv:.2f}")
    print(f"  PCR (OI):            {pcr:.3f}")
    print(f"  VWAP fraction:       ce_av={ce_av:.3f}  pe_av={pe_av:.3f}")
    print(f"  ATM prices:          CE={atm_ce:.1f}  PE={atm_pe:.1f}  straddle={straddle:.1f}")
    print(f"  GEX (proxy):         {gex:.0f}")
    print(f"  Forward spot:        fwd30={fwd30:+.1f}  fwd60={fwd60:+.1f}")
    print()


def print_timeline(feats: pd.DataFrame, stochs: pd.DataFrame, spot: pd.Series):
    """Print every 15min showing s60 zone + key features."""
    print(f"\n{'='*90}")
    print("  FULL DAY TIMELINE (every 15 min)")
    print(f"{'='*90}")
    print(f"  {'Time':<6} {'spot':>6} {'s60':>5} {'s9':>5} {'s14':>5}  "
          f"{'iv_skew':>8} {'slope':>7} {'pcr':>6} {'ce_av':>6} {'pe_av':>6} "
          f"{'ce_s60':>7} {'pe_s60':>7}")
    print(f"  {'-'*6} {'-'*6} {'-'*5} {'-'*5} {'-'*5}  "
          f"{'-'*8} {'-'*7} {'-'*6} {'-'*6} {'-'*6} "
          f"{'-'*7} {'-'*7}")

    snap_times = pd.date_range('2026-03-11 09:15', '2026-03-11 15:30', freq='15min')
    for t in snap_times:
        idx = stochs.index.searchsorted(t)
        if idx >= len(stochs):
            continue
        ts = stochs.index[idx]
        sp = spot.iloc[idx]
        s60_v = stochs['s60'].iloc[idx]
        s9_v  = stochs['s9'].iloc[idx]
        s14_v = stochs['s14'].iloc[idx]
        f = feats.reindex([ts])
        iv_s = f['iv_skew'].iloc[0] if len(f) > 0 else np.nan
        iv_sl = f['iv_skew_slope'].iloc[0] if len(f) > 0 else np.nan
        pcr = f['pcr_oi'].iloc[0] if len(f) > 0 else np.nan
        ce_av = f['ce_av'].iloc[0] if len(f) > 0 else np.nan
        pe_av = f['pe_av'].iloc[0] if len(f) > 0 else np.nan
        ce_s60 = f['ce_stoch_s60'].iloc[0] if len(f) > 0 else np.nan
        pe_s60 = f['pe_stoch_s60'].iloc[0] if len(f) > 0 else np.nan

        zone = '  BULL' if s60_v >= 80 else ('  BEAR' if s60_v <= 20 else '')
        print(f"  {ts.strftime('%H:%M'):<6} {sp:>6.0f} {s60_v:>5.1f} {s9_v:>5.1f} {s14_v:>5.1f}  "
              f"{iv_s:>8.3f} {iv_sl:>+7.3f} {pcr:>6.3f} {ce_av:>6.3f} {pe_av:>6.3f} "
              f"{ce_s60:>7.1f} {pe_s60:>7.1f}{zone}")


def main():
    print("Mar 11 Deep Dive — 3 Reversal Attempts on Downtrend Day")
    print("="*70)
    print("Crash day: Open=24226, Close=23845, Move=-381, Range=454")
    print("Prior day (Mar 10): s60 EOD = 90.2 (strongly bullish)")
    print()

    # Load data
    prior_df_raw = load_full(PRIOR_DATE)
    target_df_raw = load_full(TARGET_DATE)

    prior_spot = prior_df_raw.groupby(level=0)['underlying_price'].mean()
    target_spot = target_df_raw.groupby(level=0)['underlying_price'].mean()

    # Continuous stochastics
    combined_spot = pd.concat([prior_spot, target_spot]).sort_index()
    combined_stochs = compute_stochs(combined_spot)
    target_mask = combined_stochs.index.date == pd.Timestamp(TARGET_DATE).date()
    day_stochs = combined_stochs[target_mask]
    day_spot = combined_spot[target_mask]

    # Build features for target day only
    print("Building options chain features for Mar 11...")
    feats = build_minute_features(target_df_raw)
    print("Done.\n")

    print(f"Day summary:")
    print(f"  Open: {day_spot.iloc[0]:.0f}  Close: {day_spot.iloc[-1]:.0f}  "
          f"Move: {day_spot.iloc[-1]-day_spot.iloc[0]:+.0f}")
    print(f"  High: {day_spot.max():.0f}  Low: {day_spot.min():.0f}  "
          f"Range: {day_spot.max()-day_spot.min():.0f}")

    # Print full timeline
    print_timeline(feats, day_stochs, day_spot)

    # Deep dive on the 3 reversal attempts
    print(f"\n{'='*70}")
    print("  3 REVERSAL ATTEMPTS — Deep Feature Snapshot")
    print(f"{'='*70}")

    # Attempt 1: ~09:34 (s60 crossed above 20 briefly, s9/s14 LOW)
    print_snapshot('09:34', feats, day_stochs, day_spot,
                   "ATTEMPT 1: 09:34 — s60↑20, s9/s14 LOW")

    # A few candles after attempt 1 to show what followed
    print_snapshot('10:00', feats, day_stochs, day_spot,
                   "10:00 — follow-through check after attempt 1")

    # Attempt 2: ~12:08 (s60 crossed above 20, s9/s14 MEDIUM)
    print_snapshot('12:08', feats, day_stochs, day_spot,
                   "ATTEMPT 2: 12:08 — s60↑20, s9/s14 MID")

    print_snapshot('12:30', feats, day_stochs, day_spot,
                   "12:30 — follow-through check after attempt 2")

    # Attempt 3: ~13:26 (s60 crossed above 20, s9/s14 HIGH > 99!)
    print_snapshot('13:26', feats, day_stochs, day_spot,
                   "ATTEMPT 3: 13:26 — s60↑20, s9/s14 >99 (strongest)")

    print_snapshot('14:00', feats, day_stochs, day_spot,
                   "14:00 — follow-through check after attempt 3")

    # For context: what did the true downtrend look like at peak certainty?
    print_snapshot('11:00', feats, day_stochs, day_spot,
                   "REF 11:00 — s60 deep in bear zone for context")

    print_snapshot('14:19', feats, day_stochs, day_spot,
                   "REF 14:19 — BEAR CONFIRM that actually worked (s60↓20 late)")

    # OI change from open to reversal attempts
    print(f"\n{'='*70}")
    print("  OI BUILD-UP: CE and PE OI through the day")
    print(f"{'='*70}")
    print(f"  {'Time':<6} {'CE OI':>12} {'PE OI':>12} {'PCR':>7}  {'straddle':>9}")
    snap_times = pd.date_range('2026-03-11 09:15', '2026-03-11 15:30', freq='30min')
    for t in snap_times:
        ts = feats.index.searchsorted(t)
        if ts >= len(feats):
            continue
        row = feats.iloc[ts]
        print(f"  {feats.index[ts].strftime('%H:%M'):<6} "
              f"{row['ce_oi']:>12.0f} {row['pe_oi']:>12.0f} "
              f"{row['pcr_oi']:>7.3f}  {row['straddle']:>9.1f}")

    # Straddle premium behavior
    print(f"\n{'='*70}")
    print("  ATM STRADDLE behavior (rising straddle = fear/uncertainty buying)")
    print(f"{'='*70}")
    straddle_series = feats['straddle'].dropna()
    print(f"  Day open straddle: {straddle_series.iloc[0]:.1f}")
    for ts_str in ['09:34', '10:00', '11:00', '12:08', '12:30', '13:26', '14:00', '14:19']:
        t = pd.Timestamp(f"2026-03-11 {ts_str}")
        idx = feats.index.searchsorted(t)
        if idx < len(feats):
            v = feats['straddle'].iloc[idx]
            ce_s = feats['atm_ce'].iloc[idx]
            pe_s = feats['atm_pe'].iloc[idx]
            sp = feats['spot'].iloc[idx] if not np.isnan(feats['spot'].iloc[idx]) else 0
            print(f"  {feats.index[idx].strftime('%H:%M')}: straddle={v:.1f}  "
                  f"CE={ce_s:.1f}  PE={pe_s:.1f}  "
                  f"straddle/spot={v/sp*100:.2f}%")


if __name__ == '__main__':
    main()
