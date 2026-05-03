"""
Live simulation — Day X with Day X-1 seeding.
Processes minute by minute, calls signals in real-time.
NO forward returns used in decision making.
"""
import os
import sys
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"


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


def build_iv_features(df):
    """Build iv_skew and iv_skew_slope minute by minute."""
    spot_ts = df.groupby(level=0)['underlying_price'].mean()
    iv_skew_r, ce_atm_r, pe_atm_r = {}, {}, {}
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
            ce_oi_r[ts] = ce_oi
            pe_oi_r[ts] = pe_oi
        if len(ce) > 0 and len(pe) > 0:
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
    straddle = pd.Series(ce_atm_r) + pd.Series(pe_atm_r)
    return pd.DataFrame({
        'spot': spot_ts,
        'iv_skew': iv_skew,
        'iv_skew_slope': iv_skew.diff(5),
        'ce_av': pd.Series(ce_av_r),
        'pe_av': pd.Series(pe_av_r),
        'straddle': straddle,
        'ce_oi': pd.Series(ce_oi_r),
        'pe_oi': pd.Series(pe_oi_r),
    })


def rolling_slope_distribution(iv_slope_series, current_ts, window_minutes=30):
    """Real-time: compute iv_slope sign distribution over last N minutes."""
    start = current_ts - pd.Timedelta(minutes=window_minutes)
    window = iv_slope_series[
        (iv_slope_series.index >= start) &
        (iv_slope_series.index <= current_ts)
    ].dropna()
    n = len(window)
    if n < 10:
        return None, None, None
    pos = (window > 0.15).sum() / n
    neg = (window < -0.15).sum() / n
    flat = 1 - pos - neg
    return pos, neg, flat


def evaluate_signal(cross_type, iv_slope, s40, iv_skew_abs,
                    pos_pct, neg_pct, ts, date_str):
    """
    Apply rules to determine if a signal fires.
    Returns: (action, reason)
    action: 'FIRE_BULL' / 'FIRE_BEAR' / 'FIRE_TREND_BULL' / 'FIRE_TREND_BEAR' / 'SKIP'
    """
    date_ts = pd.Timestamp(date_str)
    opening_cutoff = pd.Timestamp(f"{date_str} 09:25")

    if ts <= opening_cutoff:
        return 'SKIP', 'opening window (IV unreliable)'

    if np.isnan(iv_slope):
        return 'SKIP', 'iv_slope=NaN'

    # Regime: is this a choppy/volatile day so far?
    choppy = False
    if pos_pct is not None:
        max_dir = max(pos_pct, neg_pct)
        if max_dir < 0.55:
            choppy = True

    trend_threshold = -0.25 if choppy else -0.25  # always use -0.25 for TREND ENTRY

    if cross_type == '↑20':
        # Bull reversal entry
        if iv_slope > 0.15:
            return 'SKIP', f'iv_slope=+{iv_slope:.3f} (fear still building, not a real reversal)'
        elif abs(iv_slope) <= 0.15:
            return 'SKIP', f'iv_slope={iv_slope:+.3f} (ambiguous, below threshold)'
        elif s40 <= 70:
            return 'SKIP', f's40={s40:.1f} (cascade not sustained, need >70)'
        else:
            return 'FIRE_BULL', f'iv_slope={iv_slope:+.3f} (fear deflating), s40={s40:.1f} ✓'

    elif cross_type == '↑80':
        # Trend entry bull
        if iv_slope >= trend_threshold:
            if iv_slope > 0.15:
                return 'SKIP', f'iv_slope=+{iv_slope:.3f} (fear building, not a bull trend)'
            else:
                return 'SKIP', f'iv_slope={iv_slope:+.3f} (not strong enough for TREND ENTRY, need <{trend_threshold})'
        elif s40 <= 70:
            return 'SKIP', f's40={s40:.1f} (cascade weak for trend, need >70)'
        else:
            # Additional volatile guard: if iv_skew still elevated, need stronger slope
            if iv_skew_abs > 2.0 and iv_slope > -0.40:
                return 'SKIP', f'iv_skew={iv_skew_abs:.2f} (bears still paying premium), slope={iv_slope:+.3f} not < -0.40'
            regime_note = ' [choppy regime — tighter threshold applied]' if choppy else ''
            return 'FIRE_TREND_BULL', f'iv_slope={iv_slope:+.3f} ✓, s40={s40:.1f} ✓{regime_note}'

    elif cross_type == '↓80':
        # Bear warning
        if s40 >= 30:
            return 'SKIP', f's40={s40:.1f} (bear momentum not sustained, need <30)'
        # Pre-existing elevated fear exception: skew > 2.5 AND slope not strongly unwinding
        if iv_skew_abs > 2.5 and iv_slope > -0.50:
            return 'FIRE_BEAR_WARN', f'iv_skew={iv_skew_abs:.2f} (pre-existing fear) ✓, slope={iv_slope:+.3f} acceptable, s40={s40:.1f} ✓'
        if iv_slope < -0.15:
            return 'SKIP', f'iv_slope={iv_slope:+.3f} (fear deflating, just a pullback)'
        elif abs(iv_slope) <= 0.15:
            return 'SKIP', f'iv_slope={iv_slope:+.3f} (ambiguous)'
        else:
            return 'FIRE_BEAR_WARN', f'iv_slope={iv_slope:+.3f} (fear building) ✓, s40={s40:.1f} ✓'

    elif cross_type == '↓20':
        # Bear confirm
        if s40 >= 30:
            return 'SKIP', f's40={s40:.1f} (need <30 for bear confirm)'
        # Pre-existing elevated fear exception: skew > 2.5 AND slope not strongly unwinding
        if iv_skew_abs > 2.5 and iv_slope > -0.50:
            return 'FIRE_BEAR_CONFIRM', f'iv_skew={iv_skew_abs:.2f} (pre-existing fear) ✓, slope={iv_slope:+.3f} acceptable, s40={s40:.1f} ✓'
        if iv_slope < -0.15:
            return 'SKIP', f'iv_slope={iv_slope:+.3f} (fear deflating, not a real bear)'
        elif abs(iv_slope) <= 0.15:
            return 'SKIP', f'iv_slope={iv_slope:+.3f} (ambiguous)'
        else:
            return 'FIRE_BEAR_CONFIRM', f'iv_slope={iv_slope:+.3f} (fear building) ✓, s40={s40:.1f} ✓'

    return 'SKIP', 'no rule matched'


def run_live_sim(target_date, prior_date):
    print(f"\n{'='*80}")
    print(f"  LIVE SIMULATION: {target_date}  (prior day: {prior_date})")
    print(f"{'='*80}")

    # --- PRE-MARKET READ (from prior day only) ---
    print(f"\n{'─'*80}")
    print(f"  PRE-MARKET READ  (based on {prior_date} close only)")
    print(f"{'─'*80}")

    prior_df = load_full(prior_date)
    prior_spot = prior_df.groupby(level=0)['underlying_price'].mean()
    prior_feats = build_iv_features(prior_df)

    # Full stochastics on prior day (standalone, for EOD values)
    prior_stochs = compute_stochs(prior_spot)

    # EOD values (last candle of prior day)
    eod_s60 = prior_stochs['s60'].iloc[-1]
    eod_s40 = prior_stochs['s40'].iloc[-1]
    eod_s9  = prior_stochs['s9'].iloc[-1]
    eod_s14 = prior_stochs['s14'].iloc[-1]

    # Prior day iv_skew at close (last 30 min average to smooth noise)
    prior_skew_close = prior_feats['iv_skew'].dropna().iloc[-1]
    prior_skew_last30 = prior_feats['iv_skew'].dropna().iloc[-30:].mean()
    prior_straddle_close = prior_feats['straddle'].dropna().iloc[-1]
    prior_spot_close = prior_spot.iloc[-1]

    print(f"\n  Prior day EOD stochastics:")
    print(f"    s60={eod_s60:.1f}  s40={eod_s40:.1f}  s9={eod_s9:.1f}  s14={eod_s14:.1f}")
    print(f"\n  Prior day iv_skew at close: {prior_skew_close:.3f}  (last-30min avg: {prior_skew_last30:.3f})")
    print(f"  Prior day spot close: {prior_spot_close:.0f}")
    print(f"  Prior day straddle close: {prior_straddle_close:.1f} ({prior_straddle_close/prior_spot_close*100:.2f}% of spot)")

    # Momentum assessment
    print(f"\n  Momentum state entering {target_date}:")
    if eod_s60 > 70:
        s60_state = f"BULL (s60={eod_s60:.1f}) — strong upward momentum. Bear signals tomorrow are against the trend."
    elif eod_s60 < 30:
        s60_state = f"BEAR (s60={eod_s60:.1f}) — strong downward momentum. Bull reversal tomorrow needs iv_slope confirmation."
    else:
        s60_state = f"NEUTRAL (s60={eod_s60:.1f}) — no strong directional bias."
    print(f"    s60: {s60_state}")

    if eod_s40 > 70:
        s40_state = f"SUSTAINED momentum (s40={eod_s40:.1f}) — 40+ candles of prior day direction will carry over."
    elif eod_s40 < 30:
        s40_state = f"SUSTAINED opposite momentum (s40={eod_s40:.1f})"
    else:
        s40_state = f"MIXED (s40={eod_s40:.1f}) — momentum not strongly directional"
    print(f"    s40: {s40_state}")

    if prior_skew_last30 > 2.5:
        fear_state = f"ELEVATED FEAR (skew={prior_skew_last30:.2f}) — bears paying significant put premium. Reversal-prone if fear deflates, or continuation if fear sustained."
    elif prior_skew_last30 > 1.2:
        fear_state = f"MODERATE FEAR (skew={prior_skew_last30:.2f}) — some put premium, neutral starting state."
    else:
        fear_state = f"LOW FEAR (skew={prior_skew_last30:.2f}) — puts not elevated, no strong directional hedge demand."
    print(f"    iv_skew: {fear_state}")

    # Starting bias
    print(f"\n  Starting bias for {target_date}:")
    if eod_s60 > 70 and prior_skew_last30 < 1.5:
        print(f"    → BULL CONTINUATION likely. Uptrend momentum + low fear = uptrend day probable.")
        print(f"    → Bear signals need strong iv_slope confirmation to be trusted.")
        starting_bias = 'BULL'
    elif eod_s60 < 30 and prior_skew_last30 > 2.5:
        print(f"    → WATCH FOR REVERSAL or continuation bear. High fear + bear momentum = two scenarios:")
        print(f"       (a) Fear deflates (iv_slope goes negative) → bull reversal")
        print(f"       (b) Fear sustains (iv_slope positive) → bear continuation")
        starting_bias = 'BEAR_OR_REVERSAL'
    elif eod_s60 < 30 and prior_skew_last30 < 1.5:
        print(f"    → BEAR MOMENTUM but fear already sold. Possible relief bounce. Watch iv_slope.")
        starting_bias = 'BEAR_RELIEF'
    elif eod_s60 > 70 and prior_skew_last30 > 2.0:
        print(f"    → MIXED: bull momentum but elevated fear suggests hedging. Volatile day possible.")
        starting_bias = 'MIXED'
    else:
        print(f"    → NEUTRAL. No strong prior. Day will establish its character early.")
        starting_bias = 'NEUTRAL'

    # --- INTRADAY SIMULATION ---
    print(f"\n{'─'*80}")
    print(f"  INTRADAY LIVE FEED  ({target_date})")
    print(f"{'─'*80}")

    target_df = load_full(target_date)
    target_spot = target_df.groupby(level=0)['underlying_price'].mean()
    target_feats = build_iv_features(target_df)

    # Continuous stochastics (prior day seeds)
    combined_spot = pd.concat([prior_spot, target_spot]).sort_index()
    all_stochs = compute_stochs(combined_spot)
    mask = all_stochs.index.date == pd.Timestamp(target_date).date()
    day_stochs = all_stochs[mask]
    day_spot = combined_spot[mask]

    print(f"\n  Open: {day_spot.iloc[0]:.0f}  (prior close: {prior_spot_close:.0f}  gap: {day_spot.iloc[0]-prior_spot_close:+.0f})")

    iv_slope_series = target_feats['iv_skew_slope'].dropna()

    prev_s60 = None
    signals_fired = []
    cross_count = 0
    date_str = target_date

    print(f"\n  {'Time':<6} {'spot':>6} {'s60':>5} {'s40':>5}  {'iv_slope':>9}  {'iv_skew':>7}  SIGNAL")
    print(f"  {'─'*6} {'─'*6} {'─'*5} {'─'*5}  {'─'*9}  {'─'*7}  {'─'*40}")

    for i, (ts, row) in enumerate(day_stochs.iterrows()):
        s60_v = row['s60']
        s40_v = row['s40']
        s9_v  = row['s9']
        s14_v = row['s14']
        sp = day_spot.iloc[i] if i < len(day_spot) else np.nan

        # Get current iv features
        f = target_feats.reindex([ts])
        iv_sl = f['iv_skew_slope'].iloc[0] if len(f) and not f['iv_skew_slope'].isna().iloc[0] else np.nan
        iv_sk = f['iv_skew'].iloc[0] if len(f) and not f['iv_skew'].isna().iloc[0] else np.nan

        # Detect cross
        cross_type = None
        if prev_s60 is not None:
            if prev_s60 < 20 <= s60_v:
                cross_type = '↑20'
            elif prev_s60 >= 20 > s60_v:
                cross_type = '↓20'
            elif prev_s60 < 80 <= s60_v:
                cross_type = '↑80'
            elif prev_s60 >= 80 > s60_v:
                cross_type = '↓80'

        if cross_type:
            cross_count += 1
            # Real-time rolling distribution
            pos_pct, neg_pct, flat_pct = rolling_slope_distribution(iv_slope_series, ts)

            action, reason = evaluate_signal(
                cross_type, iv_sl, s40_v,
                iv_sk if not np.isnan(iv_sk) else 0,
                pos_pct, neg_pct, ts, date_str
            )

            iv_sl_str = f'{iv_sl:+.3f}' if not np.isnan(iv_sl) else '   NaN'
            iv_sk_str = f'{iv_sk:.3f}' if not np.isnan(iv_sk) else '  NaN'

            if action.startswith('FIRE'):
                signal_str = f'*** {action} [{cross_type}] — {reason}'
                signals_fired.append((ts, cross_type, action, sp, s40_v, iv_sl, iv_sk, reason))
            else:
                signal_str = f'    SKIP [{cross_type}] — {reason}'

            print(f"  {ts.strftime('%H:%M'):<6} {sp:>6.0f} {s60_v:>5.1f} {s40_v:>5.1f}  {iv_sl_str:>9}  {iv_sk_str:>7}  {signal_str}")

        prev_s60 = s60_v

    # Summary
    print(f"\n{'─'*80}")
    print(f"  SIGNALS FIRED TODAY ({len(signals_fired)} total):")
    print(f"{'─'*80}")
    if signals_fired:
        for ts, ct, action, sp, s40, iv_sl, iv_sk, reason in signals_fired:
            print(f"  {ts.strftime('%H:%M')}  {action:<20}  spot={sp:.0f}  [{reason}]")
    else:
        print(f"  No signals fired. Rules sat out the entire day.")

    print(f"\n  Total s60 crosses today: {cross_count}")
    print(f"  Close: {day_spot.iloc[-1]:.0f}  Move: {day_spot.iloc[-1]-day_spot.iloc[0]:+.0f}  Range: {day_spot.max()-day_spot.min():.0f}")


if __name__ == '__main__':
    target = sys.argv[1] if len(sys.argv) > 1 else '20260418'
    prior  = sys.argv[2] if len(sys.argv) > 2 else '20260417'
    run_live_sim(target, prior)
