"""
Intraday Engine V14 — Regime Detection + Selling Signal Generator
=================================================================
Wraps V13's turning point detection model with:
  1. ATM straddle premium tracking (new features)
  2. Rule-based regime detection (SELLER / BUYER / MIXED)
  3. Selling signal generation (SELL PE / SELL CE / NO TRADE)
  4. Historical baseline comparison

Architecture:
  - V13 model provides *direction* (top/bottom turning points)
  - Rule-based regime engine determines *safety* (is it a seller's day?)
  - V14 combines both: only fire sell signals when regime is favorable

Regime Classification (weighted vote):
  Component                         Weight  SELLER if...               BUYER if...
  Straddle trend (15-min)           3       falling > threshold        rising > threshold
  Straddle vs historical baseline   2       below +10% of normal       above +25% of normal
  IV trend (15-min)                 2       avg_iv falling             avg_iv rising
  Straddle-spot ratio (15-min med)  3       ratio < 0                  ratio > 0.5

  Score >= seller_threshold  →  SELLER (green light for selling)
  Score <= buyer_threshold   →  BUYER  (suppress all sells)
  In between                 →  MIXED  (only high-confidence sells)

Usage:
    from intraday_engine_v14 import load_artifacts, process_day

    artifacts = load_artifacts()
    result = process_day(csv_path, artifacts)
    print(result['regime'], result['regime_score'])
"""

import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from options_signal_generator_v13 import (
    process_new_day as v13_process_new_day,
)

warnings.filterwarnings('ignore')

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'models',
)

CONFIG_V14 = {
    # Regime thresholds (for straddle_pct, which is ~0.2-1.5 range)
    'straddle_mom_15_seller': -0.01,
    'straddle_mom_15_buyer': 0.01,

    'straddle_vs_baseline_seller': 0.10,
    'straddle_vs_baseline_buyer': 0.25,

    'iv_mom_15_seller': -0.3,
    'iv_mom_15_buyer': 0.3,

    'straddle_spot_ratio_seller': 0.0,
    'straddle_spot_ratio_buyer': 0.5,

    # Regime scoring
    'w_straddle_trend': 3,
    'w_straddle_vs_baseline': 2,
    'w_iv_trend': 2,
    'w_straddle_spot_ratio': 3,

    'regime_seller_threshold': 5,
    'regime_buyer_threshold': -5,
    'regime_smoothing_window': 15,

    # Signal filtering — per-regime probability thresholds
    'seller_min_prob': 0.55,
    'mixed_min_prob': 0.58,
    'buyer_min_prob': 0.58,

    # Quality filter
    'quality_min_prob_gap': 0.15,
    'quality_max_move_from_open': 150,
    'quality_max_signals_per_day': 4,
    'quality_flip_prob_gap': 0.12,
    'quality_max_flips_per_day': 1,

    # Morning call
    'morning_call_warmup_minutes': 45,
    'morning_call_analysis_window': 15,
    'morning_call_prob_gap': 0.05,

    # Stop loss / position tracking
    'stop_adverse_threshold': 75,
}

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


def load_artifacts(
    v13_model_path=None,
    baseline_path=None,
):
    """Load V13 model artifacts and historical baseline."""
    if v13_model_path is None:
        v13_model_path = os.path.join(MODELS_DIR, 'v13_model.pkl')
    if baseline_path is None:
        baseline_path = os.path.join(MODELS_DIR, 'historical_baseline.pkl')

    v13_artifacts = None
    if os.path.exists(v13_model_path):
        v13_artifacts = joblib.load(v13_model_path)

    baseline = None
    if os.path.exists(baseline_path):
        baseline = joblib.load(baseline_path)

    return {
        'v13': v13_artifacts,
        'baseline': baseline,
    }


def _add_straddle_features(df):
    """Add ATM straddle premium features to a processed V13 DataFrame."""
    if 'pe_atm_last' not in df.columns or 'ce_atm_last' not in df.columns:
        df['atm_straddle_premium'] = np.nan
        df['atm_straddle_pct'] = np.nan
        return df

    df['atm_straddle_premium'] = df['pe_atm_last'] + df['ce_atm_last']
    df['atm_straddle_pct'] = df['atm_straddle_premium'] / df['spot'] * 100

    df['atm_straddle_mom_5'] = df['atm_straddle_pct'].diff(5)
    df['atm_straddle_mom_15'] = df['atm_straddle_pct'].diff(15)

    spot_pct_move_5 = (df['spot'].diff(5) / df['spot']).abs() * 100
    df['straddle_spot_ratio'] = (
        df['atm_straddle_mom_5'] / (spot_pct_move_5 + 0.01)
    )
    df['straddle_spot_ratio_15'] = (
        df['straddle_spot_ratio'].rolling(15, min_periods=5).median()
    )

    if 'avg_iv' in df.columns:
        df['iv_mom_15'] = df['avg_iv'].diff(15)
    else:
        df['iv_mom_15'] = np.nan

    return df


def _lookup_baseline_straddle(baseline, dte, time_bucket):
    """Look up median straddle_pct from the baseline for a given DTE + bucket."""
    if baseline is None:
        return np.nan
    tbl = baseline.get('straddle_by_dte_time')
    if tbl is None or len(tbl) == 0:
        return np.nan

    match = tbl[(tbl['dte'] == dte) & (tbl['time_bucket'] == time_bucket)]
    if len(match) > 0:
        return match['straddle_pct_median'].iloc[0]

    dte_match = tbl[tbl['dte'] == dte]
    if len(dte_match) > 0:
        return dte_match['straddle_pct_median'].median()

    return tbl['straddle_pct_median'].median()


def _compute_iv_percentile(baseline, dte, current_iv):
    """Compute the percentile rank of current IV within the historical distribution."""
    if baseline is None or np.isnan(current_iv):
        return np.nan
    dist = baseline.get('iv_distributions', {})

    dte_key = int(dte)
    if dte_key not in dist:
        candidates = sorted(dist.keys())
        if not candidates:
            return np.nan
        dte_key = min(candidates, key=lambda x: abs(x - dte))

    values = dist[dte_key].get('values')
    if values is None or len(values) == 0:
        return np.nan

    rank = np.searchsorted(values, current_iv) / len(values) * 100
    return float(rank)


def _add_baseline_features(df, baseline):
    """Add baseline comparison columns to the DataFrame."""
    if baseline is None:
        df['straddle_vs_baseline'] = np.nan
        df['iv_percentile'] = np.nan
        df['baseline_straddle_pct'] = np.nan
        return df

    dte = df['dte'].iloc[0] if 'dte' in df.columns else 5

    baseline_values = []
    for _, row in df.iterrows():
        ts = row.get('timestamp')
        if pd.notna(ts):
            ts = pd.to_datetime(ts)
            tod = ts.strftime('%H:%M')
        else:
            tod = '10:00'
        bucket = _assign_time_bucket(tod)
        baseline_values.append(_lookup_baseline_straddle(baseline, dte, bucket))

    df['baseline_straddle_pct'] = baseline_values
    df['straddle_vs_baseline'] = (
        df['atm_straddle_pct'] / (df['baseline_straddle_pct'] + 0.001) - 1
    )

    iv_percentiles = []
    for iv_val in df['avg_iv'].values:
        iv_percentiles.append(_compute_iv_percentile(baseline, dte, iv_val))
    df['iv_percentile'] = iv_percentiles

    return df


def compute_regime(df, config=None):
    """
    Compute regime classification at each timestamp.

    Returns the DataFrame with added columns:
      regime_score, regime (SELLER / BUYER / MIXED)
    """
    if config is None:
        config = CONFIG_V14

    n = len(df)
    scores = np.zeros(n, dtype=float)

    w_straddle = config['w_straddle_trend']
    w_baseline = config['w_straddle_vs_baseline']
    w_iv = config['w_iv_trend']
    w_ratio = config['w_straddle_spot_ratio']

    mom15_seller = config['straddle_mom_15_seller']
    mom15_buyer = config['straddle_mom_15_buyer']
    bl_seller = config['straddle_vs_baseline_seller']
    bl_buyer = config['straddle_vs_baseline_buyer']
    iv_seller = config['iv_mom_15_seller']
    iv_buyer = config['iv_mom_15_buyer']
    ratio_seller = config['straddle_spot_ratio_seller']
    ratio_buyer = config['straddle_spot_ratio_buyer']

    straddle_mom = df['atm_straddle_mom_15'].values
    straddle_bl = df['straddle_vs_baseline'].values if 'straddle_vs_baseline' in df.columns else np.full(n, np.nan)
    iv_mom = df['iv_mom_15'].values if 'iv_mom_15' in df.columns else np.full(n, np.nan)
    ratio_15 = df['straddle_spot_ratio_15'].values if 'straddle_spot_ratio_15' in df.columns else np.full(n, np.nan)

    for i in range(n):
        s = 0.0

        if not np.isnan(straddle_mom[i]):
            if straddle_mom[i] < mom15_seller:
                s += w_straddle
            elif straddle_mom[i] > mom15_buyer:
                s -= w_straddle

        if not np.isnan(straddle_bl[i]):
            if straddle_bl[i] < bl_seller:
                s += w_baseline
            elif straddle_bl[i] > bl_buyer:
                s -= w_baseline

        if not np.isnan(iv_mom[i]):
            if iv_mom[i] < iv_seller:
                s += w_iv
            elif iv_mom[i] > iv_buyer:
                s -= w_iv

        if not np.isnan(ratio_15[i]):
            if ratio_15[i] < ratio_seller:
                s += w_ratio
            elif ratio_15[i] > ratio_buyer:
                s -= w_ratio

        scores[i] = s

    df['regime_score_raw'] = scores

    smooth_win = config.get('regime_smoothing_window', 15)
    if smooth_win > 1:
        smoothed = (
            pd.Series(scores)
            .rolling(smooth_win, min_periods=1, center=False)
            .median()
            .values
        )
    else:
        smoothed = scores

    df['regime_score'] = smoothed

    seller_thresh = config['regime_seller_threshold']
    buyer_thresh = config['regime_buyer_threshold']

    regimes = []
    for s in smoothed:
        if s >= seller_thresh:
            regimes.append('SELLER')
        elif s <= buyer_thresh:
            regimes.append('BUYER')
        else:
            regimes.append('MIXED')
    df['regime'] = regimes

    return df


def _apply_regime_filter(df, config=None):
    """
    Apply regime-based filtering to V13's signals using tiered
    probability thresholds per regime.

    V13 produces: final_signal (BULLISH/BEARISH/NEUTRAL)
    V14 adds:     v14_signal  (SELL PE / SELL CE / NO TRADE)

    Regime rules:
      SELLER — allow both directions if prob >= seller_min_prob (0.55)
      MIXED  — allow both directions if prob >= mixed_min_prob  (0.58)
      BUYER  — block BULLISH (selling puts into exploding premiums)
               allow BEARISH (SELL CE) if top_prob >= buyer_min_prob (0.58)
    """
    if config is None:
        config = CONFIG_V14

    seller_min = config.get('seller_min_prob', 0.55)
    mixed_min = config.get('mixed_min_prob', 0.58)
    buyer_min = config.get('buyer_min_prob', 0.58)

    v14_signals = []
    for _, row in df.iterrows():
        v13_signal = row.get('final_signal', 'NEUTRAL')
        regime = row.get('regime', 'MIXED')
        top_prob = row.get('top_prob', 0)
        bottom_prob = row.get('bottom_prob', 0)

        if v13_signal == 'NEUTRAL':
            v14_signals.append('NO TRADE')
            continue

        sig_prob = top_prob if v13_signal == 'BEARISH' else bottom_prob

        if regime == 'SELLER':
            if sig_prob < seller_min:
                v14_signals.append('NO TRADE')
                continue

        elif regime == 'MIXED':
            if sig_prob < mixed_min:
                v14_signals.append('NO TRADE')
                continue

        elif regime == 'BUYER':
            if v13_signal == 'BULLISH':
                v14_signals.append('NO TRADE')
                continue
            if sig_prob < buyer_min:
                v14_signals.append('NO TRADE')
                continue

        if v13_signal == 'BULLISH':
            v14_signals.append('SELL PE')
        elif v13_signal == 'BEARISH':
            v14_signals.append('SELL CE')
        else:
            v14_signals.append('NO TRADE')

    df['v14_signal'] = v14_signals
    return df


def _compute_vwap_breach(csv_path):
    """
    Compute per-minute ATM premium VWAP breach direction from raw option data.

    For each minute, compares ATM Call and Put last_price vs their VWAP
    (average_price column).

    BULLISH: CE last > CE VWAP, PE last < PE VWAP (call buyers dominant)
    BEARISH: CE last < CE VWAP, PE last > PE VWAP (put buyers dominant)
    MIXED:   both above or both below their VWAPs
    """
    raw = pd.read_csv(csv_path)
    raw['Timestamp'] = pd.to_datetime(raw['Timestamp'])
    raw['min_ts'] = raw['Timestamp'].dt.floor('min')

    if 'average_price' not in raw.columns:
        return {}

    spot_by_min = raw.groupby('min_ts')['underlying_price'].first()

    result = {}
    for ts, s in spot_by_min.items():
        atm = round(s / 50) * 50
        mask = (raw['min_ts'] == ts) & (raw['strike'] == atm)
        ce = raw[mask & (raw['type'] == 'CE')]
        pe = raw[mask & (raw['type'] == 'PE')]

        if ce.empty or pe.empty:
            result[ts] = 'MIXED'
            continue

        ce_ltp = ce['last_price'].iloc[-1]
        ce_vwap = ce['average_price'].iloc[-1]
        pe_ltp = pe['last_price'].iloc[-1]
        pe_vwap = pe['average_price'].iloc[-1]

        ce_above = ce_ltp > ce_vwap
        pe_above = pe_ltp > pe_vwap

        if ce_above and not pe_above:
            result[ts] = 'BULLISH'
        elif not ce_above and pe_above:
            result[ts] = 'BEARISH'
        else:
            result[ts] = 'MIXED'

    return result


def compute_morning_call(df, config=None):
    """
    Analyze the first 45 minutes of trading to produce a directional
    bias for the day: BEARISH / BULLISH / NEUTRAL with confidence.

    Looks at three independent signals:
      1. V13 probability bias (avg top_prob vs bottom_prob)
      2. Opening price action (spot trend in first 45 min)
      3. Straddle behavior (expanding = fear, decaying = calm)
    """
    if config is None:
        config = CONFIG_V14

    warmup = config.get('morning_call_warmup_minutes', 45)
    analysis_win = config.get('morning_call_analysis_window', 15)
    prob_gap_thresh = config.get('morning_call_prob_gap', 0.05)

    if 'minutes_since_open' not in df.columns or len(df) < warmup:
        return {'bias': 'NEUTRAL', 'confidence': 'LOW',
                'reasons': ['Insufficient data for morning call']}

    morning = df[df['minutes_since_open'] <= warmup]
    if len(morning) < 20:
        return {'bias': 'NEUTRAL', 'confidence': 'LOW',
                'reasons': ['Too few morning rows']}

    analysis = morning.tail(analysis_win)

    signals_align = 0
    reasons = []

    # Signal 1: V13 probability bias
    avg_top = analysis['top_prob'].dropna().mean()
    avg_bot = analysis['bottom_prob'].dropna().mean()
    prob_bias = None
    if not (np.isnan(avg_top) or np.isnan(avg_bot)):
        gap = avg_bot - avg_top
        if gap > prob_gap_thresh:
            prob_bias = 'BULLISH'
            reasons.append(f'V13 probs favor BULL (gap={gap:+.3f})')
        elif gap < -prob_gap_thresh:
            prob_bias = 'BEARISH'
            reasons.append(f'V13 probs favor BEAR (gap={gap:+.3f})')
        else:
            reasons.append(f'V13 probs neutral (gap={gap:+.3f})')

    # Signal 2: Opening price action
    spot_open = morning['spot'].iloc[0]
    spot_45m = morning['spot'].iloc[-1]
    open_return = spot_45m - spot_open
    price_bias = None
    if open_return > 30:
        price_bias = 'BULLISH'
        reasons.append(f'Spot up {open_return:+.0f} pts in first {warmup}m')
    elif open_return < -30:
        price_bias = 'BEARISH'
        reasons.append(f'Spot down {open_return:+.0f} pts in first {warmup}m')
    else:
        reasons.append(f'Spot flat ({open_return:+.0f} pts in first {warmup}m)')

    # Signal 3: Straddle behavior
    straddle_bias = None
    if 'atm_straddle_pct' in analysis.columns:
        straddle_vals = analysis['atm_straddle_pct'].dropna()
        if len(straddle_vals) >= 5:
            straddle_change = straddle_vals.iloc[-1] - straddle_vals.iloc[0]
            if straddle_change < -0.005:
                straddle_bias = 'DECAYING'
                reasons.append(f'Straddle decaying ({straddle_change:+.4f})')
            elif straddle_change > 0.005:
                straddle_bias = 'EXPANDING'
                reasons.append(f'Straddle expanding ({straddle_change:+.4f})')
            else:
                reasons.append(f'Straddle stable ({straddle_change:+.4f})')

    # Combine: BEARISH = top_prob dominant + spot down + straddle expanding
    #          BULLISH = bot_prob dominant + spot up + straddle decaying
    bull_votes = 0
    bear_votes = 0

    if prob_bias == 'BULLISH':
        bull_votes += 1
    elif prob_bias == 'BEARISH':
        bear_votes += 1

    if price_bias == 'BULLISH':
        bull_votes += 1
    elif price_bias == 'BEARISH':
        bear_votes += 1

    if straddle_bias == 'DECAYING':
        bull_votes += 1
    elif straddle_bias == 'EXPANDING':
        bear_votes += 1

    if bear_votes >= 2:
        bias = 'BEARISH'
    elif bull_votes >= 2:
        bias = 'BULLISH'
    else:
        bias = 'NEUTRAL'

    max_votes = max(bull_votes, bear_votes)
    if max_votes >= 3:
        confidence = 'HIGH'
    elif max_votes >= 2:
        confidence = 'MODERATE'
    else:
        confidence = 'LOW'

    return {
        'bias': bias,
        'confidence': confidence,
        'reasons': reasons,
        'prob_gap': float(avg_bot - avg_top) if not (np.isnan(avg_top) or np.isnan(avg_bot)) else 0,
        'open_return': float(open_return),
    }


def _apply_quality_filter(df, config=None):
    """
    Position-tracking state machine that replaces the simple quality filter.

    Iterates every minute, maintaining position state:
      FLAT     -> wait for quality entry -> ENTRY
      SELL_PE  -> monitor adverse -> STOP_EXIT if >= threshold
      SELL_CE  -> monitor adverse -> STOP_EXIT if >= threshold

    Quality checks for entries (unchanged):
      - prob_gap > threshold
      - move from open < max_move
      - max entries per day

    Signal types emitted:
      ENTRY     - quality signal accepted, position opened
      FLIP      - opposite-direction entry
      STOP_EXIT - adverse hit threshold, position closed

    Adds columns: position_state, adverse_from_entry, vwap_agrees
    """
    if config is None:
        config = CONFIG_V14

    min_gap = config.get('quality_min_prob_gap', 0.15)
    max_move = config.get('quality_max_move_from_open', 150)
    max_signals = config.get('quality_max_signals_per_day', 4)
    flip_gap = config.get('quality_flip_prob_gap', 0.12)
    max_flips = config.get('quality_max_flips_per_day', 1)
    stop_threshold = config.get('stop_adverse_threshold', 75)

    spot_arr = df['spot'].values
    day_open = spot_arr[0]

    regime_signal_set = set(df.index[df['v14_signal'] != 'NO TRADE'])

    n = len(df)
    final_signals = ['NO TRADE'] * n
    signal_types = [''] * n
    position_states = ['FLAT'] * n
    adverse_values = [np.nan] * n
    vwap_agrees_arr = [np.nan] * n

    state = 'FLAT'
    entry_spot = 0.0
    entry_dir = None
    passed_count = 0
    flip_count = 0
    last_passed_dir = None

    for i in range(n):
        idx = df.index[i]
        current_spot = spot_arr[i]

        if state == 'FLAT':
            position_states[i] = 'FLAT'

            if idx not in regime_signal_set:
                continue

            row = df.loc[idx]
            v14 = row['v14_signal']
            top_prob = row.get('top_prob', 0)
            bottom_prob = row.get('bottom_prob', 0)
            prob_gap = abs(top_prob - bottom_prob)

            current_dir = 'CE' if v14 == 'SELL CE' else 'PE'
            is_flip = (last_passed_dir is not None
                       and current_dir != last_passed_dir)

            required_gap = flip_gap if is_flip else min_gap
            if prob_gap < required_gap:
                continue

            move_from_open = current_spot - day_open
            if v14 == 'SELL CE' and move_from_open < -max_move:
                continue
            if v14 == 'SELL PE' and move_from_open > max_move:
                continue

            if is_flip:
                if flip_count >= max_flips:
                    continue
            else:
                if passed_count >= max_signals:
                    continue

            final_signals[i] = v14
            signal_types[i] = 'FLIP' if is_flip else 'ENTRY'

            vwap = row.get('vwap_breach', 'MIXED')
            expected = 'BULLISH' if current_dir == 'PE' else 'BEARISH'
            if vwap == expected:
                vwap_agrees_arr[i] = 1
            elif vwap != 'MIXED' and vwap != expected:
                vwap_agrees_arr[i] = -1
            else:
                vwap_agrees_arr[i] = 0

            state = 'SELL_' + current_dir
            entry_spot = current_spot
            entry_dir = current_dir
            last_passed_dir = current_dir
            position_states[i] = state

            if is_flip:
                flip_count += 1
            else:
                passed_count += 1

        else:
            if entry_dir == 'PE':
                adverse = entry_spot - current_spot
            else:
                adverse = current_spot - entry_spot

            position_states[i] = state
            adverse_values[i] = adverse

            if adverse >= stop_threshold:
                final_signals[i] = 'EXIT'
                signal_types[i] = 'STOP_EXIT'
                position_states[i] = 'FLAT'
                state = 'FLAT'
                entry_spot = 0.0
                entry_dir = None

    df['v14_signal'] = final_signals
    df['signal_type'] = signal_types
    df['position_state'] = position_states
    df['adverse_from_entry'] = adverse_values
    df['vwap_agrees'] = vwap_agrees_arr
    return df


def _build_regime_history(df):
    """Extract regime change timeline from the minute-by-minute data."""
    if 'regime' not in df.columns or len(df) == 0:
        return []

    history = []
    current_regime = df['regime'].iloc[0]
    start_ts = df['timestamp'].iloc[0]

    for i in range(1, len(df)):
        r = df['regime'].iloc[i]
        if r != current_regime:
            history.append({
                'regime': current_regime,
                'start': start_ts,
                'end': df['timestamp'].iloc[i],
            })
            current_regime = r
            start_ts = df['timestamp'].iloc[i]

    history.append({
        'regime': current_regime,
        'start': start_ts,
        'end': df['timestamp'].iloc[-1],
    })
    return history


def process_day(csv_path, artifacts, config_override=None, verbose=True):
    """
    Main V14 entry point.  Processes a single day's CSV and returns
    a rich result dict with regime classification, signals, and chart data.

    Parameters
    ----------
    csv_path : str
        Path to the intraday CSV file.
    artifacts : dict
        Output of load_artifacts() containing 'v13' and 'baseline'.
    config_override : dict, optional
        Override any CONFIG_V14 values.
    verbose : bool

    Returns
    -------
    dict with keys:
        regime, regime_score, regime_details,
        atm_straddle_premium, atm_straddle_pct, straddle_vs_baseline,
        iv_percentile, current_iv, dte,
        result_df (with position_state, adverse_from_entry, vwap_breach,
                   vwap_agrees columns),
        signals (with signal_type: ENTRY/FLIP/STOP_EXIT),
        regime_history, baseline_straddle_curve, morning_call
    """
    config = CONFIG_V14.copy()
    if config_override:
        config.update(config_override)

    v13_artifacts = artifacts.get('v13')
    baseline = artifacts.get('baseline')

    if v13_artifacts is None:
        if verbose:
            print("  WARNING: V13 model not loaded — running regime-only mode")
        result_df = _process_without_v13(csv_path, baseline, config, verbose)
    else:
        if verbose:
            print("  Running V13 model for direction signals ...")
        result_df = v13_process_new_day(csv_path, v13_artifacts, verbose=verbose)

    if result_df is None or len(result_df) == 0:
        if verbose:
            print("  ERROR: no data returned from processing")
        return None

    result_df = _add_straddle_features(result_df)
    result_df = _add_baseline_features(result_df, baseline)
    result_df = compute_regime(result_df, config)
    result_df = _apply_regime_filter(result_df, config)

    vwap_map = _compute_vwap_breach(csv_path)
    if vwap_map:
        result_ts = pd.to_datetime(result_df['timestamp']).dt.floor('min')
        result_df['vwap_breach'] = result_ts.map(vwap_map).fillna('MIXED')
    else:
        result_df['vwap_breach'] = 'MIXED'

    result_df = _apply_quality_filter(result_df, config)

    morning_call = compute_morning_call(result_df, config)

    last = result_df.iloc[-1]
    dte = int(last.get('dte', 0))
    current_iv = float(last.get('avg_iv', np.nan))

    regime_score = float(last.get('regime_score', 0))
    regime = last.get('regime', 'MIXED')

    signals_df = result_df[result_df['v14_signal'] != 'NO TRADE'].copy()
    regime_history = _build_regime_history(result_df)

    regime_details = {
        'straddle_trend_15': float(last.get('atm_straddle_mom_15', np.nan)),
        'straddle_vs_norm': float(last.get('straddle_vs_baseline', np.nan)),
        'iv_trend_15': float(last.get('iv_mom_15', np.nan)),
        'straddle_spot_ratio': float(last.get('straddle_spot_ratio_15', np.nan)),
    }

    baseline_curve = None
    if baseline is not None:
        tbl = baseline.get('straddle_by_dte_time')
        if tbl is not None and len(tbl) > 0:
            dte_data = tbl[tbl['dte'] == dte].set_index('time_bucket')
            if len(dte_data) > 0:
                baseline_curve = dte_data['straddle_pct_median']

    n_entries = (signals_df['signal_type'] == 'ENTRY').sum() if 'signal_type' in signals_df.columns else len(signals_df)
    n_stops = (signals_df['signal_type'] == 'STOP_EXIT').sum() if 'signal_type' in signals_df.columns else 0
    n_flips = (signals_df['signal_type'] == 'FLIP').sum() if 'signal_type' in signals_df.columns else 0

    result = {
        'regime': regime,
        'regime_score': regime_score,
        'regime_details': regime_details,
        'atm_straddle_premium': float(last.get('atm_straddle_premium', np.nan)),
        'atm_straddle_pct': float(last.get('atm_straddle_pct', np.nan)),
        'straddle_vs_baseline': float(last.get('straddle_vs_baseline', np.nan)),
        'iv_percentile': float(last.get('iv_percentile', np.nan)),
        'current_iv': current_iv,
        'dte': dte,
        'result_df': result_df,
        'signals': signals_df,
        'regime_history': regime_history,
        'baseline_straddle_curve': baseline_curve,
        'morning_call': morning_call,
    }

    if verbose:
        print(f"\n  --- V14 RESULT ---")
        print(f"  Morning Call: {morning_call['bias']} ({morning_call['confidence']})")
        for r in morning_call.get('reasons', []):
            print(f"    - {r}")
        print(f"  Regime: {regime} (score={regime_score:+.0f})")
        print(f"  ATM Straddle: {last.get('atm_straddle_premium', 0):.2f} Rs "
              f"({last.get('atm_straddle_pct', 0):.3f}% of spot)")
        if not np.isnan(last.get('straddle_vs_baseline', np.nan)):
            print(f"  vs Baseline: {last.get('straddle_vs_baseline', 0):+.1%}")
        if not np.isnan(last.get('iv_percentile', np.nan)):
            print(f"  IV: {current_iv:.2f} (P{last.get('iv_percentile', 0):.0f} for DTE={dte})")
        print(f"  V14 Signals: {len(signals_df)} "
              f"({n_entries} entry, {n_stops} stop, {n_flips} flip)")
        if len(signals_df) > 0:
            for _, sig_row in signals_df.iterrows():
                ts_str = pd.to_datetime(sig_row['timestamp']).strftime('%H:%M')
                stype = sig_row.get('signal_type', '')
                tag = f' [{stype}]' if stype else ''
                v14_sig = sig_row['v14_signal']

                if stype == 'STOP_EXIT':
                    adv = sig_row.get('adverse_from_entry', np.nan)
                    adv_str = f' adverse={adv:.0f}' if not np.isnan(adv) else ''
                    print(f"    {ts_str} EXIT{tag} spot={sig_row['spot']:.0f}"
                          f"{adv_str}")
                else:
                    va = sig_row.get('vwap_agrees', np.nan)
                    vwap_dir = sig_row.get('vwap_breach', '')
                    vwap_tag = ''
                    if not (isinstance(va, float) and np.isnan(va)):
                        agree_str = ('agree' if va > 0
                                     else 'disagree' if va < 0
                                     else 'neutral')
                        vwap_tag = f' VWAP:{vwap_dir}({agree_str})'
                    print(f"    {ts_str} {v14_sig}{tag} "
                          f"spot={sig_row['spot']:.0f} "
                          f"top={sig_row.get('top_prob', 0):.3f} "
                          f"bot={sig_row.get('bottom_prob', 0):.3f}"
                          f"{vwap_tag}")
        print(f"  Regime history: {len(regime_history)} phases")
        for phase in regime_history:
            s = pd.to_datetime(phase['start']).strftime('%H:%M')
            e = pd.to_datetime(phase['end']).strftime('%H:%M')
            print(f"    {s} - {e}: {phase['regime']}")

    return result


def _process_without_v13(csv_path, baseline, config, verbose):
    """
    Fallback when V13 model is not available.
    Runs only feature extraction (no ML signals).
    """
    from options_signal_generator_v13 import (
        process_single_file,
        add_derived_features,
        estimate_vwap,
        CONFIG as V13_CONFIG,
    )

    df_raw = pd.read_csv(csv_path)
    has_vwap = 'average_price' in df_raw.columns

    if not has_vwap:
        if verbose:
            print("  Estimating VWAP ...")
        df_raw = estimate_vwap(df_raw)
        fname = os.path.basename(csv_path)
        date_str = fname.split('_')[0]
        tmp_path = f'/tmp/{date_str}_v14_tmp.csv'
        df_raw.to_csv(tmp_path, index=False)
        day_df = process_single_file(tmp_path, V13_CONFIG, verbose=verbose)
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    else:
        day_df = process_single_file(csv_path, V13_CONFIG, verbose=verbose)

    if day_df is None:
        return None

    day_df = add_derived_features(day_df, V13_CONFIG)

    day_df['top_prob'] = np.nan
    day_df['bottom_prob'] = np.nan
    day_df['bull_prob'] = np.nan
    day_df['bear_prob'] = np.nan
    day_df['final_signal'] = 'NEUTRAL'
    day_df['signal_confidence'] = 'none'
    day_df['confluence_score'] = 0
    day_df['confluence_level'] = 'none'

    return day_df
