"""
OPTIONS SIGNAL GENERATOR V12 — TWO-STAGE REGIME + DIRECTION MODEL
===============================================================================
Architecture:
  Stage 1 — Regime Detector (binary):
    "Is the market in a pre-move state?"
    Features: uncertainty & activity signals — IV level, spread width/volatility,
    OI velocity, GEX sign, theta/vega ratio, premium velocity.
    Trained on ALL rows. Label: 1 if |forward return| > threshold, 0 otherwise.

  Stage 2 — Direction Classifier (binary):
    "Which direction will the move go?"  (only fires when Stage 1 says yes)
    Features: directional signals — PCR trend, VWAP concordance, net delta,
    IV skew direction, synthetic future spread, stickiness, spot momentum.
    Trained on MOVE-ONLY rows. Label: 1 if bullish, 0 if bearish.

  Inference probability:
    bull_prob = regime_prob × direction_prob
    bear_prob = regime_prob × (1 − direction_prob)
    This ensures low regime_prob → both probs low → no signal.

Inherits from V11:
  All data processing, feature engineering, VWAP estimation, 1-min resampling,
  confluence scoring, walk-forward validation, and mean-voting persistence.

Usage:
    from options_signal_generator_v12 import train_v12_model
    train_v12_model('/path/to/data', verbose=True)

    import joblib
    from options_signal_generator_v12 import process_new_day
    artifacts = joblib.load('options/v12_model.pkl')
    result_df = process_new_day('path/to/new.csv', artifacts)
    signals = result_df[result_df['final_signal'] != 'NEUTRAL']
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from glob import glob
import os
import time
import warnings
import joblib

warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================
CONFIG = {
    # Feature computation windows (~1 row per minute after 1-min resampling)
    'momentum_short': 5,
    'momentum_medium': 15,
    'momentum_long': 30,
    'rolling_window': 20,
    'rows_per_minute': 1,

    # Label creation — 60 min horizon matches multi-hour holding period better
    # than 15 min, while staying within microstructure predictability range
    'label_lookahead_minutes': 90,
    'label_min_move_pct': 0.10,
    'label_early_session_skip': 30,

    # VWAP
    'force_estimated_vwap': False,

    # XGBoost (shared hyperparameters for both stages)
    'n_estimators': 300,
    'max_depth': 5,
    'learning_rate': 0.05,
    'min_child_weight': 25,
    'subsample': 0.8,
    'colsample_bytree': 0.7,
    'reg_alpha': 0.3,
    'reg_lambda': 1.5,

    # Stage 1: Regime detection — threshold on P(move coming)
    'stage1_max_features': 30,
    'stage1_threshold': 0.45,

    # Stage 2: Direction classification — threshold on P(bull | move)
    # 0.60 means direction must deviate meaningfully from coin-flip
    'stage2_max_features': 30,
    'direction_bull_threshold': 0.60,
    'direction_bear_threshold': 0.40,

    # Signal generation — these apply to the product probs for compatibility
    # but the actual signal decision uses per-stage thresholds above
    'signal_cooldown': 45,
    'signal_persistence': 3,
    'min_warmup': 30,
    'use_mean_voting': True,
    'min_confluence': 1,

    # High confidence: both stages strongly agree
    'high_regime_threshold': 0.65,
    'high_direction_threshold': 0.75,

    # Validation
    'run_walk_forward': False,
    'walk_forward_min_train': 20,
    'walk_forward_step': 5,

    # Training data
    'max_train_days': 150,
    'min_date': '20250725',
    'max_date': '20260228',
    'exclude_dates': {'20260201'},
}


# ============================================================================
# STAGE-SPECIFIC FEATURE CANDIDATE POOLS
# ============================================================================
# Stage 1 (regime): uncertainty, activity, volatility — "is a move brewing?"
STAGE1_CANDIDATES = {
    # IV / volatility
    'avg_iv', 'avg_pe_iv', 'avg_ce_iv', 'iv_vs_day_mean', 'iv_dte_adjusted',
    'dte_x_avg_iv', 'iv_x_dte',
    'spot_volatility', 'volatility_ratio', 'spot_return',
    # Spreads
    'avg_pe_spread', 'avg_ce_spread',
    'pe_spread_vol_15', 'pe_spread_vol_30', 'ce_spread_vol_15', 'ce_spread_vol_30',
    'pe_spread_normalised', 'ce_spread_normalised',
    # OI velocity
    'net_oi_change', 'net_oi_cumsum', 'net_oi_change_zscore',
    # GEX
    'net_gex', 'net_gex_zscore', 'gex_sign_change', 'gex_regime',
    # Theta / vega
    'total_theta', 'total_vega', 'theta_vega_ratio', 'theta_vega_ratio_vol_30',
    # Premium velocity (acceleration = activity)
    'pe_premium_velocity', 'ce_premium_velocity',
    # Order book imbalance (absolute magnitude = activity)
    'pe_ob_imbalance', 'ce_ob_imbalance',
    'pe_ob_imbalance_zscore', 'ce_ob_imbalance_zscore',
    # Premium vs rolling extremes
    'pe_prem_vs_high', 'ce_prem_vs_high', 'pe_prem_vs_low', 'ce_prem_vs_low',
    # Market structure
    'day_range', 'position_in_range',
    # IV momentum (rate of IV change)
    'pe_otm1_iv_mom_s', 'ce_otm1_iv_mom_s',
    'pe_otm2_iv_mom_s', 'ce_otm2_iv_mom_s',
    'pe_otm3_iv_mom_s', 'ce_otm3_iv_mom_s',
}

# Stage 2 (direction): directional pressure signals — "which way?"
STAGE2_CANDIDATES = {
    # PCR
    'pcr_oi', 'pcr_vol', 'pcr_oi_mom_s', 'pcr_oi_mom_m', 'pcr_oi_zscore',
    # IV skew direction
    'iv_skew', 'iv_skew_mom_s', 'iv_skew_mom_m', 'iv_skew_zscore',
    'atm_iv_skew', 'atm_iv_skew_mom_s', 'atm_iv_skew_mom_m', 'atm_iv_skew_zscore',
    # IV term structure
    'pe_iv_term_ratio', 'ce_iv_term_ratio', 'pe_iv_term_ratio_mom', 'ce_iv_term_ratio_mom',
    # Synthetic future
    'synth_spot_spread', 'synth_spread_mom_s', 'synth_spread_mom_m', 'synth_spread_zscore',
    # Stickiness
    'net_stickiness', 'net_stickiness_zscore',
    'pe_stickiness', 'ce_stickiness', 'pe_stickiness_cumsum', 'ce_stickiness_cumsum',
    # Net delta
    'net_delta', 'net_delta_mom_s', 'net_delta_mom_m', 'net_delta_zscore',
    # VWAP concordance
    'pe_rejection_count', 'ce_rejection_count',
    'pe_avg_vwap_gap', 'ce_avg_vwap_gap', 'net_vwap_gap',
    'pe_avg_vwap_gap_mom_s', 'ce_avg_vwap_gap_mom_s', 'net_vwap_gap_mom_s',
    'pe_avg_vwap_gap_mom_m', 'ce_avg_vwap_gap_mom_m', 'net_vwap_gap_mom_m',
    'pe_avg_vwap_gap_zscore', 'ce_avg_vwap_gap_zscore', 'net_vwap_gap_zscore',
    'pe_vwap_gap_std', 'ce_vwap_gap_std',
    'had_prior_pe_breach', 'had_prior_ce_breach',
    'rejection_x_prior_breach', 'ce_rejection_x_prior_breach',
    # Spot direction
    'spot_mom_s', 'spot_mom_m', 'spot_mom_l',
    'trend_alignment', 'trend_short', 'trend_medium',
    # COG
    'cog_spread', 'cog_spread_mom_s', 'cog_spread_mom_m', 'cog_spread_zscore',
    # Max pain
    'spot_vs_maxpain', 'spot_vs_maxpain_mom_s', 'spot_vs_maxpain_mom_m',
    'spot_vs_maxpain_zscore',
    # Premium direction
    'pe_premium_mom_s', 'ce_premium_mom_s', 'pe_premium_mom_m', 'ce_premium_mom_m',
    'pe_premium_to_spot', 'ce_premium_to_spot',
    'ce_pe_ratio', 'ce_pe_ratio_mom',
    # Greeks ratios
    'gamma_ratio', 'avg_pe_delta', 'avg_ce_delta',
    # Premium residuals
    'pe_otm1_premium_residual', 'pe_otm2_premium_residual', 'pe_otm3_premium_residual',
    'ce_otm1_premium_residual', 'ce_otm2_premium_residual', 'ce_otm3_premium_residual',
    'pe_otm1_residual_cumsum', 'pe_otm2_residual_cumsum', 'pe_otm3_residual_cumsum',
    'ce_otm1_residual_cumsum', 'ce_otm2_residual_cumsum', 'ce_otm3_residual_cumsum',
    # DTE interactions
    'vwap_gap_x_dte', 'dte_x_rejection',
    # ATM VWAP
    'pe_atm_vwap_gap_mom_s', 'ce_atm_vwap_gap_mom_s',
}


# ============================================================================
# VWAP ESTIMATION  (unchanged from V10/V11)
# ============================================================================
def estimate_vwap(df_raw):
    """
    Estimate VWAP (average_price) from last_price + incremental volume.
    Validated: 0.945 correlation, 99% sign agreement on gap features.
    """
    df = df_raw.copy()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = df.sort_values(['strike', 'type', 'Timestamp']).reset_index(drop=True)
    df['average_price'] = np.nan

    for (strike, otype), grp in df.groupby(['strike', 'type']):
        idx = grp.index
        vol = grp['volume'].values
        price = grp['last_price'].values

        delta_vol = np.maximum(0, np.diff(vol, prepend=0))
        if vol[0] > 0:
            delta_vol[0] = vol[0]

        cum_pv = np.cumsum(price * delta_vol)
        cum_v = np.cumsum(delta_vol)

        estimated = np.where(cum_v > 0, cum_pv / cum_v, price)
        df.loc[idx, 'average_price'] = estimated

    if 'security_id' not in df.columns:
        df['security_id'] = 0

    return df


# ============================================================================
# DATA PROCESSING  (identical to V11)
# ============================================================================
def get_all_data_files(data_dir, config=None):
    if config is None:
        config = CONFIG
    exclude = config.get('exclude_dates', set())
    min_date = config.get('min_date', '00000000')
    max_date = config.get('max_date', None)

    files = sorted(glob(os.path.join(data_dir, '*_nifty_iv_data.csv')))
    result = []

    for f in files:
        fname = os.path.basename(f)
        date_str = fname.split('_')[0]

        if date_str in exclude:
            continue
        if date_str < min_date:
            continue
        if max_date and date_str > max_date:
            continue

        try:
            cols = pd.read_csv(f, nrows=0).columns.tolist()
            has_vwap = 'average_price' in cols
            result.append((date_str, f, has_vwap))
        except Exception:
            pass

    result.sort(key=lambda x: x[0])
    return result


def load_and_prepare_file(date_str, csv_path, has_actual_vwap, config=None, verbose=False):
    if config is None:
        config = CONFIG

    try:
        df_raw = pd.read_csv(csv_path)

        force_estimate = config.get('force_estimated_vwap', False)

        if force_estimate or not has_actual_vwap:
            if has_actual_vwap and force_estimate:
                df_raw = df_raw.drop(columns=['average_price'], errors='ignore')
            df_raw = estimate_vwap(df_raw)

        tmp_path = f'/tmp/{date_str}_nifty_iv_data_v12tmp.csv'
        df_raw.to_csv(tmp_path, index=False)

        day_df = process_single_file(tmp_path, config, verbose=False)

        try:
            os.remove(tmp_path)
        except OSError:
            pass

        if day_df is None or len(day_df) < 50:
            if verbose:
                print(f"    SKIP {date_str}: insufficient data")
            return None

        day_df = add_derived_features(day_df, config)
        day_df = create_labels(day_df, config)
        return day_df

    except Exception as e:
        if verbose:
            print(f"    ERROR {date_str}: {e}")
        return None


def convert_to_1min_data(df, time_col="Timestamp"):
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df["minute"] = df[time_col].dt.floor("T")
    return df.drop_duplicates(
        subset=["minute", "strike", "type", "expiry_date"],
        keep="last"
    ).drop(columns=["minute"])


def _compute_max_pain(all_ce, all_pe):
    ce_strikes = all_ce['strike'].values if len(all_ce) > 0 else np.array([])
    ce_oi = all_ce['oi'].fillna(0).values if len(all_ce) > 0 else np.array([])
    pe_strikes = all_pe['strike'].values if len(all_pe) > 0 else np.array([])
    pe_oi = all_pe['oi'].fillna(0).values if len(all_pe) > 0 else np.array([])

    if len(ce_strikes) == 0 and len(pe_strikes) == 0:
        return np.nan

    all_strikes = np.unique(np.concatenate([ce_strikes, pe_strikes]))
    if len(all_strikes) == 0:
        return np.nan

    min_loss = np.inf
    mp_strike = float(all_strikes[len(all_strikes) // 2])

    for k in all_strikes:
        ce_loss = np.sum(np.maximum(0, k - ce_strikes) * ce_oi) if len(ce_strikes) > 0 else 0.0
        pe_loss = np.sum(np.maximum(0, pe_strikes - k) * pe_oi) if len(pe_strikes) > 0 else 0.0
        total = ce_loss + pe_loss
        if total < min_loss:
            min_loss = total
            mp_strike = float(k)

    return mp_strike


def process_single_file(csv_path, config=None, verbose=False):
    """Load a raw CSV and extract per-timestamp features including full-chain aggregates."""
    if config is None:
        config = CONFIG

    df = pd.read_csv(csv_path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = convert_to_1min_data(df)

    fname = os.path.basename(csv_path)
    date_str = fname.split('_')[0]

    try:
        trade_date = pd.to_datetime(date_str, format='%Y%m%d')
        expiry_date = pd.to_datetime(df['expiry_date'].iloc[0])
        dte = max(0, (expiry_date - trade_date).days)
    except Exception:
        dte = 5

    has_vwap = 'average_price' in df.columns
    if not has_vwap and verbose:
        print(f"    WARNING: {fname} missing average_price (VWAP)")

    timestamps = sorted(df['Timestamp'].unique())
    strikes = sorted(df['strike'].unique())
    if len(strikes) < 7:
        if verbose:
            print(f"    SKIP {fname}: only {len(strikes)} strikes")
        return None
    strike_diffs = np.diff(strikes)
    strike_step = int(np.median(strike_diffs[strike_diffs > 0]))
    market_open = timestamps[0].replace(hour=9, minute=15, second=0)

    rows = []
    for ts in timestamps:
        ts_data = df[df['Timestamp'] == ts]
        if len(ts_data) == 0:
            continue

        spot = ts_data['underlying_price'].iloc[0]
        atm_strike = round(spot / strike_step) * strike_step
        mins_open = max(0, (ts - market_open).total_seconds() / 60)

        row = {
            'timestamp': ts, 'date': date_str, 'spot': spot,
            'dte': dte, 'minutes_since_open': mins_open,
        }

        # Full-chain aggregates
        all_pe = ts_data[ts_data['type'] == 'PE']
        all_ce = ts_data[ts_data['type'] == 'CE']

        ce_gamma = all_ce['gamma'].fillna(0).values
        ce_oi_vals = all_ce['oi'].fillna(0).values
        pe_gamma = all_pe['gamma'].fillna(0).values
        pe_oi_vals = all_pe['oi'].fillna(0).values

        ce_gex = (ce_gamma * ce_oi_vals).sum()
        pe_gex = (pe_gamma * pe_oi_vals).sum()
        row['net_gex'] = ce_gex - pe_gex

        ce_delta = all_ce['delta'].fillna(0).values
        pe_delta = all_pe['delta'].fillna(0).values
        row['net_delta'] = (ce_delta * ce_oi_vals).sum() + (pe_delta * pe_oi_vals).sum()

        pe_oi_sum = pe_oi_vals.sum()
        ce_oi_sum = ce_oi_vals.sum()
        row['pe_cog'] = (all_pe['strike'].values * pe_oi_vals).sum() / (pe_oi_sum + 1e-6)
        row['ce_cog'] = (all_ce['strike'].values * ce_oi_vals).sum() / (ce_oi_sum + 1e-6)
        row['cog_spread'] = row['pe_cog'] - row['ce_cog']

        row['max_pain'] = _compute_max_pain(all_ce, all_pe)
        row['spot_vs_maxpain'] = spot - row['max_pain'] if not np.isnan(row['max_pain']) else np.nan

        ce_theta = all_ce['theta'].fillna(0).abs().values
        pe_theta = all_pe['theta'].fillna(0).abs().values
        ce_vega = all_ce['vega'].fillna(0).values
        pe_vega = all_pe['vega'].fillna(0).values
        row['total_theta'] = (ce_theta * ce_oi_vals).sum() + (pe_theta * pe_oi_vals).sum()
        row['total_vega'] = (ce_vega * ce_oi_vals).sum() + (pe_vega * pe_oi_vals).sum()

        row['total_pe_oi'] = all_pe['oi'].sum()
        row['total_ce_oi'] = all_ce['oi'].sum()
        row['total_pe_vol'] = all_pe['volume'].sum()
        row['total_ce_vol'] = all_ce['volume'].sum()
        row['pe_oi_change'] = (all_pe['oi'] - all_pe['previous_oi']).sum()
        row['ce_oi_change'] = (all_ce['oi'] - all_ce['previous_oi']).sum()

        for otm_n in [1, 2, 3]:
            for otype, sign in [('PE', -1), ('CE', 1)]:
                strike = atm_strike + sign * otm_n * strike_step
                pfx = f'{otype.lower()}_otm{otm_n}'
                opt = ts_data[(ts_data['type'] == otype) & (ts_data['strike'] == strike)]
                if len(opt) == 0:
                    continue
                r = opt.iloc[0]
                row[f'{pfx}_last'] = r['last_price']
                row[f'{pfx}_iv'] = r['implied_volatility']
                row[f'{pfx}_delta'] = r.get('delta', np.nan)
                row[f'{pfx}_gamma'] = r.get('gamma', np.nan)
                row[f'{pfx}_theta'] = r.get('theta', np.nan)
                row[f'{pfx}_vega'] = r.get('vega', np.nan)
                row[f'{pfx}_oi'] = r['oi']
                row[f'{pfx}_prev_oi'] = r['previous_oi']
                row[f'{pfx}_volume'] = r['volume']
                row[f'{pfx}_bid'] = r.get('top_bid_quantity', 0)
                row[f'{pfx}_ask'] = r.get('top_ask_quantity', 0)
                bid_p = r.get('top_bid_price', 0)
                ask_p = r.get('top_ask_price', 0)
                row[f'{pfx}_spread'] = (ask_p - bid_p) if (ask_p > 0 and bid_p > 0) else np.nan
                if has_vwap:
                    vwap = r.get('average_price', 0)
                    row[f'{pfx}_vwap'] = vwap
                    if vwap > 0:
                        row[f'{pfx}_vwap_gap'] = (r['last_price'] - vwap) / vwap * 100
                        row[f'{pfx}_above_vwap'] = 1 if r['last_price'] > vwap else 0
                    else:
                        row[f'{pfx}_vwap_gap'] = 0.0
                        row[f'{pfx}_above_vwap'] = 0

        for otype, label in [('PE', 'pe_atm'), ('CE', 'ce_atm')]:
            atm = ts_data[(ts_data['type'] == otype) & (ts_data['strike'] == atm_strike)]
            if len(atm) > 0:
                r = atm.iloc[0]
                row[f'{label}_iv'] = r['implied_volatility']
                row[f'{label}_last'] = r['last_price']
                if has_vwap:
                    vwap = r.get('average_price', 0)
                    row[f'{label}_vwap'] = vwap
                    if vwap > 0:
                        row[f'{label}_vwap_gap'] = (r['last_price'] - vwap) / vwap * 100

        rows.append(row)

    if len(rows) == 0:
        return None

    result = pd.DataFrame(rows)
    if verbose:
        print(f"    {fname}: {len(result)} timestamps, DTE={dte}")
    return result


# ============================================================================
# DERIVED FEATURES  (identical to V11)
# ============================================================================
def add_derived_features(df, config=None):
    if config is None:
        config = CONFIG
    mom_s = config['momentum_short']
    mom_m = config['momentum_medium']
    mom_l = config['momentum_long']
    win = config['rolling_window']
    zscore_mp = min(win, 15)

    # VWAP Concordance
    for side in ['pe', 'ce']:
        above_cols = [f'{side}_otm{n}_above_vwap' for n in [1, 2, 3]
                      if f'{side}_otm{n}_above_vwap' in df.columns]
        gap_cols = [f'{side}_otm{n}_vwap_gap' for n in [1, 2, 3]
                    if f'{side}_otm{n}_vwap_gap' in df.columns]
        if above_cols:
            df[f'{side}_rejection_count'] = len(above_cols) - df[above_cols].sum(axis=1)
        else:
            df[f'{side}_rejection_count'] = 0
        if gap_cols:
            df[f'{side}_avg_vwap_gap'] = df[gap_cols].mean(axis=1)
            df[f'{side}_vwap_gap_std'] = df[gap_cols].std(axis=1)
        else:
            df[f'{side}_avg_vwap_gap'] = 0.0
            df[f'{side}_vwap_gap_std'] = 0.0

    df['net_vwap_gap'] = df['pe_avg_vwap_gap'] - df['ce_avg_vwap_gap']

    df['pe_max_vwap_gap_so_far'] = df['pe_avg_vwap_gap'].expanding().max()
    df['ce_max_vwap_gap_so_far'] = df['ce_avg_vwap_gap'].expanding().max()
    df['had_prior_pe_breach'] = (df['pe_max_vwap_gap_so_far'] > 0).astype(int)
    df['had_prior_ce_breach'] = (df['ce_max_vwap_gap_so_far'] > 0).astype(int)

    # IV Features
    pe_iv = [f'pe_otm{n}_iv' for n in [1, 2, 3] if f'pe_otm{n}_iv' in df.columns]
    ce_iv = [f'ce_otm{n}_iv' for n in [1, 2, 3] if f'ce_otm{n}_iv' in df.columns]
    df['avg_pe_iv'] = df[pe_iv].mean(axis=1) if pe_iv else np.nan
    df['avg_ce_iv'] = df[ce_iv].mean(axis=1) if ce_iv else np.nan
    df['avg_iv'] = (df['avg_pe_iv'] + df['avg_ce_iv']) / 2
    df['iv_skew'] = df['avg_pe_iv'] - df['avg_ce_iv']
    df['dte_x_avg_iv'] = df['dte'] * df['avg_iv']
    dte_factor = np.sqrt(7 / (df['dte'] + 0.5))
    df['iv_dte_adjusted'] = df['avg_iv'] / dte_factor
    df['iv_vs_day_mean'] = df['avg_iv'] / (df['avg_iv'].expanding().mean() + 1e-6)

    # Premium Features
    pe_p = [f'pe_otm{n}_last' for n in [1, 2, 3] if f'pe_otm{n}_last' in df.columns]
    ce_p = [f'ce_otm{n}_last' for n in [1, 2, 3] if f'ce_otm{n}_last' in df.columns]
    df['avg_pe_premium'] = df[pe_p].mean(axis=1) if pe_p else np.nan
    df['avg_ce_premium'] = df[ce_p].mean(axis=1) if ce_p else np.nan
    df['pe_premium_to_spot'] = df['avg_pe_premium'] / df['spot'] * 100
    df['ce_premium_to_spot'] = df['avg_ce_premium'] / df['spot'] * 100
    df['pe_premium_mom_s'] = df['avg_pe_premium'].diff(mom_s)
    df['ce_premium_mom_s'] = df['avg_ce_premium'].diff(mom_s)
    df['pe_premium_mom_m'] = df['avg_pe_premium'].diff(mom_m)
    df['ce_premium_mom_m'] = df['avg_ce_premium'].diff(mom_m)
    df['pe_premium_velocity'] = df['pe_premium_mom_s'].diff(mom_s)
    df['ce_premium_velocity'] = df['ce_premium_mom_s'].diff(mom_s)
    df['pe_prem_rolling_high'] = df['avg_pe_premium'].rolling(win * 2).max()
    df['ce_prem_rolling_high'] = df['avg_ce_premium'].rolling(win * 2).max()
    df['pe_prem_vs_high'] = df['avg_pe_premium'] / (df['pe_prem_rolling_high'] + 0.01)
    df['ce_prem_vs_high'] = df['avg_ce_premium'] / (df['ce_prem_rolling_high'] + 0.01)
    df['pe_prem_rolling_low'] = df['avg_pe_premium'].rolling(win * 2).min()
    df['ce_prem_rolling_low'] = df['avg_ce_premium'].rolling(win * 2).min()
    df['pe_prem_vs_low'] = df['avg_pe_premium'] / (df['pe_prem_rolling_low'] + 0.01)
    df['ce_prem_vs_low'] = df['avg_ce_premium'] / (df['ce_prem_rolling_low'] + 0.01)
    df['ce_pe_ratio'] = df['avg_ce_premium'] / (df['avg_pe_premium'] + 0.01)
    df['ce_pe_ratio_mom'] = df['ce_pe_ratio'].diff(mom_s)

    # Theta Features
    pe_th = [f'pe_otm{n}_theta' for n in [1, 2, 3] if f'pe_otm{n}_theta' in df.columns]
    ce_th = [f'ce_otm{n}_theta' for n in [1, 2, 3] if f'ce_otm{n}_theta' in df.columns]
    df['avg_pe_theta'] = df[pe_th].mean(axis=1) if pe_th else np.nan
    df['avg_ce_theta'] = df[ce_th].mean(axis=1) if ce_th else np.nan
    df['pe_theta_norm'] = df['avg_pe_theta'] / (df['avg_pe_premium'] + 0.01)
    df['ce_theta_norm'] = df['avg_ce_theta'] / (df['avg_ce_premium'] + 0.01)

    # Greeks Aggregates
    pe_gm = [f'pe_otm{n}_gamma' for n in [1, 2, 3] if f'pe_otm{n}_gamma' in df.columns]
    ce_gm = [f'ce_otm{n}_gamma' for n in [1, 2, 3] if f'ce_otm{n}_gamma' in df.columns]
    df['avg_pe_gamma'] = df[pe_gm].mean(axis=1) if pe_gm else np.nan
    df['avg_ce_gamma'] = df[ce_gm].mean(axis=1) if ce_gm else np.nan
    df['gamma_ratio'] = df['avg_pe_gamma'] / (df['avg_ce_gamma'] + 1e-6)
    pe_dl = [f'pe_otm{n}_delta' for n in [1, 2, 3] if f'pe_otm{n}_delta' in df.columns]
    ce_dl = [f'ce_otm{n}_delta' for n in [1, 2, 3] if f'ce_otm{n}_delta' in df.columns]
    df['avg_pe_delta'] = df[pe_dl].mean(axis=1) if pe_dl else np.nan
    df['avg_ce_delta'] = df[ce_dl].mean(axis=1) if ce_dl else np.nan

    # OI Features
    df['net_oi_change'] = df['pe_oi_change'] - df['ce_oi_change']
    df['pcr_oi'] = df['total_pe_oi'] / (df['total_ce_oi'] + 1)
    df['pcr_vol'] = df['total_pe_vol'] / (df['total_ce_vol'] + 1)
    df['net_oi_cumsum'] = df['net_oi_change'].rolling(mom_s, min_periods=1).sum()

    # Order Book Imbalance
    for side in ['pe', 'ce']:
        bids = [f'{side}_otm{n}_bid' for n in [1, 2, 3] if f'{side}_otm{n}_bid' in df.columns]
        asks = [f'{side}_otm{n}_ask' for n in [1, 2, 3] if f'{side}_otm{n}_ask' in df.columns]
        if bids and asks:
            b = df[bids].sum(axis=1)
            a = df[asks].sum(axis=1)
            df[f'{side}_ob_imbalance'] = (b - a) / (b + a + 1)
        else:
            df[f'{side}_ob_imbalance'] = 0.0

    # Spread Features
    for side in ['pe', 'ce']:
        sp_cols = [f'{side}_otm{n}_spread' for n in [1, 2, 3] if f'{side}_otm{n}_spread' in df.columns]
        df[f'avg_{side}_spread'] = df[sp_cols].mean(axis=1) if sp_cols else np.nan

    # Spot Features
    df['spot_return'] = df['spot'].pct_change()
    df['spot_mom_s'] = df['spot'].pct_change(mom_s)
    df['spot_mom_m'] = df['spot'].pct_change(mom_m)
    df['spot_mom_l'] = df['spot'].pct_change(mom_l)
    df['day_high'] = df['spot'].expanding().max()
    df['day_low'] = df['spot'].expanding().min()
    df['day_range'] = df['day_high'] - df['day_low']
    df['position_in_range'] = (df['spot'] - df['day_low']) / (df['day_range'] + 0.01)
    df['spot_volatility'] = df['spot_return'].rolling(win, min_periods=2).std()
    short_vol = df['spot'].rolling(mom_s, min_periods=2).std()
    long_vol = df['spot'].rolling(win * 2, min_periods=2).std()
    df['volatility_ratio'] = short_vol / (long_vol + 0.01)
    sma_s = df['spot'].rolling(mom_s * 3, min_periods=2).mean()
    sma_m = df['spot'].rolling(win * 2, min_periods=2).mean()
    df['trend_short'] = np.sign(df['spot'] - sma_s)
    df['trend_medium'] = np.sign(df['spot'] - sma_m)
    df['trend_alignment'] = df['trend_short'] + df['trend_medium']

    # Momentum of key derived features
    for col in ['pe_avg_vwap_gap', 'ce_avg_vwap_gap', 'net_vwap_gap',
                'iv_skew', 'net_oi_change', 'pcr_oi']:
        if col in df.columns:
            df[f'{col}_mom_s'] = df[col].diff(mom_s)
            df[f'{col}_mom_m'] = df[col].diff(mom_m)

    # Rolling Z-scores
    for col in ['pe_avg_vwap_gap', 'ce_avg_vwap_gap', 'net_vwap_gap',
                'net_oi_change', 'pcr_oi', 'iv_skew',
                'pe_ob_imbalance', 'ce_ob_imbalance', 'net_oi_cumsum']:
        if col in df.columns:
            rm = df[col].rolling(win, min_periods=zscore_mp).mean()
            rs = df[col].rolling(win, min_periods=zscore_mp).std()
            df[f'{col}_zscore'] = (df[col] - rm) / (rs + 1e-6)

    # Interaction Features
    df['rejection_x_prior_breach'] = df['pe_rejection_count'] * df['had_prior_pe_breach']
    df['ce_rejection_x_prior_breach'] = df['ce_rejection_count'] * df['had_prior_ce_breach']
    df['vwap_gap_x_dte'] = df['net_vwap_gap'] * df['dte']
    df['iv_x_dte'] = df['avg_iv'] * df['dte']
    df['dte_x_rejection'] = df['dte'] * df['pe_rejection_count']

    if 'pe_atm_vwap_gap' in df.columns:
        df['pe_atm_vwap_gap_mom_s'] = df['pe_atm_vwap_gap'].diff(mom_s)
    if 'ce_atm_vwap_gap' in df.columns:
        df['ce_atm_vwap_gap_mom_s'] = df['ce_atm_vwap_gap'].diff(mom_s)

    for n in [1, 2, 3]:
        for side in ['pe', 'ce']:
            iv_col = f'{side}_otm{n}_iv'
            if iv_col in df.columns:
                df[f'{iv_col}_mom_s'] = df[iv_col].diff(mom_s)

    # Set B: Synthetic future
    if 'ce_atm_last' in df.columns and 'pe_atm_last' in df.columns:
        df['synthetic_future'] = df['spot'] + df['ce_atm_last'] - df['pe_atm_last']
        df['synth_spot_spread'] = df['synthetic_future'] - df['spot']
        df['synth_spread_mom_s'] = df['synth_spot_spread'].diff(mom_s)
        df['synth_spread_mom_m'] = df['synth_spot_spread'].diff(mom_m)
        roll_m = df['synth_spot_spread'].rolling(30, min_periods=10).mean()
        roll_s = df['synth_spot_spread'].rolling(30, min_periods=10).std()
        df['synth_spread_zscore'] = (df['synth_spot_spread'] - roll_m) / (roll_s + 1e-6)

    # Set C: Delta-adjusted premium residuals
    spot_chg = df['spot'].diff()
    for n in [1, 2, 3]:
        for side, sign in [('pe', -1), ('ce', 1)]:
            last_col = f'{side}_otm{n}_last'
            delta_col = f'{side}_otm{n}_delta'
            if last_col in df.columns and delta_col in df.columns:
                theoretical = df[delta_col] * spot_chg
                actual = df[last_col].diff()
                residual = actual - theoretical
                df[f'{side}_otm{n}_premium_residual'] = residual
                df[f'{side}_otm{n}_residual_cumsum'] = residual.rolling(10, min_periods=3).sum()

    pe_residuals = [f'pe_otm{n}_premium_residual' for n in [1, 2, 3]
                    if f'pe_otm{n}_premium_residual' in df.columns]
    ce_residuals = [f'ce_otm{n}_premium_residual' for n in [1, 2, 3]
                    if f'ce_otm{n}_premium_residual' in df.columns]
    if pe_residuals:
        df['pe_stickiness'] = df[pe_residuals].mean(axis=1)
        df['pe_stickiness_cumsum'] = df['pe_stickiness'].rolling(10, min_periods=3).sum()
    if ce_residuals:
        df['ce_stickiness'] = df[ce_residuals].mean(axis=1)
        df['ce_stickiness_cumsum'] = df['ce_stickiness'].rolling(10, min_periods=3).sum()
    if 'pe_stickiness' in df.columns and 'ce_stickiness' in df.columns:
        df['net_stickiness'] = df['pe_stickiness'] - df['ce_stickiness']
        df['net_stickiness_zscore'] = (
            (df['net_stickiness'] - df['net_stickiness'].rolling(30).mean()) /
            (df['net_stickiness'].rolling(30).std() + 1e-6)
        )

    # Set D: ATM-specific IV skew
    if 'pe_atm_iv' in df.columns and 'ce_atm_iv' in df.columns:
        df['atm_iv_skew'] = df['pe_atm_iv'] - df['ce_atm_iv']
        df['atm_iv_skew_mom_s'] = df['atm_iv_skew'].diff(mom_s)
        df['atm_iv_skew_mom_m'] = df['atm_iv_skew'].diff(mom_m)
        df['atm_iv_skew_zscore'] = (
            (df['atm_iv_skew'] - df['atm_iv_skew'].rolling(30).mean()) /
            (df['atm_iv_skew'].rolling(30).std() + 1e-6)
        )
    for side in ['pe', 'ce']:
        otm3 = f'{side}_otm3_iv'
        otm1 = f'{side}_otm1_iv'
        if otm3 in df.columns and otm1 in df.columns:
            df[f'{side}_iv_term_ratio'] = df[otm3] / (df[otm1] + 1e-6)
            df[f'{side}_iv_term_ratio_mom'] = df[f'{side}_iv_term_ratio'].diff(mom_s)

    # Set E: Spread volatility
    for side in ['pe', 'ce']:
        spread_col = f'avg_{side}_spread'
        if spread_col in df.columns:
            df[f'{side}_spread_vol_15'] = df[spread_col].rolling(15, min_periods=5).std()
            df[f'{side}_spread_vol_30'] = df[spread_col].rolling(30, min_periods=10).std()
            df[f'{side}_spread_normalised'] = df[spread_col] / (df[f'{side}_spread_vol_30'] + 1e-6)

    # Set F: Full-chain derived signals
    for col in ['net_gex', 'net_delta', 'cog_spread', 'spot_vs_maxpain',
                'synth_spot_spread', 'net_stickiness', 'atm_iv_skew']:
        if col in df.columns:
            rm = df[col].rolling(win, min_periods=10).mean()
            rs = df[col].rolling(win, min_periods=10).std()
            zscore_col = f'{col}_zscore'
            if zscore_col not in df.columns:
                df[zscore_col] = (df[col] - rm) / (rs + 1e-6)
            df[f'{col}_mom_s'] = df[col].diff(mom_s)
            df[f'{col}_mom_m'] = df[col].diff(mom_m)

    if 'net_gex' in df.columns:
        gex_sign = np.sign(df['net_gex'])
        df['gex_sign_change'] = (gex_sign != gex_sign.shift(1)).astype(int)
        df['gex_regime'] = gex_sign

    if 'total_theta' in df.columns and 'total_vega' in df.columns:
        df['theta_vega_ratio'] = df['total_theta'] / (df['total_vega'] + 1e-6)
        df['theta_vega_ratio_vol_30'] = df['theta_vega_ratio'].rolling(30).std()

    return df


# ============================================================================
# LABEL CREATION
# ============================================================================
def create_labels(df, config=None):
    """
    Creates three label columns:
      target         : {-1, 0, +1} — backward compatible with V11
      target_regime  : {0, 1}      — Stage 1: is a significant move happening?
      target_direction: {0, 1, NaN} — Stage 2: 1=bullish, 0=bearish (NaN when no move)
    """
    if config is None:
        config = CONFIG

    spot = df['spot'].values
    n = len(spot)
    lookahead = int(config['label_lookahead_minutes'] * config['rows_per_minute'])
    min_move = config['label_min_move_pct'] / 100
    early_skip = config.get('label_early_session_skip', 30)
    mins_open = df['minutes_since_open'].values

    targets = np.zeros(n, dtype=int)
    regime = np.zeros(n, dtype=int)
    direction = np.full(n, np.nan)

    for i in range(n - lookahead):
        if mins_open[i] < early_skip:
            continue

        final_ret = (spot[i + lookahead] - spot[i]) / spot[i]

        if final_ret > min_move:
            targets[i] = 1
            regime[i] = 1
            direction[i] = 1.0
        elif final_ret < -min_move:
            targets[i] = -1
            regime[i] = 1
            direction[i] = 0.0

    df['target'] = targets
    df['target_regime'] = regime
    df['target_direction'] = direction
    return df


# ============================================================================
# FEATURE SELECTION (per-stage)
# ============================================================================
def _select_features_for_stage(X_df, y, candidate_pool, max_features, stage_name, verbose=True):
    """
    MI-based feature selection within a candidate pool.
    Only considers features present in both X_df.columns and candidate_pool.
    """
    min_validity = 0.60
    available = [c for c in X_df.columns
                 if c in candidate_pool and X_df[c].notna().mean() >= min_validity]
    if len(available) == 0:
        if verbose:
            print(f"    {stage_name}: WARNING — no candidate features found in data")
        return [], []

    X_sub = X_df[available].copy()
    valid_mask = X_sub.notna().all(axis=1)
    X_valid = X_sub.loc[valid_mask].fillna(0).values
    y_valid = y[valid_mask.values] if hasattr(valid_mask, 'values') else y[valid_mask]

    if len(X_valid) < 50:
        if verbose:
            print(f"    {stage_name}: WARNING — too few samples ({len(X_valid)})")
        return available[:max_features], []

    mi_scores = mutual_info_classif(
        X_valid, y_valid,
        discrete_features=False,
        random_state=42,
    )

    scored = sorted(zip(available, mi_scores), key=lambda x: -x[1])
    selected = [f for f, _ in scored[:max_features]]

    if verbose:
        print(f"    {stage_name}: selected {len(selected)} from {len(available)} candidates")
        print(f"    Top 10 by MI:")
        for feat, mi in scored[:10]:
            print(f"      {feat:<50s} MI={mi:.5f}")

    return selected, scored


def select_features_stage1(train_df, config=None, verbose=True):
    """Select features for Stage 1 (regime detection) using MI against regime label."""
    if config is None:
        config = CONFIG

    X_df = train_df.select_dtypes(include=[np.number])
    y = train_df['target_regime'].values

    return _select_features_for_stage(
        X_df, y, STAGE1_CANDIDATES,
        config.get('stage1_max_features', 30),
        'Stage 1 (regime)', verbose,
    )


def select_features_stage2(train_df, config=None, verbose=True):
    """Select features for Stage 2 (direction) using MI against direction label on move-only rows."""
    if config is None:
        config = CONFIG

    move_mask = train_df['target_regime'] == 1
    move_df = train_df.loc[move_mask].copy()

    if len(move_df) < 50:
        if verbose:
            print("    Stage 2: WARNING — too few move samples")
        available = [c for c in move_df.select_dtypes(include=[np.number]).columns
                     if c in STAGE2_CANDIDATES]
        return available[:config.get('stage2_max_features', 30)], []

    X_df = move_df.select_dtypes(include=[np.number])
    y = move_df['target_direction'].values.astype(int)

    return _select_features_for_stage(
        X_df, y, STAGE2_CANDIDATES,
        config.get('stage2_max_features', 30),
        'Stage 2 (direction)', verbose,
    )


# ============================================================================
# CONFLUENCE SCORING  (same as V11)
# ============================================================================
def compute_confluence(row, signal_direction):
    score = 0
    d = signal_direction

    if 'pcr_vol' in row.index:
        if d == 1 and row['pcr_vol'] < 1.3:
            score += 1
        if d == -1 and row['pcr_vol'] > 1.5:
            score += 1

    if 'synth_spot_spread' in row.index and not np.isnan(row.get('synth_spot_spread', np.nan)):
        if d == 1 and row['synth_spot_spread'] > 5:
            score += 1
        if d == -1 and row['synth_spot_spread'] < -5:
            score += 1

    if 'net_stickiness_zscore' in row.index and not np.isnan(row.get('net_stickiness_zscore', np.nan)):
        if d == 1 and row['net_stickiness_zscore'] < -0.5:
            score += 1
        if d == -1 and row['net_stickiness_zscore'] > 0.5:
            score += 1

    if 'net_gex' in row.index and not np.isnan(row.get('net_gex', np.nan)):
        if row['net_gex'] < 0:
            score += 1

    if 'spot_vs_maxpain' in row.index and not np.isnan(row.get('spot_vs_maxpain', np.nan)):
        if d == -1 and row['spot_vs_maxpain'] < -150:
            score += 1
        if d == 1 and row['spot_vs_maxpain'] > 50:
            score += 1

    if 'pe_rejection_count' in row.index:
        if d == -1 and row['pe_rejection_count'] >= 2:
            score += 1
    if 'ce_rejection_count' in row.index:
        if d == 1 and row['ce_rejection_count'] >= 2:
            score += 1

    return score


# ============================================================================
# SIGNAL GENERATION  (two-stage)
# ============================================================================
def generate_signals(day_df, regime_model, direction_model,
                     regime_scaler, direction_scaler,
                     regime_features, direction_features, config=None):
    """
    Two-stage signal generation.
    bull_prob = regime_prob × direction_prob
    bear_prob = regime_prob × (1 − direction_prob)
    """
    if config is None:
        config = CONFIG

    df = day_df.copy()

    # Stage 1: regime probabilities (all rows with valid features)
    regime_valid_mask = df[regime_features].notna().all(axis=1)
    regime_valid_idx = df.index[regime_valid_mask]

    df['regime_prob'] = np.nan
    df['direction_prob'] = np.nan
    df['bull_prob'] = np.nan
    df['bear_prob'] = np.nan
    df['final_signal'] = 'NEUTRAL'
    df['signal_confidence'] = 'none'
    df['confluence_score'] = 0
    df['confluence_level'] = 'none'

    if len(regime_valid_idx) == 0:
        return df

    X_regime = regime_scaler.transform(df.loc[regime_valid_idx, regime_features].values)
    rp = regime_model.predict_proba(X_regime)[:, 1]
    df.loc[regime_valid_idx, 'regime_prob'] = rp

    # Stage 2: direction probabilities (only rows with valid direction features)
    dir_valid_mask = df[direction_features].notna().all(axis=1)
    combined_valid_mask = regime_valid_mask & dir_valid_mask
    combined_valid_idx = df.index[combined_valid_mask]

    if len(combined_valid_idx) > 0:
        X_dir = direction_scaler.transform(df.loc[combined_valid_idx, direction_features].values)
        dp = direction_model.predict_proba(X_dir)[:, 1]
        df.loc[combined_valid_idx, 'direction_prob'] = dp

    # Compute combined probabilities where both stages have valid output
    both_valid = df['regime_prob'].notna() & df['direction_prob'].notna()
    df.loc[both_valid, 'bull_prob'] = df.loc[both_valid, 'regime_prob'] * df.loc[both_valid, 'direction_prob']
    df.loc[both_valid, 'bear_prob'] = df.loc[both_valid, 'regime_prob'] * (1 - df.loc[both_valid, 'direction_prob'])

    # For rows with regime_prob but no direction_prob, set neutral
    regime_only = df['regime_prob'].notna() & df['direction_prob'].isna()
    df.loc[regime_only, 'bull_prob'] = 0.0
    df.loc[regime_only, 'bear_prob'] = 0.0

    # Signal generation — threshold each stage independently
    valid_idx = df.index[both_valid]
    if len(valid_idx) == 0:
        return df

    cooldown = config['signal_cooldown']
    persistence = config['signal_persistence']
    warmup = config['min_warmup']
    min_confluence = config.get('min_confluence', 1)

    # Per-stage thresholds (the core fix vs thresholding the product)
    s1_thresh = config.get('stage1_threshold', 0.45)
    dir_bull = config.get('direction_bull_threshold', 0.60)
    dir_bear = config.get('direction_bear_threshold', 0.40)

    # High confidence thresholds
    hi_regime = config.get('high_regime_threshold', 0.65)
    hi_dir = config.get('high_direction_threshold', 0.75)

    minutes = df['minutes_since_open'].values
    last_signal_time = -cooldown * 2

    for pos in range(persistence - 1, len(valid_idx)):
        i = valid_idx[pos]
        row_pos = df.index.get_loc(i)

        if row_pos < warmup:
            continue

        current_min = minutes[row_pos]
        if current_min - last_signal_time < cooldown:
            continue

        window_start = max(0, pos - persistence + 1)
        window_slice = valid_idx[window_start:pos + 1]

        # Stage 1 gate: is the market in a pre-move state?
        mean_regime = df.loc[window_slice, 'regime_prob'].mean()
        if mean_regime < s1_thresh:
            continue

        # Stage 2 gate: which direction? (threshold independently, not the product)
        mean_dir = df.loc[window_slice, 'direction_prob'].mean()

        signal = None
        direction = 0
        if mean_dir > dir_bull:
            direction = 1
            cscore = compute_confluence(df.loc[i], direction)
            if cscore >= min_confluence:
                signal = 'BULLISH'
                conf = 'high' if (mean_regime >= hi_regime and mean_dir >= hi_dir) else 'normal'
        elif mean_dir < dir_bear:
            direction = -1
            cscore = compute_confluence(df.loc[i], direction)
            if cscore >= min_confluence:
                signal = 'BEARISH'
                conf = 'high' if (mean_regime >= hi_regime and mean_dir <= (1 - hi_dir)) else 'normal'

        if signal:
            df.at[i, 'final_signal'] = signal
            df.at[i, 'signal_confidence'] = conf
            df.at[i, 'confluence_score'] = cscore
            if cscore >= 3:
                df.at[i, 'confluence_level'] = 'high'
            elif cscore == 2:
                df.at[i, 'confluence_level'] = 'medium'
            else:
                df.at[i, 'confluence_level'] = 'low'
            last_signal_time = current_min

    return df


# ============================================================================
# MODEL EVALUATION
# ============================================================================
def evaluate_model(test_days, regime_model, direction_model,
                   regime_scaler, direction_scaler,
                   regime_features, direction_features, config=None, verbose=True):
    if config is None:
        config = CONFIG

    all_results = []
    stage1_tp = stage1_fp = stage1_fn = stage1_tn = 0

    for day_df in test_days:
        date = day_df['date'].iloc[0]
        result = generate_signals(
            day_df, regime_model, direction_model,
            regime_scaler, direction_scaler,
            regime_features, direction_features, config,
        )

        # Stage 1 diagnostics
        if 'target_regime' in day_df.columns:
            regime_valid = result['regime_prob'].notna()
            if regime_valid.any():
                pred_regime = (result.loc[regime_valid, 'regime_prob'] > config.get('stage1_threshold', 0.5)).astype(int)
                actual_regime = day_df.loc[regime_valid.values if hasattr(regime_valid, 'values') else regime_valid, 'target_regime']
                if len(pred_regime) == len(actual_regime):
                    stage1_tp += ((pred_regime == 1) & (actual_regime == 1)).sum()
                    stage1_fp += ((pred_regime == 1) & (actual_regime == 0)).sum()
                    stage1_fn += ((pred_regime == 0) & (actual_regime == 1)).sum()
                    stage1_tn += ((pred_regime == 0) & (actual_regime == 0)).sum()

        signals = result[result['final_signal'] != 'NEUTRAL'].copy()
        if len(signals) == 0:
            if verbose:
                print(f"    {date}: 0 signals")
            continue

        spot_vals = result['spot'].values
        lookahead = int(config['label_lookahead_minutes'] * config['rows_per_minute'])
        sig_results = []

        for idx in signals.index:
            pos = result.index.get_loc(idx)
            end = min(pos + lookahead, len(spot_vals))
            future = spot_vals[pos + 1:end]
            if len(future) < 5:
                continue

            s_type = signals.at[idx, 'final_signal']
            move = future[-1] - spot_vals[pos]
            move_pct = move / spot_vals[pos] * 100
            correct = (s_type == 'BULLISH' and move > 0) or (s_type == 'BEARISH' and move < 0)
            ts = signals.at[idx, 'timestamp']
            if isinstance(ts, pd.Timestamp):
                ts = ts.strftime('%H:%M')

            sig_results.append({
                'date': date, 'time': ts,
                'signal': s_type,
                'bull_prob': signals.at[idx, 'bull_prob'],
                'bear_prob': signals.at[idx, 'bear_prob'],
                'regime_prob': signals.at[idx, 'regime_prob'],
                'direction_prob': signals.at[idx, 'direction_prob'],
                'confidence': signals.at[idx, 'signal_confidence'],
                'confluence_score': signals.at[idx, 'confluence_score'],
                'confluence_level': signals.at[idx, 'confluence_level'],
                'move_pts': move, 'move_pct': move_pct,
                'correct': correct,
            })

        if verbose and sig_results:
            n_correct = sum(s['correct'] for s in sig_results)
            prec = n_correct / len(sig_results) * 100
            print(f"    {date}: {len(sig_results)} signals, prec={prec:.0f}%")
            for s in sig_results:
                ok = '✓' if s['correct'] else '✗'
                lbl = 'BULL' if s['signal'] == 'BULLISH' else 'BEAR'
                print(f"      {s['time']} {lbl} "
                      f"regime={s['regime_prob']:.2f} dir={s['direction_prob']:.2f} "
                      f"→ bp={s['bull_prob']:.2f}/brp={s['bear_prob']:.2f} "
                      f"[{s['confidence']}] conf={s['confluence_score']} "
                      f"-> {s['move_pts']:+.0f}pts ({s['move_pct']:+.2f}%) {ok}")

        all_results.extend(sig_results)

    if verbose:
        # Stage 1 summary
        s1_total = stage1_tp + stage1_fp + stage1_fn + stage1_tn
        if s1_total > 0:
            s1_prec = stage1_tp / (stage1_tp + stage1_fp) if (stage1_tp + stage1_fp) > 0 else 0
            s1_recall = stage1_tp / (stage1_tp + stage1_fn) if (stage1_tp + stage1_fn) > 0 else 0
            print(f"\n    ── STAGE 1 (Regime Detector) ──")
            print(f"    TP={stage1_tp} FP={stage1_fp} FN={stage1_fn} TN={stage1_tn}")
            print(f"    Precision: {s1_prec:.1%}  Recall: {s1_recall:.1%}")

        # Signal summary
        if all_results:
            total = len(all_results)
            correct = sum(s['correct'] for s in all_results)
            avg_move = np.mean([abs(s['move_pts']) for s in all_results])

            print(f"\n    ── COMBINED SIGNALS ──")
            print(f"    Total: {total}, Correct: {correct}, "
                  f"Precision: {correct / total * 100:.1f}%")

            for lvl in ['high', 'medium', 'low']:
                subset = [s for s in all_results if s['confluence_level'] == lvl]
                if subset:
                    sc = sum(s['correct'] for s in subset)
                    print(f"    Confluence={lvl}: {len(subset)} signals, "
                          f"Precision: {sc / len(subset) * 100:.1f}%")

            print(f"    Avg signals/day: {total / max(1, len(test_days)):.1f}")
            print(f"    Avg |move|: {avg_move:.0f} pts")

    return all_results


# ============================================================================
# WALK-FORWARD VALIDATION
# ============================================================================
def _train_fold(train_days, config, verbose=False):
    """Train both stages on given day DataFrames. Returns all artifacts or Nones."""
    train_df = pd.concat(train_days, ignore_index=True)

    s1_feats, _ = select_features_stage1(train_df, config, verbose=verbose)
    s2_feats, _ = select_features_stage2(train_df, config, verbose=verbose)

    if len(s1_feats) < 3 or len(s2_feats) < 3:
        return None, None, None, None, None, None

    # Stage 1
    s1_valid = train_df.dropna(subset=s1_feats).copy()
    X1 = s1_valid[s1_feats].values
    y1 = s1_valid['target_regime'].values

    scaler1 = StandardScaler()
    X1_scaled = scaler1.fit_transform(X1)

    n_pos = y1.sum()
    n_neg = len(y1) - n_pos
    spw1 = n_neg / (n_pos + 1) * 0.8

    mdl1 = xgb.XGBClassifier(
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        min_child_weight=config['min_child_weight'],
        subsample=config['subsample'],
        colsample_bytree=config['colsample_bytree'],
        reg_alpha=config['reg_alpha'],
        reg_lambda=config['reg_lambda'],
        scale_pos_weight=spw1,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1,
    )
    mdl1.fit(X1_scaled, y1)

    # Stage 2
    move_mask = train_df['target_regime'] == 1
    move_df = train_df.loc[move_mask].copy()
    s2_valid = move_df.dropna(subset=s2_feats).copy()
    X2 = s2_valid[s2_feats].values
    y2 = s2_valid['target_direction'].values.astype(int)

    scaler2 = StandardScaler()
    X2_scaled = scaler2.fit_transform(X2)

    n_bull = y2.sum()
    n_bear = len(y2) - n_bull
    spw2 = n_bear / (n_bull + 1) if n_bull < n_bear else n_bull / (n_bear + 1)

    mdl2 = xgb.XGBClassifier(
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        min_child_weight=config['min_child_weight'],
        subsample=config['subsample'],
        colsample_bytree=config['colsample_bytree'],
        reg_alpha=config['reg_alpha'],
        reg_lambda=config['reg_lambda'],
        scale_pos_weight=spw2,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1,
    )
    mdl2.fit(X2_scaled, y2)

    return mdl1, mdl2, scaler1, scaler2, s1_feats, s2_feats


def walk_forward_evaluate(all_days, config, min_train_days=20, step=5, verbose=True):
    results_by_fold = []
    fold = 0

    for train_end in range(min_train_days, len(all_days) - step, step):
        train_days = all_days[:train_end]
        test_days = all_days[train_end:train_end + step]

        if verbose:
            test_dates = [d['date'].iloc[0] for d in test_days if len(d) > 0]
            print(f"\n    ── Fold {fold}: train={len(train_days)} days, test={test_dates} ──")

        m1, m2, s1, s2, f1, f2 = _train_fold(train_days, config, verbose=False)
        if m1 is None:
            if verbose:
                print(f"    Fold {fold}: training failed — skipping")
            fold += 1
            continue

        fold_results = evaluate_model(
            test_days, m1, m2, s1, s2, f1, f2, config, verbose=verbose,
        )

        n_signals = len(fold_results)
        n_correct = sum(r['correct'] for r in fold_results)
        prec = n_correct / n_signals if n_signals > 0 else 0.0
        hc = [r for r in fold_results if r['confluence_level'] == 'high']
        hc_prec = sum(r['correct'] for r in hc) / len(hc) if hc else 0.0

        fold_result = {
            'fold': fold,
            'train_days': len(train_days),
            'test_dates': [d['date'].iloc[0] for d in test_days if len(d) > 0],
            'precision': prec,
            'hc_precision': hc_prec,
            'n_signals': n_signals,
            'n_hc_signals': len(hc),
        }
        results_by_fold.append(fold_result)
        fold += 1

    if verbose and results_by_fold:
        precisions = [r['precision'] for r in results_by_fold if r['n_signals'] > 0]
        print(f"\n    ── WALK-FORWARD SUMMARY ({len(results_by_fold)} folds) ──")
        if precisions:
            print(f"    Precision: {np.mean(precisions):.1%} ± {np.std(precisions):.1%}")
            print(f"    Min fold: {min(precisions):.1%}, Max fold: {max(precisions):.1%}")
        total_signals = sum(r['n_signals'] for r in results_by_fold)
        print(f"    Total signals across folds: {total_signals}")

    return results_by_fold


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def train_v12_model(data_dir, n_test_days=4, save_path='options/v12_model.pkl',
                    config=None, verbose=True):
    if config is None:
        config = CONFIG
    T0 = time.time()

    if verbose:
        print("=" * 72)
        print("  OPTIONS SIGNAL GENERATOR V12 – TRAINING")
        print("  (Two-Stage: Regime Detector + Direction Classifier)")
        print("=" * 72)
        if config.get('force_estimated_vwap', False):
            print("  VWAP MODE: force_estimated_vwap=True")
        else:
            print("  VWAP MODE: using actual VWAP when available")

    # Step 1: Find files
    if verbose:
        print(f"\n  [1/7] Scanning for data files in {data_dir} ...")
    all_file_info = get_all_data_files(data_dir, config)
    n_actual = sum(1 for _, _, v in all_file_info if v)
    n_estimated = sum(1 for _, _, v in all_file_info if not v)
    if verbose:
        print(f"         Found {len(all_file_info)} files "
              f"(>= {config.get('min_date', 'none')}, "
              f"{n_actual} actual VWAP, {n_estimated} estimated)")

    if len(all_file_info) < 10:
        raise ValueError(f"Need at least 10 files, found {len(all_file_info)}")

    # Step 2: Train/test split
    max_train = config.get('max_train_days', 80)
    all_dates = [d for d, _, _ in all_file_info]
    if len(all_dates) <= n_test_days:
        raise ValueError(f"Only {len(all_dates)} dates — need more than {n_test_days}")

    test_date_set = set(all_dates[-n_test_days:])
    train_candidates = [(d, f, v) for d, f, v in all_file_info if d not in test_date_set]
    train_file_info = train_candidates[-max_train:]
    test_file_info = [(d, f, v) for d, f, v in all_file_info if d in test_date_set]

    if verbose:
        print(f"         Training: {len(train_file_info)} days "
              f"({train_file_info[0][0]} to {train_file_info[-1][0]})")
        print(f"         Test: {sorted(test_date_set)}")

    # Step 3: Process files
    if verbose:
        print(f"\n  [2/7] Processing {len(train_file_info)} training files ...")

    train_days = []
    n_actual_used = n_estimated_used = 0

    for i, (date_str, fpath, has_vwap) in enumerate(train_file_info):
        day_df = load_and_prepare_file(date_str, fpath, has_vwap, config, verbose=False)
        if day_df is not None:
            train_days.append(day_df)
            if has_vwap and not config.get('force_estimated_vwap', False):
                n_actual_used += 1
            else:
                n_estimated_used += 1

        if verbose and ((i + 1) % 10 == 0 or i == len(train_file_info) - 1):
            elapsed = time.time() - T0
            print(f"         [{i + 1}/{len(train_file_info)}] {date_str}  ({elapsed:.0f}s)")

    if verbose:
        print(f"\n  [3/7] Processing {len(test_file_info)} test files ...")

    test_days = []
    for date_str, fpath, has_vwap in test_file_info:
        day_df = load_and_prepare_file(date_str, fpath, has_vwap, config, verbose=False)
        if day_df is not None:
            test_days.append(day_df)
        if verbose:
            print(f"         {date_str} done")

    train_df = pd.concat(train_days, ignore_index=True)
    n_total = len(train_df)
    n_move = (train_df['target_regime'] == 1).sum()
    n_bull = (train_df['target'] == 1).sum()
    n_bear = (train_df['target'] == -1).sum()
    if verbose:
        print(f"\n         Train: {len(train_days)} days, {n_total:,} rows")
        print(f"         Regime: {n_move} move ({n_move / n_total:.1%}), "
              f"{n_total - n_move} calm ({(n_total - n_move) / n_total:.1%})")
        print(f"         Direction: {n_bull} bull, {n_bear} bear "
              f"(of {n_move} moves)")

    # Step 4: Feature selection for both stages
    if verbose:
        print(f"\n  [4/7] Stage 1 feature selection (regime detection) ...")
    s1_feats, s1_scores = select_features_stage1(train_df, config, verbose=verbose)

    if verbose:
        print(f"\n  [5/7] Stage 2 feature selection (direction classification) ...")
    s2_feats, s2_scores = select_features_stage2(train_df, config, verbose=verbose)

    if len(s1_feats) < 3 or len(s2_feats) < 3:
        raise ValueError("Too few features selected")

    # Step 5: Train Stage 1 (regime detector)
    if verbose:
        print(f"\n  [6/7] Training Stage 1: Regime Detector ...")

    s1_valid = train_df.dropna(subset=s1_feats).copy()
    X1 = s1_valid[s1_feats].values
    y1 = s1_valid['target_regime'].values

    scaler1 = StandardScaler()
    X1_scaled = scaler1.fit_transform(X1)

    n_pos = y1.sum()
    n_neg = len(y1) - n_pos
    spw1 = n_neg / (n_pos + 1) * 0.8

    regime_model = xgb.XGBClassifier(
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        min_child_weight=config['min_child_weight'],
        subsample=config['subsample'],
        colsample_bytree=config['colsample_bytree'],
        reg_alpha=config['reg_alpha'],
        reg_lambda=config['reg_lambda'],
        scale_pos_weight=spw1,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1,
    )
    regime_model.fit(X1_scaled, y1)

    if verbose:
        print(f"    Regime model: {n_pos} move / {n_neg} calm, spw={spw1:.2f}")
        imp = sorted(zip(s1_feats, regime_model.feature_importances_), key=lambda x: -x[1])
        print(f"    Top 7 features:")
        for feat, importance in imp[:7]:
            print(f"      {feat:<50s} {importance:.4f}")

    # Step 6: Train Stage 2 (direction classifier)
    if verbose:
        print(f"\n         Training Stage 2: Direction Classifier ...")

    move_mask = train_df['target_regime'] == 1
    move_df = train_df.loc[move_mask].copy()
    s2_valid = move_df.dropna(subset=s2_feats).copy()
    X2 = s2_valid[s2_feats].values
    y2 = s2_valid['target_direction'].values.astype(int)

    scaler2 = StandardScaler()
    X2_scaled = scaler2.fit_transform(X2)

    n_bull_s2 = y2.sum()
    n_bear_s2 = len(y2) - n_bull_s2
    spw2 = n_bear_s2 / (n_bull_s2 + 1) if n_bull_s2 < n_bear_s2 else n_bull_s2 / (n_bear_s2 + 1)

    direction_model = xgb.XGBClassifier(
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        min_child_weight=config['min_child_weight'],
        subsample=config['subsample'],
        colsample_bytree=config['colsample_bytree'],
        reg_alpha=config['reg_alpha'],
        reg_lambda=config['reg_lambda'],
        scale_pos_weight=spw2,
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1,
    )
    direction_model.fit(X2_scaled, y2)

    if verbose:
        print(f"    Direction model: {n_bull_s2} bull / {n_bear_s2} bear, spw={spw2:.2f}")
        imp = sorted(zip(s2_feats, direction_model.feature_importances_), key=lambda x: -x[1])
        print(f"    Top 7 features:")
        for feat, importance in imp[:7]:
            print(f"      {feat:<50s} {importance:.4f}")

    # Step 7: Evaluate
    if verbose:
        print(f"\n  [7/7] Evaluating on {len(test_days)} test days ...")

    evaluate_model(
        test_days, regime_model, direction_model,
        scaler1, scaler2, s1_feats, s2_feats, config, verbose=verbose,
    )

    # Walk-forward
    if config.get('run_walk_forward', False):
        if verbose:
            print(f"\n  [WF] Running walk-forward validation ...")
        all_processed = train_days + test_days
        wf_results = walk_forward_evaluate(
            all_processed, config,
            min_train_days=config.get('walk_forward_min_train', 20),
            step=config.get('walk_forward_step', 5),
            verbose=verbose,
        )
    else:
        wf_results = None

    # Save
    artifacts = {
        'regime_model': regime_model,
        'direction_model': direction_model,
        'regime_scaler': scaler1,
        'direction_scaler': scaler2,
        'regime_features': s1_feats,
        'direction_features': s2_feats,
        'config': config,
        'train_dates': sorted(set(d['date'].iloc[0] for d in train_days)),
        'test_dates': sorted(test_date_set),
        'stage1_feature_scores': [(f, s) for f, s in s1_scores[:20]] if s1_scores else [],
        'stage2_feature_scores': [(f, s) for f, s in s2_scores[:20]] if s2_scores else [],
        'n_actual_vwap_days': n_actual_used,
        'n_estimated_vwap_days': n_estimated_used,
        'walk_forward_results': wf_results,
        'version': 'v12',
    }

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    joblib.dump(artifacts, save_path)
    if verbose:
        print(f"\n  Model saved to: {save_path}")
        print(f"  Total time: {time.time() - T0:.0f}s")
        print("=" * 72)

    return artifacts


# ============================================================================
# PROCESS NEW DAY  (inference — simulator-compatible interface)
# ============================================================================
def process_new_day(csv_path, artifacts, config_override=None, verbose=True):
    """
    Process a new CSV with the two-stage V12 model.
    Interface identical to V10/V11 for simulator compatibility.

    Returns DataFrame with:
        timestamp, spot, date, dte, minutes_since_open,
        regime_prob, direction_prob, bull_prob, bear_prob,
        final_signal, signal_confidence,
        confluence_score, confluence_level,
        + all derived features
    """
    regime_model = artifacts['regime_model']
    direction_model = artifacts['direction_model']
    regime_scaler = artifacts['regime_scaler']
    direction_scaler = artifacts['direction_scaler']
    regime_features = artifacts['regime_features']
    direction_features = artifacts['direction_features']
    config = artifacts['config'].copy()
    if config_override:
        config.update(config_override)

    if verbose:
        print(f"  Processing: {csv_path}")

    df_raw = pd.read_csv(csv_path)
    has_vwap = 'average_price' in df_raw.columns
    force_estimate = config.get('force_estimated_vwap', False)

    if force_estimate or not has_vwap:
        if has_vwap and force_estimate:
            df_raw = df_raw.drop(columns=['average_price'], errors='ignore')
        if verbose:
            mode = "forced estimation" if (has_vwap and force_estimate) else "estimation (no actual)"
            print(f"  Estimating VWAP ({mode}) ...")
        df_raw = estimate_vwap(df_raw)

        fname = os.path.basename(csv_path)
        date_str = fname.split('_')[0]
        tmp_path = f'/tmp/{date_str}_nifty_iv_data_v12tmp.csv'
        df_raw.to_csv(tmp_path, index=False)
        day_df = process_single_file(tmp_path, config, verbose=verbose)
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    else:
        day_df = process_single_file(csv_path, config, verbose=verbose)

    if day_df is None:
        if verbose:
            print("  ERROR: could not process file")
        return None

    day_df = add_derived_features(day_df, config)

    if verbose:
        vwap_status = "estimated" if (force_estimate or not has_vwap) else "actual"
        r_ok = day_df[regime_features].notna().all(axis=1).sum()
        d_ok = day_df[direction_features].notna().all(axis=1).sum()
        print(f"  Timestamps: {len(day_df)}, DTE: {day_df['dte'].iloc[0]}, "
              f"VWAP: {vwap_status}")
        print(f"  Stage 1 features OK: {r_ok}, Stage 2 features OK: {d_ok}")

    result = generate_signals(
        day_df, regime_model, direction_model,
        regime_scaler, direction_scaler,
        regime_features, direction_features, config,
    )

    signals = result[result['final_signal'] != 'NEUTRAL']
    if verbose:
        n_bull = (signals['final_signal'] == 'BULLISH').sum()
        n_bear = (signals['final_signal'] == 'BEARISH').sum()
        n_hc = (signals['confluence_level'] == 'high').sum()
        print(f"  Signals: {len(signals)} total "
              f"(BULL={n_bull}, BEAR={n_bear}, high-confluence={n_hc})")

    return result


# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    data_dir = '/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data'

    artifacts = train_v12_model(
        data_dir,
        n_test_days=4,
        save_path='options/v12_model.pkl',
        verbose=True,
    )
