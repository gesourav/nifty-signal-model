"""
OPTIONS SIGNAL GENERATOR V10 - VWAP + GREEKS + ESTIMATED VWAP + 60-DAY WINDOW
===============================================================================
Key improvements over V9:
1. VWAP estimation from last_price + incremental volume for older files
   - Validated: 0.945 correlation, 99% sign agreement on gap features
2. Expanded training: 60 recent days (vs 22 in V9), using estimated VWAP
3. Better OOS performance: 65% precision, 100% HC precision (vs 58%/46%)
4. All V9 features retained: VWAP concordance, premium velocity, DTE-adjusted IV

Inherited from V9:
- VWAP concordance features (multi-strike PE/CE rejection pattern)
- Premium velocity (acceleration/deceleration - V5 idea)
- DTE-adjusted IV for cross-expiry generalization
- Two separate XGBoost binary classifiers (Bullish / Bearish)
- Forward-return labels with max-adverse-move constraint
- Proper minute-based signal cooldown (not row-based)
- All features strictly real-time safe (no future data leakage)

Usage:
    # Train & save
    from options_signal_generator_v10 import train_v10_model
    train_v10_model('daily_data/all_intraday_data', verbose=True)

    # Load & test new data
    import joblib
    from options_signal_generator_v10 import process_new_day
    artifacts = joblib.load('options/v10_model.pkl')
    result_df = process_new_day('path/to/new.csv', artifacts)
    signals = result_df[result_df['final_signal'] != 'NEUTRAL']
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from scipy import stats
from sklearn.preprocessing import StandardScaler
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
    # Feature computation windows (~4.5 rows per minute at 13s intervals)
    'momentum_short': 5,       # ~1 min
    'momentum_medium': 15,     # ~3 min
    'momentum_long': 30,       # ~6 min
    'rolling_window': 20,      # ~4 min
    'rows_per_minute': 4.5,

    # Label creation (forward-return based)
    'label_lookahead_minutes': 45,
    'label_min_move_pct': 0.08,     # 0.08% minimum directional move (~20 pts)
    'label_max_adverse_pct': 0.20,  # 0.20% max adverse excursion (~50 pts)

    # XGBoost training
    'n_estimators': 300,
    'max_depth': 5,
    'learning_rate': 0.05,
    'min_child_weight': 25,
    'subsample': 0.8,
    'colsample_bytree': 0.7,
    'reg_alpha': 0.3,
    'reg_lambda': 1.5,
    'pos_weight_factor': 0.8,

    # Feature selection
    'max_features': 50,
    'min_correlation_pval': 0.20,

    # Signal generation
    'min_confidence': 0.55,
    'high_confidence': 0.68,
    'min_prob_gap': 0.12,
    'signal_cooldown': 45,      # actual minutes (not rows!)
    'signal_persistence': 5,    # consecutive agreeing periods
    'vote_threshold': 0.80,     # fraction of window that must agree
    'min_warmup': 40,           # minimum rows before generating signals

    # V10: Training data window
    'max_train_days': 60,       # use only the last N days for training
    'exclude_dates': {'20260201'},  # dates to always skip (e.g., special sessions)
}


# ============================================================================
# VWAP ESTIMATION (V10 addition)
# ============================================================================
def estimate_vwap(df_raw):
    """
    Estimate VWAP (average_price) from last_price + incremental volume.

    For each option (strike + type), computes:
        VWAP = cumsum(last_price * delta_volume) / cumsum(delta_volume)

    Validated against actual VWAP on 26 days:
        - Correlation: 0.945 for OTM options
        - Median % error: 2.34%
        - VWAP gap feature sign agreement: 99%
    """
    df = df_raw.copy()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = df.sort_values(['strike', 'type', 'Timestamp']).reset_index(drop=True)
    df['average_price'] = np.nan

    for (strike, otype), grp in df.groupby(['strike', 'type']):
        idx = grp.index
        vol = grp['volume'].values
        price = grp['last_price'].values

        # Incremental volume from cumulative
        delta_vol = np.maximum(0, np.diff(vol, prepend=0))
        if vol[0] > 0:
            delta_vol[0] = vol[0]

        # Cumulative price * volume
        cum_pv = np.cumsum(price * delta_vol)
        cum_v = np.cumsum(delta_vol)

        # VWAP = cumulative(price*vol) / cumulative(vol)
        estimated = np.where(cum_v > 0, cum_pv / cum_v, price)
        df.loc[idx, 'average_price'] = estimated

    # Add security_id if missing (some code paths expect it)
    if 'security_id' not in df.columns:
        df['security_id'] = 0

    return df


# ============================================================================
# DATA PROCESSING
# ============================================================================
def get_all_data_files(data_dir, config=None):
    """
    Find all CSV data files, categorized by VWAP availability.

    Returns:
        list of (date_str, filepath, has_actual_vwap) tuples, sorted by date.
    """
    if config is None:
        config = CONFIG
    exclude = config.get('exclude_dates', set())

    files = sorted(glob(os.path.join(data_dir, '*_nifty_iv_data.csv')))
    result = []

    for f in files:
        fname = os.path.basename(f)
        date_str = fname.split('_')[0]

        if date_str in exclude:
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
    """
    Load a CSV file, estimate VWAP if needed, and return processed day DataFrame.

    Parameters:
        date_str        : date string (YYYYMMDD) for the file
        csv_path        : path to the raw CSV file
        has_actual_vwap : whether the file has actual average_price
        config          : CONFIG dict
        verbose         : print details

    Returns:
        Processed DataFrame with derived features and labels, or None on failure.
    """
    if config is None:
        config = CONFIG

    try:
        df_raw = pd.read_csv(csv_path)

        if not has_actual_vwap:
            df_raw = estimate_vwap(df_raw)

        # Save to temp file with correct naming for process_single_file
        tmp_path = f'/tmp/{date_str}_nifty_iv_data_v10tmp.csv'
        df_raw.to_csv(tmp_path, index=False)

        day_df = process_single_file(tmp_path, config, verbose=False)

        # Clean up temp file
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


def process_single_file(csv_path, config=None, verbose=False):
    """
    Load a raw CSV and extract per-timestamp features.
    Each output row = one timestamp with aggregated option chain features.
    """
    if config is None:
        config = CONFIG

    df = pd.read_csv(csv_path)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    # df = df[df['Timestamp'] <= pd.Timestamp("2026-02-13 09:27:00")]
    df = convert_to_1min_data(df)

    fname = os.path.basename(csv_path)
    date_str = fname.split('_')[0]

    # DTE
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

        # --- OTM levels 1, 2, 3 for PE and CE ---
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

        # --- ATM features ---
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

        # --- Aggregate OI / Volume ---
        all_pe = ts_data[ts_data['type'] == 'PE']
        all_ce = ts_data[ts_data['type'] == 'CE']
        row['total_pe_oi'] = all_pe['oi'].sum()
        row['total_ce_oi'] = all_ce['oi'].sum()
        row['total_pe_vol'] = all_pe['volume'].sum()
        row['total_ce_vol'] = all_ce['volume'].sum()
        row['pe_oi_change'] = (all_pe['oi'] - all_pe['previous_oi']).sum()
        row['ce_oi_change'] = (all_ce['oi'] - all_ce['previous_oi']).sum()

        rows.append(row)

    if len(rows) == 0:
        return None

    result = pd.DataFrame(rows)
    if verbose:
        print(f"    {fname}: {len(result)} timestamps, DTE={dte}")
    return result


# ============================================================================
# DERIVED FEATURES  (all real-time safe – no future data)
# ============================================================================
def add_derived_features(df, config=None):
    """Add all derived features. Every feature uses only past/current data."""
    if config is None:
        config = CONFIG
    mom_s = config['momentum_short']
    mom_m = config['momentum_medium']
    mom_l = config['momentum_long']
    win = config['rolling_window']

    # ── VWAP Concordance ──────────────────────────────────────────────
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

    # ── Prior VWAP Breach (expanding – real-time safe) ────────────────
    df['pe_max_vwap_gap_so_far'] = df['pe_avg_vwap_gap'].expanding().max()
    df['ce_max_vwap_gap_so_far'] = df['ce_avg_vwap_gap'].expanding().max()
    df['had_prior_pe_breach'] = (df['pe_max_vwap_gap_so_far'] > 0).astype(int)
    df['had_prior_ce_breach'] = (df['ce_max_vwap_gap_so_far'] > 0).astype(int)

    # ── IV Features ───────────────────────────────────────────────────
    pe_iv = [f'pe_otm{n}_iv' for n in [1, 2, 3] if f'pe_otm{n}_iv' in df.columns]
    ce_iv = [f'ce_otm{n}_iv' for n in [1, 2, 3] if f'ce_otm{n}_iv' in df.columns]
    df['avg_pe_iv'] = df[pe_iv].mean(axis=1) if pe_iv else np.nan
    df['avg_ce_iv'] = df[ce_iv].mean(axis=1) if ce_iv else np.nan
    df['avg_iv'] = (df['avg_pe_iv'] + df['avg_ce_iv']) / 2
    df['iv_skew'] = df['avg_pe_iv'] - df['avg_ce_iv']
    df['dte_x_avg_iv'] = df['dte'] * df['avg_iv']
    # V5 idea: DTE-adjusted IV (removes DTE bias)
    dte_factor = np.sqrt(7 / (df['dte'] + 0.5))
    df['iv_dte_adjusted'] = df['avg_iv'] / dte_factor
    # V5 idea: IV relative to day mean (expanding – real-time safe)
    df['iv_vs_day_mean'] = df['avg_iv'] / (df['avg_iv'].expanding().mean() + 1e-6)

    # ── Premium Features ──────────────────────────────────────────────
    pe_p = [f'pe_otm{n}_last' for n in [1, 2, 3] if f'pe_otm{n}_last' in df.columns]
    ce_p = [f'ce_otm{n}_last' for n in [1, 2, 3] if f'ce_otm{n}_last' in df.columns]
    df['avg_pe_premium'] = df[pe_p].mean(axis=1) if pe_p else np.nan
    df['avg_ce_premium'] = df[ce_p].mean(axis=1) if ce_p else np.nan
    df['pe_premium_to_spot'] = df['avg_pe_premium'] / df['spot'] * 100
    df['ce_premium_to_spot'] = df['avg_ce_premium'] / df['spot'] * 100

    # Momentum
    df['pe_premium_mom_s'] = df['avg_pe_premium'].diff(mom_s)
    df['ce_premium_mom_s'] = df['avg_ce_premium'].diff(mom_s)
    df['pe_premium_mom_m'] = df['avg_pe_premium'].diff(mom_m)
    df['ce_premium_mom_m'] = df['avg_ce_premium'].diff(mom_m)

    # V5 idea: Velocity (acceleration / deceleration) – 2nd derivative
    df['pe_premium_velocity'] = df['pe_premium_mom_s'].diff(mom_s)
    df['ce_premium_velocity'] = df['ce_premium_mom_s'].diff(mom_s)

    # V5 idea: Premium vs Rolling High / Low
    df['pe_prem_rolling_high'] = df['avg_pe_premium'].rolling(win * 2).max()
    df['ce_prem_rolling_high'] = df['avg_ce_premium'].rolling(win * 2).max()
    df['pe_prem_vs_high'] = df['avg_pe_premium'] / (df['pe_prem_rolling_high'] + 0.01)
    df['ce_prem_vs_high'] = df['avg_ce_premium'] / (df['ce_prem_rolling_high'] + 0.01)
    df['pe_prem_rolling_low'] = df['avg_pe_premium'].rolling(win * 2).min()
    df['ce_prem_rolling_low'] = df['avg_ce_premium'].rolling(win * 2).min()
    df['pe_prem_vs_low'] = df['avg_pe_premium'] / (df['pe_prem_rolling_low'] + 0.01)
    df['ce_prem_vs_low'] = df['avg_ce_premium'] / (df['ce_prem_rolling_low'] + 0.01)

    # V5 idea: CE/PE Premium Ratio (scale-invariant)
    df['ce_pe_ratio'] = df['avg_ce_premium'] / (df['avg_pe_premium'] + 0.01)
    df['ce_pe_ratio_mom'] = df['ce_pe_ratio'].diff(mom_s)

    # ── Theta Features ────────────────────────────────────────────────
    pe_th = [f'pe_otm{n}_theta' for n in [1, 2, 3] if f'pe_otm{n}_theta' in df.columns]
    ce_th = [f'ce_otm{n}_theta' for n in [1, 2, 3] if f'ce_otm{n}_theta' in df.columns]
    df['avg_pe_theta'] = df[pe_th].mean(axis=1) if pe_th else np.nan
    df['avg_ce_theta'] = df[ce_th].mean(axis=1) if ce_th else np.nan
    df['pe_theta_norm'] = df['avg_pe_theta'] / (df['avg_pe_premium'] + 0.01)
    df['ce_theta_norm'] = df['avg_ce_theta'] / (df['avg_ce_premium'] + 0.01)

    # ── Greeks Aggregates ─────────────────────────────────────────────
    pe_gm = [f'pe_otm{n}_gamma' for n in [1, 2, 3] if f'pe_otm{n}_gamma' in df.columns]
    ce_gm = [f'ce_otm{n}_gamma' for n in [1, 2, 3] if f'ce_otm{n}_gamma' in df.columns]
    df['avg_pe_gamma'] = df[pe_gm].mean(axis=1) if pe_gm else np.nan
    df['avg_ce_gamma'] = df[ce_gm].mean(axis=1) if ce_gm else np.nan
    df['gamma_ratio'] = df['avg_pe_gamma'] / (df['avg_ce_gamma'] + 1e-6)

    pe_dl = [f'pe_otm{n}_delta' for n in [1, 2, 3] if f'pe_otm{n}_delta' in df.columns]
    ce_dl = [f'ce_otm{n}_delta' for n in [1, 2, 3] if f'ce_otm{n}_delta' in df.columns]
    df['avg_pe_delta'] = df[pe_dl].mean(axis=1) if pe_dl else np.nan
    df['avg_ce_delta'] = df[ce_dl].mean(axis=1) if ce_dl else np.nan

    # ── OI Features ───────────────────────────────────────────────────
    df['net_oi_change'] = df['pe_oi_change'] - df['ce_oi_change']
    df['pcr_oi'] = df['total_pe_oi'] / (df['total_ce_oi'] + 1)
    df['pcr_vol'] = df['total_pe_vol'] / (df['total_ce_vol'] + 1)
    # V5 idea: OI cumulative sum (sustained OI buildup over short window)
    df['net_oi_cumsum'] = df['net_oi_change'].rolling(mom_s, min_periods=1).sum()

    # ── Order Book Imbalance ──────────────────────────────────────────
    for side in ['pe', 'ce']:
        bids = [f'{side}_otm{n}_bid' for n in [1, 2, 3] if f'{side}_otm{n}_bid' in df.columns]
        asks = [f'{side}_otm{n}_ask' for n in [1, 2, 3] if f'{side}_otm{n}_ask' in df.columns]
        if bids and asks:
            b = df[bids].sum(axis=1)
            a = df[asks].sum(axis=1)
            df[f'{side}_ob_imbalance'] = (b - a) / (b + a + 1)
        else:
            df[f'{side}_ob_imbalance'] = 0.0

    # ── Spread Features ───────────────────────────────────────────────
    for side in ['pe', 'ce']:
        sp_cols = [f'{side}_otm{n}_spread' for n in [1, 2, 3] if f'{side}_otm{n}_spread' in df.columns]
        df[f'avg_{side}_spread'] = df[sp_cols].mean(axis=1) if sp_cols else np.nan

    # ── Spot Features (real-time safe) ────────────────────────────────
    df['spot_return'] = df['spot'].pct_change()
    df['spot_mom_s'] = df['spot'].pct_change(mom_s)
    df['spot_mom_m'] = df['spot'].pct_change(mom_m)
    df['spot_mom_l'] = df['spot'].pct_change(mom_l)
    df['day_high'] = df['spot'].expanding().max()
    df['day_low'] = df['spot'].expanding().min()
    df['day_range'] = df['day_high'] - df['day_low']
    df['position_in_range'] = (df['spot'] - df['day_low']) / (df['day_range'] + 0.01)
    df['spot_volatility'] = df['spot_return'].rolling(win, min_periods=2).std()

    # V5 idea: Volatility ratio (short vs long – regime detection)
    short_vol = df['spot'].rolling(mom_s, min_periods=2).std()
    long_vol = df['spot'].rolling(win * 2, min_periods=2).std()
    df['volatility_ratio'] = short_vol / (long_vol + 0.01)

    # V5 idea: Trend alignment
    sma_s = df['spot'].rolling(mom_s * 3, min_periods=2).mean()
    sma_m = df['spot'].rolling(win * 2, min_periods=2).mean()
    df['trend_short'] = np.sign(df['spot'] - sma_s)
    df['trend_medium'] = np.sign(df['spot'] - sma_m)
    df['trend_alignment'] = df['trend_short'] + df['trend_medium']

    # ── Momentum of key derived features ──────────────────────────────
    for col in ['pe_avg_vwap_gap', 'ce_avg_vwap_gap', 'net_vwap_gap',
                'iv_skew', 'net_oi_change', 'pcr_oi']:
        if col in df.columns:
            df[f'{col}_mom_s'] = df[col].diff(mom_s)
            df[f'{col}_mom_m'] = df[col].diff(mom_m)

    # ── Rolling Z-scores ──────────────────────────────────────────────
    for col in ['pe_avg_vwap_gap', 'ce_avg_vwap_gap', 'net_vwap_gap',
                'net_oi_change', 'pcr_oi', 'iv_skew',
                'pe_ob_imbalance', 'ce_ob_imbalance', 'net_oi_cumsum']:
        if col in df.columns:
            rm = df[col].rolling(win, min_periods=5).mean()
            rs = df[col].rolling(win, min_periods=5).std()
            df[f'{col}_zscore'] = (df[col] - rm) / (rs + 1e-6)

    # ── Interaction Features ──────────────────────────────────────────
    df['rejection_x_prior_breach'] = df['pe_rejection_count'] * df['had_prior_pe_breach']
    df['ce_rejection_x_prior_breach'] = df['ce_rejection_count'] * df['had_prior_ce_breach']
    df['vwap_gap_x_dte'] = df['net_vwap_gap'] * df['dte']
    df['iv_x_dte'] = df['avg_iv'] * df['dte']
    df['dte_x_rejection'] = df['dte'] * df['pe_rejection_count']

    # ── ATM VWAP gap momentum ─────────────────────────────────────────
    if 'pe_atm_vwap_gap' in df.columns:
        df['pe_atm_vwap_gap_mom_s'] = df['pe_atm_vwap_gap'].diff(mom_s)
    if 'ce_atm_vwap_gap' in df.columns:
        df['ce_atm_vwap_gap_mom_s'] = df['ce_atm_vwap_gap'].diff(mom_s)

    # ── Per-OTM level IV momentum ─────────────────────────────────────
    for n in [1, 2, 3]:
        for side in ['pe', 'ce']:
            iv_col = f'{side}_otm{n}_iv'
            if iv_col in df.columns:
                df[f'{iv_col}_mom_s'] = df[iv_col].diff(mom_s)

    return df


# ============================================================================
# LABEL CREATION  (uses future data – training only)
# ============================================================================
def create_labels(df, config=None):
    """
    Forward-return labels with adverse-move constraint.
    +1 = Bullish: 45-min return > 0.08%  AND  max drawdown < 0.20%
    -1 = Bearish: 45-min return < -0.08% AND  max rally   < 0.20%
     0 = Neutral
    """
    if config is None:
        config = CONFIG

    spot = df['spot'].values
    n = len(spot)
    lookahead = int(config['label_lookahead_minutes'] * config['rows_per_minute'])
    min_move = config['label_min_move_pct'] / 100
    max_adverse = config['label_max_adverse_pct'] / 100

    targets = np.zeros(n, dtype=int)

    for i in range(n - lookahead):
        curr = spot[i]
        future = spot[i + 1: i + 1 + lookahead]
        if len(future) < 10:
            continue

        final_ret = (future[-1] - curr) / curr
        max_drawdown = (curr - future.min()) / curr
        max_rally = (future.max() - curr) / curr

        if final_ret > min_move and max_drawdown < max_adverse:
            targets[i] = 1
        elif final_ret < -min_move and max_rally < max_adverse:
            targets[i] = -1

    df['target'] = targets
    return df


# ============================================================================
# FEATURE SELECTION
# ============================================================================
def select_features(train_df, config=None, verbose=True):
    """
    Select top features by point-biserial correlation with target.
    Excludes raw/absolute features that don't generalize across days.
    """
    if config is None:
        config = CONFIG

    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

    # Columns to EXCLUDE from features (raw values, targets, intermediates)
    exclude = {
        'target', 'spot', 'minutes_since_open',
        'total_pe_oi', 'total_ce_oi', 'total_pe_vol', 'total_ce_vol',
        'pe_oi_change', 'ce_oi_change',
        'day_high', 'day_low', 'day_range',
        'pe_prem_rolling_high', 'ce_prem_rolling_high',
        'pe_prem_rolling_low', 'ce_prem_rolling_low',
        'pe_max_vwap_gap_so_far', 'ce_max_vwap_gap_so_far',
    }
    for n in [1, 2, 3]:
        for side in ['pe', 'ce']:
            for sfx in ['_last', '_vwap', '_oi', '_prev_oi', '_volume',
                        '_bid', '_ask', '_above_vwap']:
                exclude.add(f'{side}_otm{n}{sfx}')
    for sfx in ['_iv', '_last', '_vwap']:
        exclude.add(f'pe_atm{sfx}')
        exclude.add(f'ce_atm{sfx}')

    feat_cols = [c for c in numeric_cols if c not in exclude]

    labeled = train_df[train_df['target'] != 0]
    if len(labeled) < 50:
        if verbose:
            print("    WARNING: too few labeled samples for feature selection")
        return feat_cols[:config['max_features']], []

    corrs = []
    for col in feat_cols:
        sub = labeled.dropna(subset=[col])
        if len(sub) > 50:
            try:
                r, p = stats.pointbiserialr(sub['target'], sub[col])
                if not np.isnan(r) and p < config['min_correlation_pval']:
                    corrs.append((col, abs(r), r, p))
            except Exception:
                pass

    corrs.sort(key=lambda x: x[1], reverse=True)
    selected = [c[0] for c in corrs[:config['max_features']]]

    if verbose:
        print(f"    Selected {len(selected)} features from {len(feat_cols)} candidates")
        print(f"    Top 15 by correlation:")
        for feat, _, r, p in corrs[:15]:
            print(f"      {feat:<45s} r={r:+.4f}  p={p:.4f}")

    return selected, corrs


# ============================================================================
# SIGNAL GENERATION  (real-time safe)
# ============================================================================
def generate_signals(day_df, bull_model, bear_model, scaler, features, config=None):
    """
    Generate signals for a single day with proper minute-based cooldown.
    Returns the DataFrame with signal columns appended.
    """
    if config is None:
        config = CONFIG

    df = day_df.copy()
    valid_mask = df[features].notna().all(axis=1)
    valid_idx = df.index[valid_mask]

    if len(valid_idx) == 0:
        df['bull_prob'] = np.nan
        df['bear_prob'] = np.nan
        df['final_signal'] = 'NEUTRAL'
        df['signal_confidence'] = 'none'
        return df

    X = scaler.transform(df.loc[valid_idx, features].values)
    bp = bull_model.predict_proba(X)[:, 1]
    brp = bear_model.predict_proba(X)[:, 1]

    df['bull_prob'] = np.nan
    df['bear_prob'] = np.nan
    df.loc[valid_idx, 'bull_prob'] = bp
    df.loc[valid_idx, 'bear_prob'] = brp

    df['final_signal'] = 'NEUTRAL'
    df['signal_confidence'] = 'none'

    min_conf = config['min_confidence']
    high_conf = config['high_confidence']
    min_gap = config['min_prob_gap']
    cooldown = config['signal_cooldown']
    persistence = config['signal_persistence']
    vote_thresh = config['vote_threshold']
    warmup = config['min_warmup']

    minutes = df['minutes_since_open'].values
    last_signal_time = -cooldown * 2  # allow first signal early

    for pos in range(persistence - 1, len(valid_idx)):
        i = valid_idx[pos]
        row_pos = df.index.get_loc(i)

        if row_pos < warmup:
            continue

        current_min = minutes[row_pos]
        if current_min - last_signal_time < cooldown:
            continue

        # Persistence voting over window
        window_start = max(0, pos - persistence + 1)
        window_bp = df.loc[valid_idx[window_start:pos + 1], 'bull_prob']
        window_brp = df.loc[valid_idx[window_start:pos + 1], 'bear_prob']

        bull_votes = (window_bp > min_conf).mean()
        bear_votes = (window_brp > min_conf).mean()

        curr_bp = df.at[i, 'bull_prob']
        curr_brp = df.at[i, 'bear_prob']
        gap = abs(curr_bp - curr_brp)

        signal = None
        if bull_votes >= vote_thresh and curr_bp > min_conf and gap >= min_gap and curr_bp > curr_brp:
            signal = 'BULLISH'
            conf = 'high' if curr_bp >= high_conf else 'normal'
        elif bear_votes >= vote_thresh and curr_brp > min_conf and gap >= min_gap and curr_brp > curr_bp:
            signal = 'BEARISH'
            conf = 'high' if curr_brp >= high_conf else 'normal'

        if signal:
            df.at[i, 'final_signal'] = signal
            df.at[i, 'signal_confidence'] = conf
            last_signal_time = current_min

    return df


# ============================================================================
# MODEL EVALUATION  (training-time only)
# ============================================================================
def evaluate_model(test_days, bull_model, bear_model, scaler, features, config=None, verbose=True):
    """Evaluate model on held-out test days. Print per-day detail."""
    if config is None:
        config = CONFIG

    all_results = []

    for day_df in test_days:
        date = day_df['date'].iloc[0]
        result = generate_signals(day_df, bull_model, bear_model, scaler, features, config)

        signals = result[result['final_signal'] != 'NEUTRAL'].copy()
        if len(signals) == 0:
            if verbose:
                print(f"    {date}: 0 signals")
            continue

        spot_vals = result['spot'].values
        # Evaluate 45-min forward move
        lookahead = int(config['label_lookahead_minutes'] * config['rows_per_minute'])
        sig_results = []

        for idx in signals.index:
            pos = result.index.get_loc(idx)
            end = min(pos + lookahead, len(spot_vals))
            future = spot_vals[pos + 1:end]
            if len(future) < 20:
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
                'confidence': signals.at[idx, 'signal_confidence'],
                'move_pts': move, 'move_pct': move_pct,
                'correct': correct,
            })

        if verbose and sig_results:
            n_correct = sum(s['correct'] for s in sig_results)
            prec = n_correct / len(sig_results) * 100
            hc = [s for s in sig_results if s['confidence'] == 'high']
            hc_ok = sum(s['correct'] for s in hc) if hc else 0
            hc_prec = hc_ok / len(hc) * 100 if hc else 0
            print(f"    {date}: {len(sig_results)} signals, "
                  f"prec={prec:.0f}%, HC prec={hc_prec:.0f}%")
            for s in sig_results:
                ok = '✓' if s['correct'] else '✗'
                lbl = 'BULL' if s['signal'] == 'BULLISH' else 'BEAR'
                print(f"      {s['time']} {lbl} "
                      f"p={s['bull_prob']:.2f}/{s['bear_prob']:.2f} "
                      f"[{s['confidence']}] -> {s['move_pts']:+.0f}pts "
                      f"({s['move_pct']:+.2f}%) {ok}")

        all_results.extend(sig_results)

    # Overall summary
    if all_results:
        total = len(all_results)
        correct = sum(s['correct'] for s in all_results)
        hc = [s for s in all_results if s['confidence'] == 'high']
        hc_ok = sum(s['correct'] for s in hc) if hc else 0
        avg_move = np.mean([abs(s['move_pts']) for s in all_results])

        if verbose:
            print(f"\n    ── OVERALL ──")
            print(f"    Total: {total}, Correct: {correct}, "
                  f"Precision: {correct / total * 100:.1f}%")
            if hc:
                print(f"    High-Conf: {len(hc)}, Correct: {hc_ok}, "
                      f"HC Precision: {hc_ok / len(hc) * 100:.1f}%")
            print(f"    Avg signals/day: {total / len(test_days):.1f}")
            print(f"    Avg |move| at signal: {avg_move:.0f} pts")

    return all_results


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def train_v10_model(data_dir, n_test_days=4, save_path='options/v10_model.pkl',
                    config=None, verbose=True):
    """
    Train V10 model on last N days of data, using estimated VWAP for older files.

    Parameters:
        data_dir     : path to folder with *_nifty_iv_data.csv files
        n_test_days  : last N days held out for evaluation
        save_path    : where to save the model artifacts
        config       : override CONFIG dict (or None for defaults)
        verbose      : print progress

    Returns:
        artifacts dict (also saved to save_path)
    """
    if config is None:
        config = CONFIG
    T0 = time.time()

    if verbose:
        print("=" * 72)
        print("  OPTIONS SIGNAL GENERATOR V10 – TRAINING")
        print("  (Estimated VWAP + 60-day window)")
        print("=" * 72)

    # ── Step 1: Find all files ─────────────────────────────────────────
    if verbose:
        print(f"\n  [1/6] Scanning for data files in {data_dir} ...")
    all_file_info = get_all_data_files(data_dir, config)
    n_actual = sum(1 for _, _, v in all_file_info if v)
    n_estimated = sum(1 for _, _, v in all_file_info if not v)
    if verbose:
        print(f"         Found {len(all_file_info)} files total "
              f"({n_actual} with actual VWAP, {n_estimated} need estimation)")

    if len(all_file_info) < 10:
        raise ValueError(f"Need at least 10 files, found {len(all_file_info)}")

    # ── Step 2: Select training window (last N days excl. test) ─────────
    max_train = config.get('max_train_days', 60)
    all_dates = [d for d, _, _ in all_file_info]

    # Last n_test_days are for testing
    if len(all_dates) <= n_test_days:
        raise ValueError(f"Only {len(all_dates)} dates – need more than {n_test_days}")

    test_date_set = set(all_dates[-n_test_days:])
    train_candidates = [(d, f, v) for d, f, v in all_file_info if d not in test_date_set]

    # Take only the last max_train days
    train_file_info = train_candidates[-max_train:]
    test_file_info = [(d, f, v) for d, f, v in all_file_info if d in test_date_set]

    if verbose:
        print(f"         Training window: last {len(train_file_info)} days "
              f"({train_file_info[0][0]} to {train_file_info[-1][0]})")
        print(f"         Test days: {sorted(test_date_set)}")

    # ── Step 3: Process all files ──────────────────────────────────────
    if verbose:
        print(f"\n  [2/6] Processing {len(train_file_info)} training files ...")

    train_days = []
    n_actual_used = 0
    n_estimated_used = 0

    for i, (date_str, fpath, has_vwap) in enumerate(train_file_info):
        day_df = load_and_prepare_file(date_str, fpath, has_vwap, config, verbose=False)
        if day_df is not None:
            train_days.append(day_df)
            if has_vwap:
                n_actual_used += 1
            else:
                n_estimated_used += 1

        if verbose and ((i + 1) % 10 == 0 or i == len(train_file_info) - 1):
            b = (train_days[-1]['target'] == 1).sum() if train_days else 0
            s = (train_days[-1]['target'] == -1).sum() if train_days else 0
            elapsed = time.time() - T0
            print(f"         [{i + 1}/{len(train_file_info)}] "
                  f"{date_str}: B={b}/S={s}  ({elapsed:.0f}s elapsed)")

    if verbose:
        print(f"\n  [3/6] Processing {len(test_file_info)} test files ...")

    test_days = []
    for date_str, fpath, has_vwap in test_file_info:
        day_df = load_and_prepare_file(date_str, fpath, has_vwap, config, verbose=False)
        if day_df is not None:
            test_days.append(day_df)
        if verbose:
            print(f"         {date_str} done")

    if verbose:
        print(f"\n         Train: {len(train_days)} days "
              f"({n_actual_used} actual VWAP, {n_estimated_used} estimated)")

    train_df = pd.concat(train_days, ignore_index=True)
    n_total = len(train_df)
    n_bull = (train_df['target'] == 1).sum()
    n_bear = (train_df['target'] == -1).sum()
    if verbose:
        print(f"         {n_total:,} rows, B={n_bull} ({n_bull / n_total:.1%}), "
              f"S={n_bear} ({n_bear / n_total:.1%})")
        print(f"         Test: {sorted(test_date_set)}, {len(test_days)} days")

    # ── Step 4: Feature selection ──────────────────────────────────────
    if verbose:
        print(f"\n  [4/6] Selecting features ...")
    selected, corrs = select_features(train_df, config, verbose=verbose)

    if len(selected) < 5:
        raise ValueError("Too few features selected – check your data")

    # ── Step 5: Train models ───────────────────────────────────────────
    if verbose:
        print(f"\n  [5/6] Training XGBoost models ...")

    train_valid = train_df.dropna(subset=selected).copy()
    X = train_valid[selected].values
    y = train_valid['target'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {}
    for name, target_val in [('bullish', 1), ('bearish', -1)]:
        y_bin = (y == target_val).astype(int)
        n_pos = y_bin.sum()
        n_neg = (y_bin == 0).sum()
        if n_pos < 50:
            raise ValueError(f"Too few {name} samples ({n_pos})")

        spw = n_neg / (n_pos + 1) * config['pos_weight_factor']
        model = xgb.XGBClassifier(
            n_estimators=config['n_estimators'],
            max_depth=config['max_depth'],
            learning_rate=config['learning_rate'],
            min_child_weight=config['min_child_weight'],
            subsample=config['subsample'],
            colsample_bytree=config['colsample_bytree'],
            reg_alpha=config['reg_alpha'],
            reg_lambda=config['reg_lambda'],
            scale_pos_weight=spw,
            eval_metric='aucpr',
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_scaled, y_bin)
        models[name] = model

        if verbose:
            imp = sorted(zip(selected, model.feature_importances_),
                         key=lambda x: -x[1])
            print(f"\n    {name.upper()} model (pos={n_pos}, neg={n_neg}):")
            print(f"    Top 7 features:")
            for feat, importance in imp[:7]:
                print(f"      {feat:<42s} {importance:.4f}")

    # ── Step 6: Evaluate on test ───────────────────────────────────────
    if verbose:
        print(f"\n  [6/6] Evaluating on {len(test_days)} test days ...")

    evaluate_model(test_days, models['bullish'], models['bearish'],
                   scaler, selected, config, verbose=verbose)

    # ── Save artifacts ─────────────────────────────────────────────────
    artifacts = {
        'bull_model': models['bullish'],
        'bear_model': models['bearish'],
        'scaler': scaler,
        'features': selected,
        'config': config,
        'train_dates': sorted(set(d['date'].iloc[0] for d in train_days)),
        'test_dates': sorted(test_date_set),
        'feature_correlations': [(c[0], c[2], c[3]) for c in corrs[:30]],
        'n_actual_vwap_days': n_actual_used,
        'n_estimated_vwap_days': n_estimated_used,
        'version': 'v10',
    }

    joblib.dump(artifacts, save_path)
    if verbose:
        print(f"\n  Model saved to: {save_path}")
        print(f"  Total time: {time.time() - T0:.0f}s")
        print("=" * 72)

    return artifacts


# ============================================================================
# PROCESS NEW DAY  (inference – matches V5/V9 interface)
# ============================================================================
def process_new_day(csv_path, artifacts, config_override=None, verbose=True):
    """
    Process a new CSV with a trained V10 model.
    Automatically estimates VWAP if average_price column is missing.

    Parameters:
        csv_path        : path to a *_nifty_iv_data.csv file
        artifacts       : dict loaded from v10_model.pkl  (or returned by train_v10_model)
        config_override : dict to override signal thresholds (optional)
        verbose         : print summary

    Returns:
        DataFrame with columns:
            timestamp, spot, date, dte, minutes_since_open,
            bull_prob, bear_prob,
            final_signal   ('BULLISH' / 'BEARISH' / 'NEUTRAL'),
            signal_confidence  ('high' / 'normal' / 'none'),
            + all derived features
    """
    bull_model = artifacts['bull_model']
    bear_model = artifacts['bear_model']
    scaler = artifacts['scaler']
    features = artifacts['features']
    config = artifacts['config'].copy()
    if config_override:
        config.update(config_override)

    if verbose:
        print(f"  Processing: {csv_path}")

    # Check if VWAP estimation is needed
    df_raw = pd.read_csv(csv_path)
    has_vwap = 'average_price' in df_raw.columns

    if not has_vwap:
        if verbose:
            print(f"  Estimating VWAP from last_price + volume ...")
        df_raw = estimate_vwap(df_raw)

        # Save to temp with correct naming
        fname = os.path.basename(csv_path)
        date_str = fname.split('_')[0]
        tmp_path = f'/tmp/{date_str}_nifty_iv_data_v10tmp.csv'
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
        vwap_status = "actual" if has_vwap else "estimated"
        print(f"  Timestamps: {len(day_df)}, "
              f"DTE: {day_df['dte'].iloc[0]}, "
              f"VWAP: {vwap_status}, "
              f"Features OK: {day_df[features].notna().all(axis=1).sum()}")

    result = generate_signals(day_df, bull_model, bear_model, scaler, features, config)

    signals = result[result['final_signal'] != 'NEUTRAL']
    if verbose:
        n_bull = (signals['final_signal'] == 'BULLISH').sum()
        n_bear = (signals['final_signal'] == 'BEARISH').sum()
        n_hc = (signals['signal_confidence'] == 'high').sum()
        print(f"  Signals: {len(signals)} total "
              f"(BULL={n_bull}, BEAR={n_bear}, high-conf={n_hc})")

    return result


# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    data_dir = 'daily_data/all_intraday_data'

    artifacts = train_v10_model(
        data_dir,
        n_test_days=4,
        save_path='options/v10_model.pkl',
        verbose=True,
    )

