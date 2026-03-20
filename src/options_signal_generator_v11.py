"""
OPTIONS SIGNAL GENERATOR V11 — MULTICLASS + FULL-CHAIN + WALK-FORWARD
===============================================================================
Key improvements over V10:
 1. Single 3-class XGBoost (bear/neutral/bull) replaces two binary classifiers
 2. Label fix: simple forward return at 15-min horizon (no path constraint)
 3. Feature selection: mutual information replaces point-biserial correlation
 4. Full-chain features: GEX, net delta, COG, max pain, total theta/vega
 5. Synthetic future and put-call parity divergence features
 6. Delta-adjusted premium residuals (stickiness signals)
 7. ATM-specific IV skew and IV term structure
 8. Spread volatility features
 9. Softer persistence voting (mean probability over window)
10. Confluence scoring for signal reliability assessment
11. Walk-forward validation (opt-in) for regime stability testing
12. Early-session label filtering (first 30 mins excluded)

Inherited from V10 (preserved exactly):
- VWAP estimation from last_price + incremental volume
- VWAP concordance features (multi-strike PE/CE rejection pattern)
- Premium velocity (acceleration/deceleration)
- DTE-adjusted IV for cross-expiry generalisation
- Proper minute-based signal cooldown (not row-based)
- All features strictly real-time safe (no future data leakage)
- 1-minute resampling via convert_to_1min_data()
- Order book imbalance features

Usage:
    # Train & save
    from options_signal_generator_v11 import train_v11_model
    train_v11_model('/path/to/data', verbose=True)

    # Load & test new data
    import joblib
    from options_signal_generator_v11 import process_new_day
    artifacts = joblib.load('options/v11_model.pkl')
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
    'momentum_short': 5,       # ~5 min
    'momentum_medium': 15,     # ~15 min
    'momentum_long': 30,       # ~30 min
    'rolling_window': 20,      # ~20 min
    'rows_per_minute': 1,      # 1-min bars after resampling

    # Label creation (forward-return based)
    'label_lookahead_minutes': 15,      # microstructure lead time (was 45 in V10)
    'label_min_move_pct': 0.08,         # 0.08% minimum directional move (~20 pts)
    'label_early_session_skip': 30,     # skip labels in first 30 mins

    # VWAP
    'force_estimated_vwap': False,      # when True, always estimate even if actual exists

    # XGBoost training
    'n_estimators': 300,
    'max_depth': 5,
    'learning_rate': 0.05,
    'min_child_weight': 25,
    'subsample': 0.8,
    'colsample_bytree': 0.7,
    'reg_alpha': 0.3,
    'reg_lambda': 1.5,

    # Feature selection
    'max_features': 50,
    'feature_selection_method': 'mutual_info',

    # Model
    'model_type': 'multiclass',

    # Signal generation
    'min_confidence': 0.55,
    'high_confidence': 0.68,
    'min_prob_gap': 0.12,
    'signal_cooldown': 45,      # actual minutes (not rows!)
    'signal_persistence': 5,    # consecutive agreeing periods
    'vote_threshold': 0.80,     # kept for reference; unused when use_mean_voting=True
    'min_warmup': 40,           # minimum rows before generating signals
    'use_mean_voting': True,    # softer persistence voting
    'min_confluence': 2,        # minimum confluence score to emit signal

    # Validation
    'run_walk_forward': False,  # opt-in walk-forward validation
    'walk_forward_min_train': 20,
    'walk_forward_step': 5,

    # Training data
    'max_train_days': 60,
    'min_date': '20260122',     # discard data before this date
    'exclude_dates': {'20260201'},
}

# Label mapping: target {-1, 0, 1} → XGBoost class {0, 1, 2}
_LABEL_MAP = {-1: 0, 0: 1, 1: 2}
_LABEL_MAP_INV = {0: -1, 1: 0, 2: 1}


# ============================================================================
# VWAP ESTIMATION  (unchanged from V10)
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
# DATA PROCESSING
# ============================================================================
def get_all_data_files(data_dir, config=None):
    """
    Find all CSV data files, categorized by VWAP availability.
    Filters by min_date from config.

    Returns:
        list of (date_str, filepath, has_actual_vwap) tuples, sorted by date.
    """
    if config is None:
        config = CONFIG
    exclude = config.get('exclude_dates', set())
    min_date = config.get('min_date', '00000000')

    files = sorted(glob(os.path.join(data_dir, '*_nifty_iv_data.csv')))
    result = []

    for f in files:
        fname = os.path.basename(f)
        date_str = fname.split('_')[0]

        if date_str in exclude:
            continue
        if date_str < min_date:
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
    Load a CSV file, optionally estimate VWAP, and return processed day DataFrame.
    Respects force_estimated_vwap config flag.
    """
    if config is None:
        config = CONFIG

    try:
        df_raw = pd.read_csv(csv_path)

        force_estimate = config.get('force_estimated_vwap', False)

        if force_estimate or not has_actual_vwap:
            if has_actual_vwap and force_estimate:
                df_raw = df_raw.drop(columns=['average_price'], errors='ignore')
            df_raw = estimate_vwap(df_raw)

        tmp_path = f'/tmp/{date_str}_nifty_iv_data_v11tmp.csv'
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
    """Resample to 1-minute bars (unchanged from V10)."""
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col])

    df["minute"] = df[time_col].dt.floor("T")

    return df.drop_duplicates(
        subset=["minute", "strike", "type", "expiry_date"],
        keep="last"
    ).drop(columns=["minute"])


def _compute_max_pain(all_ce, all_pe):
    """
    Max pain: the settlement price minimising total writer payout.
    Uses vectorised numpy for speed.  Returns np.nan on degenerate inputs.
    """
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
    """
    Load a raw CSV and extract per-timestamp features.
    Each output row = one 1-minute timestamp with aggregated option chain features.
    Includes full-chain aggregate features (GEX, net delta, COG, max pain, etc.).
    """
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

        # ── Full-chain aggregates (Set A) ──────────────────────────────
        all_pe = ts_data[ts_data['type'] == 'PE']
        all_ce = ts_data[ts_data['type'] == 'CE']

        # A1. Net Gamma Exposure (GEX)
        ce_gamma = all_ce['gamma'].fillna(0).values
        ce_oi_vals = all_ce['oi'].fillna(0).values
        pe_gamma = all_pe['gamma'].fillna(0).values
        pe_oi_vals = all_pe['oi'].fillna(0).values

        ce_gex = (ce_gamma * ce_oi_vals).sum()
        pe_gex = (pe_gamma * pe_oi_vals).sum()
        row['net_gex'] = ce_gex - pe_gex

        # A2. True net delta (all strikes, OI-weighted)
        ce_delta = all_ce['delta'].fillna(0).values
        pe_delta = all_pe['delta'].fillna(0).values
        row['net_delta'] = (ce_delta * ce_oi_vals).sum() + (pe_delta * pe_oi_vals).sum()

        # A3. OI centre of gravity (COG) per side
        pe_oi_sum = pe_oi_vals.sum()
        ce_oi_sum = ce_oi_vals.sum()
        row['pe_cog'] = (
            (all_pe['strike'].values * pe_oi_vals).sum() / (pe_oi_sum + 1e-6)
        )
        row['ce_cog'] = (
            (all_ce['strike'].values * ce_oi_vals).sum() / (ce_oi_sum + 1e-6)
        )
        row['cog_spread'] = row['pe_cog'] - row['ce_cog']

        # A4. Max pain
        row['max_pain'] = _compute_max_pain(all_ce, all_pe)
        row['spot_vs_maxpain'] = spot - row['max_pain'] if not np.isnan(row['max_pain']) else np.nan

        # A5. Total theta and vega (full chain)
        ce_theta = all_ce['theta'].fillna(0).abs().values
        pe_theta = all_pe['theta'].fillna(0).abs().values
        ce_vega = all_ce['vega'].fillna(0).values
        pe_vega = all_pe['vega'].fillna(0).values
        row['total_theta'] = (ce_theta * ce_oi_vals).sum() + (pe_theta * pe_oi_vals).sum()
        row['total_vega'] = (ce_vega * ce_oi_vals).sum() + (pe_vega * pe_oi_vals).sum()

        # ── Aggregate OI / Volume ──────────────────────────────────────
        row['total_pe_oi'] = all_pe['oi'].sum()
        row['total_ce_oi'] = all_ce['oi'].sum()
        row['total_pe_vol'] = all_pe['volume'].sum()
        row['total_ce_vol'] = all_ce['volume'].sum()
        row['pe_oi_change'] = (all_pe['oi'] - all_pe['previous_oi']).sum()
        row['ce_oi_change'] = (all_ce['oi'] - all_ce['previous_oi']).sum()

        # ── OTM levels 1, 2, 3 for PE and CE ──────────────────────────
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

        # ── ATM features ──────────────────────────────────────────────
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
# DERIVED FEATURES  (all real-time safe — no future data)
# ============================================================================
def add_derived_features(df, config=None):
    """Add all derived features. Every feature uses only past/current data."""
    if config is None:
        config = CONFIG
    mom_s = config['momentum_short']
    mom_m = config['momentum_medium']
    mom_l = config['momentum_long']
    win = config['rolling_window']
    zscore_mp = min(win, 15)  # Bug 5 fix: more reliable early-session z-scores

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
    dte_factor = np.sqrt(7 / (df['dte'] + 0.5))
    df['iv_dte_adjusted'] = df['avg_iv'] / dte_factor
    df['iv_vs_day_mean'] = df['avg_iv'] / (df['avg_iv'].expanding().mean() + 1e-6)

    # ── Premium Features ──────────────────────────────────────────────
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

    short_vol = df['spot'].rolling(mom_s, min_periods=2).std()
    long_vol = df['spot'].rolling(win * 2, min_periods=2).std()
    df['volatility_ratio'] = short_vol / (long_vol + 0.01)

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

    # ── Rolling Z-scores (Bug 5 fix: min_periods raised) ─────────────
    for col in ['pe_avg_vwap_gap', 'ce_avg_vwap_gap', 'net_vwap_gap',
                'net_oi_change', 'pcr_oi', 'iv_skew',
                'pe_ob_imbalance', 'ce_ob_imbalance', 'net_oi_cumsum']:
        if col in df.columns:
            rm = df[col].rolling(win, min_periods=zscore_mp).mean()
            rs = df[col].rolling(win, min_periods=zscore_mp).std()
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

    # ================================================================
    # NEW FEATURE SETS B–F
    # ================================================================

    # ── Set B: Synthetic future and put-call parity divergence ────────
    if 'ce_atm_last' in df.columns and 'pe_atm_last' in df.columns:
        df['synthetic_future'] = df['spot'] + df['ce_atm_last'] - df['pe_atm_last']
        df['synth_spot_spread'] = df['synthetic_future'] - df['spot']
        df['synth_spread_mom_s'] = df['synth_spot_spread'].diff(mom_s)
        df['synth_spread_mom_m'] = df['synth_spot_spread'].diff(mom_m)

        roll_m = df['synth_spot_spread'].rolling(30, min_periods=10).mean()
        roll_s = df['synth_spot_spread'].rolling(30, min_periods=10).std()
        df['synth_spread_zscore'] = (df['synth_spot_spread'] - roll_m) / (roll_s + 1e-6)

    # ── Set C: Delta-adjusted premium residuals (stickiness) ─────────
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
                df[f'{side}_otm{n}_residual_cumsum'] = (
                    residual.rolling(10, min_periods=3).sum()
                )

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

    # ── Set D: ATM-specific IV skew ──────────────────────────────────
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

    # ── Set E: Spread volatility ─────────────────────────────────────
    for side in ['pe', 'ce']:
        spread_col = f'avg_{side}_spread'
        if spread_col in df.columns:
            df[f'{side}_spread_vol_15'] = df[spread_col].rolling(15, min_periods=5).std()
            df[f'{side}_spread_vol_30'] = df[spread_col].rolling(30, min_periods=10).std()
            df[f'{side}_spread_normalised'] = (
                df[spread_col] / (df[f'{side}_spread_vol_30'] + 1e-6)
            )

    # ── Set F: Full-chain derived signals (z-scores, momentum) ───────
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

    # GEX regime flag
    if 'net_gex' in df.columns:
        gex_sign = np.sign(df['net_gex'])
        df['gex_sign_change'] = (gex_sign != gex_sign.shift(1)).astype(int)
        df['gex_regime'] = gex_sign

    # Full-chain theta/vega ratio
    if 'total_theta' in df.columns and 'total_vega' in df.columns:
        df['theta_vega_ratio'] = df['total_theta'] / (df['total_vega'] + 1e-6)
        df['theta_vega_ratio_vol_30'] = df['theta_vega_ratio'].rolling(30).std()

    return df


# ============================================================================
# LABEL CREATION  (uses future data — training only)
# ============================================================================
def create_labels(df, config=None):
    """
    Forward-return labels at a fixed horizon.  No path constraint.
    +1 = Bullish:  15-min return > +0.08%
    -1 = Bearish:  15-min return < -0.08%
     0 = Neutral:  move too small, or early-session row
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

    for i in range(n - lookahead):
        if mins_open[i] < early_skip:
            continue

        final_ret = (spot[i + lookahead] - spot[i]) / spot[i]

        if final_ret > min_move:
            targets[i] = 1
        elif final_ret < -min_move:
            targets[i] = -1

    df['target'] = targets
    return df


# ============================================================================
# FEATURE SELECTION
# ============================================================================
def select_features(train_df, config=None, verbose=True):
    """
    Select top features by mutual information with the 3-class target.
    Excludes raw/absolute features that don't generalise across days.
    """
    if config is None:
        config = CONFIG

    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()

    exclude = {
        'target', 'spot', 'minutes_since_open',
        'total_pe_oi', 'total_ce_oi', 'total_pe_vol', 'total_ce_vol',
        'pe_oi_change', 'ce_oi_change',
        'day_high', 'day_low', 'day_range',
        'pe_prem_rolling_high', 'ce_prem_rolling_high',
        'pe_prem_rolling_low', 'ce_prem_rolling_low',
        'pe_max_vwap_gap_so_far', 'ce_max_vwap_gap_so_far',
        'pe_cog', 'ce_cog', 'max_pain', 'synthetic_future',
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

    labeled = train_df[train_df['target'] != 0].copy()
    if len(labeled) < 50:
        if verbose:
            print("    WARNING: too few labeled samples for feature selection")
        return feat_cols[:config['max_features']], []

    X_labeled = labeled[feat_cols].copy()
    valid_mask = X_labeled.notna().all(axis=1)
    X_labeled = X_labeled.loc[valid_mask]
    y_labeled = labeled.loc[valid_mask, 'target'].values

    y_mapped = np.vectorize(_LABEL_MAP.get)(y_labeled)

    X_filled = X_labeled.fillna(0).values

    mi_scores = mutual_info_classif(
        X_filled, y_mapped,
        discrete_features=False,
        random_state=42,
    )

    feature_scores = list(zip(feat_cols, mi_scores))
    feature_scores.sort(key=lambda x: -x[1])
    selected = [f[0] for f in feature_scores[:config['max_features']]]

    if verbose:
        print(f"    Selected {len(selected)} features from {len(feat_cols)} candidates")
        print(f"    Top 15 by mutual information:")
        for feat, mi in feature_scores[:15]:
            print(f"      {feat:<50s} MI={mi:.5f}")

    return selected, feature_scores


# ============================================================================
# SIGNAL GENERATION  (real-time safe)
# ============================================================================
def compute_confluence(row, signal_direction):
    """
    Count how many independent signals agree with the model direction.
    Higher confluence = more reliable signal.

    Parameters:
        row              : Series (one row of the day DataFrame)
        signal_direction : +1 for bullish, -1 for bearish
    Returns:
        int score (0–6)
    """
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


def generate_signals(day_df, model, scaler, features, config=None):
    """
    Generate signals for a single day using a single 3-class model.
    Uses mean-probability persistence voting and confluence scoring.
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
        df['confluence_score'] = 0
        df['confluence_level'] = 'none'
        return df

    X = scaler.transform(df.loc[valid_idx, features].values)
    proba = model.predict_proba(X)
    bp = proba[:, 2]   # bullish
    brp = proba[:, 0]  # bearish

    df['bull_prob'] = np.nan
    df['bear_prob'] = np.nan
    df.loc[valid_idx, 'bull_prob'] = bp
    df.loc[valid_idx, 'bear_prob'] = brp

    df['final_signal'] = 'NEUTRAL'
    df['signal_confidence'] = 'none'
    df['confluence_score'] = 0
    df['confluence_level'] = 'none'

    min_conf = config['min_confidence']
    high_conf = config['high_confidence']
    min_gap = config['min_prob_gap']
    cooldown = config['signal_cooldown']
    persistence = config['signal_persistence']
    warmup = config['min_warmup']
    min_confluence = config.get('min_confluence', 2)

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
        window_bp = df.loc[valid_idx[window_start:pos + 1], 'bull_prob']
        window_brp = df.loc[valid_idx[window_start:pos + 1], 'bear_prob']

        mean_bp = window_bp.mean()
        mean_brp = window_brp.mean()
        gap = abs(mean_bp - mean_brp)

        signal = None
        direction = 0
        if mean_bp > min_conf and gap >= min_gap and mean_bp > mean_brp:
            direction = 1
            cscore = compute_confluence(df.loc[i], direction)
            if cscore >= min_confluence:
                signal = 'BULLISH'
                conf = 'high' if mean_bp >= high_conf else 'normal'
        elif mean_brp > min_conf and gap >= min_gap and mean_brp > mean_bp:
            direction = -1
            cscore = compute_confluence(df.loc[i], direction)
            if cscore >= min_confluence:
                signal = 'BEARISH'
                conf = 'high' if mean_brp >= high_conf else 'normal'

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
# MODEL EVALUATION  (training-time only)
# ============================================================================
def evaluate_model(test_days, model, scaler, features, config=None, verbose=True):
    """Evaluate model on held-out test days. Reports per-day detail and confluence breakdown."""
    if config is None:
        config = CONFIG

    all_results = []

    for day_df in test_days:
        date = day_df['date'].iloc[0]
        result = generate_signals(day_df, model, scaler, features, config)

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
                'confidence': signals.at[idx, 'signal_confidence'],
                'confluence_score': signals.at[idx, 'confluence_score'],
                'confluence_level': signals.at[idx, 'confluence_level'],
                'move_pts': move, 'move_pct': move_pct,
                'correct': correct,
            })

        if verbose and sig_results:
            n_correct = sum(s['correct'] for s in sig_results)
            prec = n_correct / len(sig_results) * 100
            hc = [s for s in sig_results if s['confluence_level'] == 'high']
            hc_ok = sum(s['correct'] for s in hc) if hc else 0
            hc_prec = hc_ok / len(hc) * 100 if hc else 0
            print(f"    {date}: {len(sig_results)} signals, "
                  f"prec={prec:.0f}%, HC prec={hc_prec:.0f}%")
            for s in sig_results:
                ok = '✓' if s['correct'] else '✗'
                lbl = 'BULL' if s['signal'] == 'BULLISH' else 'BEAR'
                print(f"      {s['time']} {lbl} "
                      f"p={s['bull_prob']:.2f}/{s['bear_prob']:.2f} "
                      f"[{s['confidence']}] conf={s['confluence_score']} "
                      f"-> {s['move_pts']:+.0f}pts "
                      f"({s['move_pct']:+.2f}%) {ok}")

        all_results.extend(sig_results)

    if all_results and verbose:
        total = len(all_results)
        correct = sum(s['correct'] for s in all_results)
        avg_move = np.mean([abs(s['move_pts']) for s in all_results])

        print(f"\n    ── OVERALL ──")
        print(f"    Total: {total}, Correct: {correct}, "
              f"Precision: {correct / total * 100:.1f}%")

        for lvl in ['high', 'medium', 'low']:
            subset = [s for s in all_results if s['confluence_level'] == lvl]
            if subset:
                sc = sum(s['correct'] for s in subset)
                print(f"    Confluence={lvl}: {len(subset)} signals, "
                      f"Correct: {sc}, Precision: {sc / len(subset) * 100:.1f}%")

        print(f"    Avg signals/day: {total / max(1, len(test_days)):.1f}")
        print(f"    Avg |move| at signal: {avg_move:.0f} pts")

    return all_results


# ============================================================================
# WALK-FORWARD VALIDATION
# ============================================================================
def _train_fold(train_days, config, verbose=False):
    """
    Train a single model from a list of processed day DataFrames.
    Returns (model, scaler, features) or (None, None, None) on failure.
    """
    train_df = pd.concat(train_days, ignore_index=True)

    selected, _ = select_features(train_df, config, verbose=verbose)
    if len(selected) < 5:
        return None, None, None

    train_valid = train_df.dropna(subset=selected).copy()
    X = train_valid[selected].values
    y = train_valid['target'].values

    y_mapped = np.vectorize(_LABEL_MAP.get)(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    mdl = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        min_child_weight=config['min_child_weight'],
        subsample=config['subsample'],
        colsample_bytree=config['colsample_bytree'],
        reg_alpha=config['reg_alpha'],
        reg_lambda=config['reg_lambda'],
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1,
    )
    mdl.fit(X_scaled, y_mapped)

    return mdl, scaler, selected


def walk_forward_evaluate(all_days, config, min_train_days=20, step=5, verbose=True):
    """
    Walk-forward validation with expanding training window.

    Parameters:
        all_days        : list of processed day DataFrames (with features + labels)
        config          : CONFIG dict
        min_train_days  : minimum number of days in initial training set
        step            : number of test days per fold
        verbose         : print per-fold and summary stats

    Returns:
        list of dicts with per-fold results
    """
    results_by_fold = []
    fold = 0

    for train_end in range(min_train_days, len(all_days) - step, step):
        train_days = all_days[:train_end]
        test_days = all_days[train_end:train_end + step]

        if verbose:
            test_dates = [d['date'].iloc[0] for d in test_days if len(d) > 0]
            print(f"\n    ── Fold {fold}: train={len(train_days)} days, "
                  f"test={test_dates} ──")

        mdl, sc, feats = _train_fold(train_days, config, verbose=False)
        if mdl is None:
            if verbose:
                print(f"    Fold {fold}: training failed — skipping")
            fold += 1
            continue

        fold_results = evaluate_model(test_days, mdl, sc, feats, config, verbose=verbose)

        n_signals = len(fold_results)
        n_correct = sum(r['correct'] for r in fold_results)
        prec = n_correct / n_signals if n_signals > 0 else 0.0
        hc = [r for r in fold_results if r['confluence_level'] == 'high']
        hc_ok = sum(r['correct'] for r in hc) if hc else 0
        hc_prec = hc_ok / len(hc) if hc else 0.0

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
        hc_precisions = [r['hc_precision'] for r in results_by_fold if r['n_hc_signals'] > 0]
        print(f"\n    ── WALK-FORWARD SUMMARY ({len(results_by_fold)} folds) ──")
        if precisions:
            print(f"    Precision: {np.mean(precisions):.1%} ± {np.std(precisions):.1%}")
            print(f"    Min fold: {min(precisions):.1%}, Max fold: {max(precisions):.1%}")
        if hc_precisions:
            print(f"    HC Precision: {np.mean(hc_precisions):.1%} ± {np.std(hc_precisions):.1%}")
        total_signals = sum(r['n_signals'] for r in results_by_fold)
        print(f"    Total signals across folds: {total_signals}")

    return results_by_fold


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def train_v11_model(data_dir, n_test_days=4, save_path='options/v11_model.pkl',
                    config=None, verbose=True):
    """
    Train V11 model: single 3-class XGBoost on the last N days of data.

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
        print("  OPTIONS SIGNAL GENERATOR V11 – TRAINING")
        print("  (Multiclass + Full-chain + Walk-forward)")
        print("=" * 72)
        if config.get('force_estimated_vwap', False):
            print("  ⚠ VWAP MODE: force_estimated_vwap=True "
                  "(always using estimated VWAP)")
        else:
            print("  VWAP MODE: using actual VWAP when available")

    # ── Step 1: Find all files ─────────────────────────────────────────
    if verbose:
        print(f"\n  [1/6] Scanning for data files in {data_dir} ...")
    all_file_info = get_all_data_files(data_dir, config)
    n_actual = sum(1 for _, _, v in all_file_info if v)
    n_estimated = sum(1 for _, _, v in all_file_info if not v)
    if verbose:
        min_date = config.get('min_date', 'none')
        print(f"         Found {len(all_file_info)} files total "
              f"(>= {min_date}, {n_actual} with actual VWAP, {n_estimated} need estimation)")

    if len(all_file_info) < 10:
        raise ValueError(f"Need at least 10 files, found {len(all_file_info)}")

    # ── Step 2: Select training window (last N days excl. test) ─────────
    max_train = config.get('max_train_days', 60)
    all_dates = [d for d, _, _ in all_file_info]

    if len(all_dates) <= n_test_days:
        raise ValueError(f"Only {len(all_dates)} dates – need more than {n_test_days}")

    test_date_set = set(all_dates[-n_test_days:])
    train_candidates = [(d, f, v) for d, f, v in all_file_info if d not in test_date_set]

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
            if has_vwap and not config.get('force_estimated_vwap', False):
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
        print(f"\n  [4/6] Selecting features (mutual information) ...")
    selected, feat_scores = select_features(train_df, config, verbose=verbose)

    if len(selected) < 5:
        raise ValueError("Too few features selected – check your data")

    # ── Step 5: Train 3-class model ───────────────────────────────────
    if verbose:
        print(f"\n  [5/6] Training single 3-class XGBoost model ...")

    train_valid = train_df.dropna(subset=selected).copy()
    X = train_valid[selected].values
    y = train_valid['target'].values

    y_mapped = np.vectorize(_LABEL_MAP.get)(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=config['n_estimators'],
        max_depth=config['max_depth'],
        learning_rate=config['learning_rate'],
        min_child_weight=config['min_child_weight'],
        subsample=config['subsample'],
        colsample_bytree=config['colsample_bytree'],
        reg_alpha=config['reg_alpha'],
        reg_lambda=config['reg_lambda'],
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled, y_mapped)

    if verbose:
        n_cls = np.bincount(y_mapped, minlength=3)
        print(f"    Classes: bear={n_cls[0]}, neutral={n_cls[1]}, bull={n_cls[2]}")
        imp = sorted(zip(selected, model.feature_importances_), key=lambda x: -x[1])
        print(f"    Top 10 features by importance:")
        for feat, importance in imp[:10]:
            print(f"      {feat:<50s} {importance:.4f}")

    # ── Step 6: Evaluate on test ───────────────────────────────────────
    if verbose:
        print(f"\n  [6/6] Evaluating on {len(test_days)} test days ...")

    evaluate_model(test_days, model, scaler, selected, config, verbose=verbose)

    # ── Optional: Walk-forward validation ──────────────────────────────
    if config.get('run_walk_forward', False):
        if verbose:
            print(f"\n  [WF] Running walk-forward validation ...")
        all_processed_days = train_days + test_days
        wf_results = walk_forward_evaluate(
            all_processed_days, config,
            min_train_days=config.get('walk_forward_min_train', 20),
            step=config.get('walk_forward_step', 5),
            verbose=verbose,
        )
    else:
        wf_results = None

    # ── Save artifacts ─────────────────────────────────────────────────
    artifacts = {
        'model': model,
        'scaler': scaler,
        'features': selected,
        'config': config,
        'train_dates': sorted(set(d['date'].iloc[0] for d in train_days)),
        'test_dates': sorted(test_date_set),
        'feature_scores': [(f[0], f[1]) for f in feat_scores[:30]],
        'n_actual_vwap_days': n_actual_used,
        'n_estimated_vwap_days': n_estimated_used,
        'walk_forward_results': wf_results,
        'version': 'v11',
    }

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    joblib.dump(artifacts, save_path)
    if verbose:
        print(f"\n  Model saved to: {save_path}")
        print(f"  Total time: {time.time() - T0:.0f}s")
        print("=" * 72)

    return artifacts


# ============================================================================
# PROCESS NEW DAY  (inference — matches V10 interface)
# ============================================================================
def process_new_day(csv_path, artifacts, config_override=None, verbose=True):
    """
    Process a new CSV with a trained V11 model.
    Automatically estimates VWAP if average_price column is missing.

    Parameters:
        csv_path        : path to a *_nifty_iv_data.csv file
        artifacts       : dict loaded from v11_model.pkl (or returned by train_v11_model)
        config_override : dict to override signal thresholds (optional)
        verbose         : print summary

    Returns:
        DataFrame with columns:
            timestamp, spot, date, dte, minutes_since_open,
            bull_prob, bear_prob,
            final_signal   ('BULLISH' / 'BEARISH' / 'NEUTRAL'),
            signal_confidence  ('high' / 'normal' / 'none'),
            confluence_score (int 0–6),
            confluence_level ('high' / 'medium' / 'low' / 'none'),
            synth_spot_spread, net_gex, net_delta, spot_vs_maxpain,
            net_stickiness, atm_iv_skew,
            + all other derived features
    """
    model = artifacts['model']
    scaler = artifacts['scaler']
    features = artifacts['features']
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
        tmp_path = f'/tmp/{date_str}_nifty_iv_data_v11tmp.csv'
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
        print(f"  Timestamps: {len(day_df)}, "
              f"DTE: {day_df['dte'].iloc[0]}, "
              f"VWAP: {vwap_status}, "
              f"Features OK: {day_df[features].notna().all(axis=1).sum()}")

    result = generate_signals(day_df, model, scaler, features, config)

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

    artifacts = train_v11_model(
        data_dir,
        n_test_days=4,
        save_path='options/v11_model.pkl',
        verbose=True,
    )
