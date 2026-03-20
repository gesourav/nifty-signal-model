"""
ML Signal-Based Strategy Simulator
====================================
Simulates the credit spread + straddle strategy driven by ML signals (v10 model).

Strategy:
  - BULLISH signal → Sell 2L next OTM PE + Buy 1L hedge PE (half-premium) + Sell 1L straddle (2 strikes above)
  - BEARISH signal → Sell 2L next OTM CE + Buy 1L hedge CE (half-premium) + Sell 1L straddle (2 strikes below)
  - Same consecutive signal → hold existing positions
  - Opposite signal → exit all, enter new positions
  - EOD 3:20 PM → mandatory exit regardless

Usage:
  # Single date
  python ml_strategy_simulator.py --date 20260130

  # Date range
  python ml_strategy_simulator.py --start 20260120 --end 20260206

  # Custom lot size (default 65)
  python ml_strategy_simulator.py --start 20260120 --end 20260206 --lot-size 75

  # Custom EOD exit time (default 15:20)
  python ml_strategy_simulator.py --start 20260120 --end 20260206 --eod-exit 15:25

  # Custom model path
  python ml_strategy_simulator.py --start 20260120 --end 20260206 --model options/v10_model.pkl
"""
import pandas as pd
import numpy as np
import joblib
import importlib
import sys
import os
import argparse
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add project root so we can import signal generators
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# ═══════════════════════════════════════════════════════════════════════
# DEFAULTS
# ═══════════════════════════════════════════════════════════════════════
DEFAULT_LOT_SIZE = 65
DEFAULT_DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
DEFAULT_EOD_EXIT = "15:20:00"

MODELS_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/models"
MODEL_REGISTRY = {
    'v10': os.path.join(MODELS_DIR, 'v10_model.pkl'),
    'v11': os.path.join(MODELS_DIR, 'v11_model.pkl'),
    'v12': os.path.join(MODELS_DIR, 'v12_model.pkl'),
    'v13': os.path.join(MODELS_DIR, 'v13_model.pkl'),
}
DEFAULT_MODEL_VERSION = 'v10'

STRADDLE_AWAY = 200


def _load_model(model_path=None, model_version=None):
    """
    Load model artifacts and dynamically import the matching process_new_day.

    Resolution order:
      1. If model_path is given, load it and read version from artifacts['version']
      2. If model_version is given (e.g. 'v12'), look up path in MODEL_REGISTRY
      3. If both given, model_path wins but model_version overrides auto-detection
      4. If neither, fall back to DEFAULT_MODEL_VERSION
    """
    if model_path is None and model_version is None:
        model_version = DEFAULT_MODEL_VERSION

    if model_path is None:
        model_path = MODEL_REGISTRY.get(model_version)
        if model_path is None:
            raise ValueError(f"Unknown model version '{model_version}'. "
                             f"Known: {list(MODEL_REGISTRY.keys())}")

    artifacts = joblib.load(model_path)
    version = model_version or artifacts.get('version', 'v10')

    module_name = f'options_signal_generator_{version}'
    module = importlib.import_module(module_name)
    process_fn = module.process_new_day

    return artifacts, process_fn, version


# ═══════════════════════════════════════════════════════════════════════
# ✏️ SIGNAL FILTER — EDIT THIS FUNCTION TO CUSTOMISE FILTERING (line ~56)
# ═══════════════════════════════════════════════════════════════════════
def apply_signal_filter(signals_df):
    """Edit the condition below to filter signals before trading."""
    # return signals_df[
    #     (((signals_df['final_signal'] == 'BULLISH') & (signals_df['signal_confidence'] == 'high')) |
    #      ((signals_df['final_signal'] == 'BULLISH') & (signals_df['bear_prob'] <= 0.1))) |
    #     (((signals_df['final_signal'] == 'BEARISH') & (signals_df['signal_confidence'] == 'high')) |
    #      ((signals_df['final_signal'] == 'BEARISH') & (signals_df['bull_prob'] <= 0.1)))
    # ]

    return signals_df[
    (
        (
            (signals_df["final_signal"] == "BULLISH") & (signals_df["signal_confidence"] == "high")
        )
        | (
            (signals_df["final_signal"] == "BULLISH") & (signals_df["bear_prob"] <= 0.1) & (signals_df["bull_prob"] >= 0.6)
        )
    )
    | (
        (
            (signals_df["final_signal"] == "BEARISH") & (signals_df["signal_confidence"] == "high")
        )
        | (
            (signals_df["final_signal"] == "BEARISH") & (signals_df["bull_prob"] <= 0.1) & (signals_df["bear_prob"] >= 0.6)
        )
    )
]

# ═══════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════
def generate_date_range(start_str, end_str):
    """Generate list of YYYYMMDD strings for all weekdays between start and end (inclusive)."""
    start = datetime.strptime(start_str, '%Y%m%d')
    end = datetime.strptime(end_str, '%Y%m%d')
    dates = []
    current = start
    while current <= end:
        if current.weekday() < 5:  # Mon-Fri
            dates.append(current.strftime('%Y%m%d'))
        current += timedelta(days=1)
    return dates


def nearest_ts(all_timestamps, target):
    target = pd.Timestamp(target)
    diffs = [abs((t - target).total_seconds()) for t in all_timestamps]
    return all_timestamps[np.argmin(diffs)]


def get_price(df, ts, strike, otype):
    snap = df[(df['Timestamp'] == ts) & (df['strike'] == strike) & (df['type'] == otype)]
    if len(snap) > 0:
        return snap['last_price'].iloc[0]
    nearby = df[(df['strike'] == strike) & (df['type'] == otype)]
    if len(nearby) == 0:
        return None
    nearby = nearby.iloc[(nearby['Timestamp'] - ts).abs().argsort()[:1]]
    return nearby['last_price'].iloc[0]


def find_hedge(df, ts, otype, target_prem, sold_strike):
    """Find the hedge option closest to target_prem (half the sold premium)."""
    snap = df[df['Timestamp'] == ts].copy()
    if otype == 'PE':
        cands = snap[(snap['type'] == 'PE') & (snap['strike'] < sold_strike)]
    else:
        cands = snap[(snap['type'] == 'CE') & (snap['strike'] > sold_strike)]
    if len(cands) == 0:
        return None, None
    cands = cands.copy()
    cands['diff'] = (cands['last_price'] - target_prem).abs()
    best = cands.loc[cands['diff'].idxmin()]
    return best['strike'], best['last_price']


def exit_positions(df, positions, ts, reason, lot_size):
    """Exit all positions, return list of completed trades."""
    completed = []
    for pos in positions:
        exit_price = get_price(df, ts, pos['strike'], pos['type'])
        if exit_price is None:
            exit_price = pos['entry_price']
        if pos['direction'] == 'SELL':
            pnl_unit = pos['entry_price'] - exit_price
        else:
            pnl_unit = exit_price - pos['entry_price']
        pnl_rs = pnl_unit * pos['lots'] * lot_size
        completed.append({
            **pos,
            'exit_price': exit_price,
            'exit_time': ts,
            'pnl_unit': pnl_unit,
            'pnl_rs': pnl_rs,
            'exit_reason': reason,
        })
    return completed


def enter_positions(df, ts, direction, spot, all_strikes):
    """Enter positions based on signal direction. Returns list of position dicts."""
    positions = []

    if direction == 'BULLISH':
        # Sell 2 lots next OTM PE below spot
        strikes_below = [s for s in all_strikes if s < spot]
        if not strikes_below:
            return []
        pe_sell_strike = max(strikes_below)
        pe_sell_price = get_price(df, ts, pe_sell_strike, 'PE')
        if pe_sell_price is None:
            return []

        # Buy 1 lot hedge PE at ~half premium
        hedge_strike, hedge_price = find_hedge(df, ts, 'PE', pe_sell_price / 2, pe_sell_strike)

        # Straddle 2 strikes above sold PE (i.e. +100)
        straddle_strike = pe_sell_strike + STRADDLE_AWAY
        strad_ce_price = get_price(df, ts, straddle_strike, 'CE')
        strad_pe_price = get_price(df, ts, straddle_strike, 'PE')

        positions.append({
            'label': f'Sell 2L {pe_sell_strike:.0f} PE',
            'direction': 'SELL', 'lots': 2,
            'strike': pe_sell_strike, 'type': 'PE',
            'entry_price': pe_sell_price, 'entry_time': ts,
        })
        if hedge_strike and hedge_price:
            positions.append({
                'label': f'Buy 1L {hedge_strike:.0f} PE (hedge)',
                'direction': 'BUY', 'lots': 1,
                'strike': hedge_strike, 'type': 'PE',
                'entry_price': hedge_price, 'entry_time': ts,
            })
        if strad_ce_price:
            positions.append({
                'label': f'Sell 1L {straddle_strike:.0f} CE (straddle)',
                'direction': 'SELL', 'lots': 1,
                'strike': straddle_strike, 'type': 'CE',
                'entry_price': strad_ce_price, 'entry_time': ts,
            })
        if strad_pe_price:
            positions.append({
                'label': f'Sell 1L {straddle_strike:.0f} PE (straddle)',
                'direction': 'SELL', 'lots': 1,
                'strike': straddle_strike, 'type': 'PE',
                'entry_price': strad_pe_price, 'entry_time': ts,
            })

    else:  # BEARISH
        # Sell 2 lots next OTM CE above spot
        strikes_above = [s for s in all_strikes if s > spot]
        if not strikes_above:
            return []
        ce_sell_strike = min(strikes_above)
        ce_sell_price = get_price(df, ts, ce_sell_strike, 'CE')
        if ce_sell_price is None:
            return []

        # Buy 1 lot hedge CE at ~half premium
        hedge_strike, hedge_price = find_hedge(df, ts, 'CE', ce_sell_price / 2, ce_sell_strike)

        # Straddle 2 strikes below sold CE (i.e. -100)
        straddle_strike = ce_sell_strike - STRADDLE_AWAY
        strad_ce_price = get_price(df, ts, straddle_strike, 'CE')
        strad_pe_price = get_price(df, ts, straddle_strike, 'PE')

        positions.append({
            'label': f'Sell 2L {ce_sell_strike:.0f} CE',
            'direction': 'SELL', 'lots': 2,
            'strike': ce_sell_strike, 'type': 'CE',
            'entry_price': ce_sell_price, 'entry_time': ts,
        })
        if hedge_strike and hedge_price:
            positions.append({
                'label': f'Buy 1L {hedge_strike:.0f} CE (hedge)',
                'direction': 'BUY', 'lots': 1,
                'strike': hedge_strike, 'type': 'CE',
                'entry_price': hedge_price, 'entry_time': ts,
            })
        if strad_ce_price:
            positions.append({
                'label': f'Sell 1L {straddle_strike:.0f} CE (straddle)',
                'direction': 'SELL', 'lots': 1,
                'strike': straddle_strike, 'type': 'CE',
                'entry_price': strad_ce_price, 'entry_time': ts,
            })
        if strad_pe_price:
            positions.append({
                'label': f'Sell 1L {straddle_strike:.0f} PE (straddle)',
                'direction': 'SELL', 'lots': 1,
                'strike': straddle_strike, 'type': 'PE',
                'entry_price': strad_pe_price, 'entry_time': ts,
            })

    return positions


# ═══════════════════════════════════════════════════════════════════════
# MAIN SIMULATION
# ═══════════════════════════════════════════════════════════════════════
def run_simulation(date_list, lot_size=DEFAULT_LOT_SIZE, data_dir=DEFAULT_DATA_DIR,
                   model_path=None, model_version=None,
                   eod_exit=DEFAULT_EOD_EXIT, filter_hc=False):
    """
    Run the ML signal strategy simulation for a list of dates.

    Parameters:
        date_list     : list of date strings in YYYYMMDD format
        lot_size      : number of units per lot (default 65)
        data_dir      : path to directory containing CSV files
        model_path    : explicit path to model .pkl (auto-detects version from artifacts)
        model_version : 'v10', 'v11', or 'v12' — looks up path in MODEL_REGISTRY
                        (ignored if model_path is given, unless version can't be auto-detected)
        eod_exit      : EOD exit time as HH:MM:SS string (default '15:20:00')
        filter_hc     : apply signal filter (default False)

    Returns:
        daily_summaries : list of dicts with per-day summary
        all_trades      : list of dicts with every completed trade leg
    """
    # Load model + dynamically import the correct signal generator
    print("Loading ML model...")
    artifacts, process_new_day, version = _load_model(model_path, model_version)
    print(f"Model: {version}  |  Lot size: {lot_size}  |  EOD exit: {eod_exit}\n")

    daily_summaries = []
    all_trades = []

    for date_str in date_list:
        csv_path = os.path.join(data_dir, f"{date_str}_nifty_iv_data.csv")
        if not os.path.exists(csv_path):
            print(f"\n⚠ CSV not found for {date_str}, skipping.\n")
            continue

        # ── Generate signals ──
        result_df = process_new_day(csv_path, artifacts, verbose=False)
        if result_df is None:
            print(f"\n⚠ Could not process {date_str}, skipping.\n")
            continue

        signals_df = result_df[result_df['final_signal'] != 'NEUTRAL'].copy()

        # ── Apply custom signal filter if enabled ──
        if filter_hc:
            signals_df = apply_signal_filter(signals_df)

        if len(signals_df) == 0:
            print(f"\n⚠ No signals for {date_str} (after filter), skipping.\n")
            continue

        # ── Load raw option data ──
        df_raw = pd.read_csv(csv_path)
        df_raw['Timestamp'] = pd.to_datetime(df_raw['Timestamp'])
        df_raw = df_raw.sort_values('Timestamp')
        all_strikes = sorted(df_raw['strike'].unique())
        all_timestamps = sorted(df_raw['Timestamp'].unique())

        # Format date for display
        date_display = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"

        print(f"\n{'═' * 130}")
        print(f"  DATE: {date_display}  |  Signals: {len(signals_df)}")
        print(f"{'═' * 130}")

        # Extract signals
        day_signals = []
        for idx, row in signals_df.iterrows():
            ts = row['timestamp']
            if isinstance(ts, str):
                ts = pd.Timestamp(ts)
            day_signals.append({
                'time': ts,
                'signal': row['final_signal'],
                'conf': row['signal_confidence'],
                'spot': row['spot'],
                'bull_prob': row['bull_prob'],
                'bear_prob': row['bear_prob'],
            })

        # Print all signals for this day
        print(f"\n  Signals received:")
        for i, sig in enumerate(day_signals):
            t_str = sig['time'].strftime('%H:%M:%S')
            print(f"    #{i+1}  {t_str}  {sig['signal']:7s} ({sig['conf']:6s})  "
                  f"Spot={sig['spot']:.2f}  P(bull)={sig['bull_prob']:.3f}  P(bear)={sig['bear_prob']:.3f}")

        # ── Simulate trades ──
        current_dir = None
        current_positions = []
        day_completed = []
        trade_group = 0

        for i, sig in enumerate(day_signals):
            ts = nearest_ts(all_timestamps, sig['time'])
            spot = sig['spot']
            direction = sig['signal']
            t_str = sig['time'].strftime('%H:%M:%S')

            if current_dir == direction:
                print(f"\n  Signal #{i+1} @ {t_str}: {direction} — SAME direction, DO NOTHING (holding)")
                continue

            # EXIT existing positions
            if current_positions:
                reason = f"new {direction} signal @ {t_str}"
                completed = exit_positions(df_raw, current_positions, ts, reason, lot_size)
                exit_total = sum(t['pnl_rs'] for t in completed)

                print(f"\n  ◀ EXIT Group #{trade_group} ({current_dir}) @ {t_str} — reason: opposite signal")
                print(f"  {'─' * 125}")
                print(f"  {'Leg':<40s} {'Dir':5s} {'Lots':>4s} {'Entry':>9s} {'Exit':>9s} {'PnL/unit':>10s} {'PnL₹':>12s}")
                print(f"  {'─' * 125}")
                for t in completed:
                    print(f"  {t['label']:<40s} {t['direction']:5s} {t['lots']:>4d} "
                          f"{t['entry_price']:>9.2f} {t['exit_price']:>9.2f} "
                          f"{t['pnl_unit']:>+10.2f} {t['pnl_rs']:>+12,.0f}")
                print(f"  {'─' * 125}")
                print(f"  {'Group PnL':>84s} {exit_total:>+12,.0f}")

                day_completed.extend(completed)
                current_positions = []

            # ENTER new positions
            trade_group += 1
            positions = enter_positions(df_raw, ts, direction, spot, all_strikes)
            if not positions:
                print(f"\n  ⚠ Could not enter positions for Signal #{i+1} @ {t_str}")
                current_dir = None
                continue

            current_positions = positions
            current_dir = direction

            net_credit = sum(p['entry_price'] * p['lots'] * lot_size for p in positions if p['direction'] == 'SELL') \
                       - sum(p['entry_price'] * p['lots'] * lot_size for p in positions if p['direction'] == 'BUY')

            print(f"\n  ▶ ENTER Group #{trade_group} ({direction}) @ {t_str}  |  Spot = {spot:.2f}")
            print(f"  {'─' * 125}")
            print(f"  {'Leg':<40s} {'Dir':5s} {'Lots':>4s} {'Entry':>9s}  {'Net Credit':>12s}")
            print(f"  {'─' * 125}")
            for p in positions:
                print(f"  {p['label']:<40s} {p['direction']:5s} {p['lots']:>4d} {p['entry_price']:>9.2f}")
            print(f"  {'─' * 125}")
            print(f"  {'Net Credit Received':>55s} {net_credit:>+12,.0f}")

        # EOD EXIT
        if current_positions:
            eod_str = f"{date_display} {eod_exit}"
            exit_ts = nearest_ts(all_timestamps, eod_str)
            exit_snap = df_raw[df_raw['Timestamp'] == exit_ts]
            spot_eod = exit_snap['underlying_price'].iloc[0] if len(exit_snap) > 0 else 0

            completed = exit_positions(df_raw, current_positions, exit_ts, f'EOD {eod_exit[:5]}', lot_size)
            exit_total = sum(t['pnl_rs'] for t in completed)

            print(f"\n  ◀ EXIT Group #{trade_group} ({current_dir}) @ {eod_exit[:5]} — MANDATORY EOD EXIT  |  Spot = {spot_eod:.2f}")
            print(f"  {'─' * 125}")
            print(f"  {'Leg':<40s} {'Dir':5s} {'Lots':>4s} {'Entry':>9s} {'Exit':>9s} {'PnL/unit':>10s} {'PnL₹':>12s}")
            print(f"  {'─' * 125}")
            for t in completed:
                print(f"  {t['label']:<40s} {t['direction']:5s} {t['lots']:>4d} "
                      f"{t['entry_price']:>9.2f} {t['exit_price']:>9.2f} "
                      f"{t['pnl_unit']:>+10.2f} {t['pnl_rs']:>+12,.0f}")
            print(f"  {'─' * 125}")
            print(f"  {'Group PnL':>84s} {exit_total:>+12,.0f}")

            day_completed.extend(completed)
            current_positions = []

        # ── Day summary ──
        day_pnl = sum(t['pnl_rs'] for t in day_completed)
        n_groups = trade_group

        print(f"\n  {'━' * 130}")
        print(f"  DAY TOTAL — {date_display}: {n_groups} trade groups  |  Day PnL: ₹{day_pnl:+,.0f}")
        print(f"  {'━' * 130}")

        daily_summaries.append({
            'date': date_display,
            'date_str': date_str,
            'n_signals': len(day_signals),
            'n_trade_groups': n_groups,
            'n_legs': len(day_completed),
            'pnl': day_pnl,
        })
        all_trades.extend(day_completed)

    return daily_summaries, all_trades


def print_grand_summary(daily_summaries, all_trades, lot_size):
    """Print the grand summary of all days."""
    if not daily_summaries:
        print("\n  No days were simulated.")
        return

    print(f"\n\n{'█' * 130}")
    print(f"  GRAND SUMMARY — ML Signal Strategy")
    print(f"  Lot Size: {lot_size} units  |  No Stop-Loss  |  EOD Exit @ 3:20 PM")
    print(f"{'█' * 130}")

    print(f"\n  {'Date':<12s} {'Signals':>8s} {'Groups':>8s} {'Legs':>6s} {'Day PnL':>14s} {'Cumulative':>14s}")
    print(f"  {'─' * 70}")

    cumulative = 0
    winning_days = 0
    losing_days = 0
    best_day = None
    worst_day = None
    best_pnl = -float('inf')
    worst_pnl = float('inf')

    for d in daily_summaries:
        cumulative += d['pnl']
        if d['pnl'] > 0:
            winning_days += 1
        else:
            losing_days += 1
        if d['pnl'] > best_pnl:
            best_pnl = d['pnl']
            best_day = d['date']
        if d['pnl'] < worst_pnl:
            worst_pnl = d['pnl']
            worst_day = d['date']

        marker = '✓' if d['pnl'] > 0 else '✗'
        print(f"  {d['date']:<12s} {d['n_signals']:>8d} {d['n_trade_groups']:>8d} {d['n_legs']:>6d} "
              f"{d['pnl']:>+14,.0f} {cumulative:>+14,.0f}  {marker}")

    n_days = len(daily_summaries)
    print(f"  {'─' * 70}")
    print(f"  {'TOTAL':<12s} {'':>8s} {'':>8s} {len(all_trades):>6d} {cumulative:>+14,.0f}")

    print(f"\n  ── Key Metrics ──")
    print(f"  Days traded:     {n_days}")
    print(f"  Winning days:    {winning_days} ({winning_days/n_days*100:.0f}%)")
    print(f"  Losing days:     {losing_days} ({losing_days/n_days*100:.0f}%)")
    print(f"  Total PnL:       ₹{cumulative:+,.0f}")
    print(f"  Avg PnL/day:     ₹{cumulative/n_days:+,.0f}")
    print(f"  Best day:        {best_day} (₹{best_pnl:+,.0f})")
    print(f"  Worst day:       {worst_day} (₹{worst_pnl:+,.0f})")
    print(f"  Total trades:    {len(all_trades)} legs across {sum(d['n_trade_groups'] for d in daily_summaries)} groups")

    # Gross profit / loss
    gross_profit = sum(t['pnl_rs'] for t in all_trades if t['pnl_rs'] > 0)
    gross_loss = abs(sum(t['pnl_rs'] for t in all_trades if t['pnl_rs'] < 0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    print(f"  Gross Profit:    ₹{gross_profit:,.0f}")
    print(f"  Gross Loss:      ₹{gross_loss:,.0f}")
    print(f"  Profit Factor:   {profit_factor:.2f}")

    # Max drawdown from cumulative PnL
    cum_pnls = []
    c = 0
    for d in daily_summaries:
        c += d['pnl']
        cum_pnls.append(c)
    peak = cum_pnls[0]
    max_dd = 0
    for cp in cum_pnls:
        peak = max(peak, cp)
        dd = peak - cp
        max_dd = max(max_dd, dd)
    print(f"  Max Drawdown:    ₹{max_dd:,.0f}")

    daily_pnls = [d['pnl'] for d in daily_summaries]
    if len(daily_pnls) > 1:
        avg_daily = np.mean(daily_pnls)
        std_daily = np.std(daily_pnls, ddof=1)
        sharpe = (avg_daily / std_daily) * np.sqrt(252) if std_daily > 0 else 0
        downside = np.std([p for p in daily_pnls if p < 0], ddof=1) if any(p < 0 for p in daily_pnls) else 1
        sortino = (avg_daily / downside) * np.sqrt(252) if downside > 0 else 0
        print(f"  Sharpe Ratio:    {sharpe:.2f} (annualized)")
        print(f"  Sortino Ratio:   {sortino:.2f} (annualized)")

    print(f"\n{'█' * 130}")


# ═══════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='ML Signal Strategy Simulator — Credit Spread + Straddle',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ml_strategy_simulator.py --date 20260130
  python ml_strategy_simulator.py --start 20260120 --end 20260206
  python ml_strategy_simulator.py --start 20260120 --end 20260206 --lot-size 75
  python ml_strategy_simulator.py --start 20260203 --end 20260206 --eod-exit 15:25
        """,
    )
    parser.add_argument('--date', type=str, help='Single date in YYYYMMDD format')
    parser.add_argument('--start', type=str, help='Start date in YYYYMMDD format (used with --end)')
    parser.add_argument('--end', type=str, help='End date in YYYYMMDD format (used with --start)')
    parser.add_argument('--lot-size', type=int, default=DEFAULT_LOT_SIZE,
                        help=f'Units per lot (default: {DEFAULT_LOT_SIZE})')
    parser.add_argument('--data-dir', type=str, default=DEFAULT_DATA_DIR,
                        help='Path to directory with CSV files')
    parser.add_argument('--model', type=str, default=None,
                        help='Explicit path to model .pkl file')
    parser.add_argument('--model-version', type=str, default=None,
                        choices=['v10', 'v11', 'v12', 'v13'],
                        help='Model version to use (default: v10). Ignored if --model is given.')
    parser.add_argument('--eod-exit', type=str, default='15:20',
                        help='EOD exit time in HH:MM format (default: 15:20)')

    args = parser.parse_args()

    # Build date list
    if args.date:
        date_list = [args.date]
    elif args.start and args.end:
        date_list = generate_date_range(args.start, args.end)
    else:
        parser.error("Please provide either --date or both --start and --end")

    # Normalize eod_exit
    eod_exit = args.eod_exit
    if len(eod_exit) == 5:  # HH:MM
        eod_exit += ':00'

    print(f"  Dates to simulate: {len(date_list)} weekdays from {date_list[0]} to {date_list[-1]}")
    print(f"  Lot size: {args.lot_size}  |  EOD exit: {eod_exit[:5]}")
    print()

    daily_summaries, all_trades = run_simulation(
        date_list=date_list,
        lot_size=args.lot_size,
        data_dir=args.data_dir,
        model_path=args.model,
        model_version=args.model_version,
        eod_exit=eod_exit,
    )

    print_grand_summary(daily_summaries, all_trades, args.lot_size)

