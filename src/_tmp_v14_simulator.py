"""
V14 Option Selling Simulator
=============================
Simulates pure option selling driven by V14 signals (ENTRY / STOP_EXIT).

Strategy:
  - SELL PE [ENTRY] -> sell 1 lot nearest OTM PE (strike just below spot)
  - SELL CE [ENTRY] -> sell 1 lot nearest OTM CE (strike just above spot)
  - EXIT [STOP_EXIT] -> buy back the sold option at current market price
  - EOD 15:20 -> mandatory exit

Usage:
    from _tmp_v14_simulator import run_v14_simulation, print_v14_summary

    summaries, trades = run_v14_simulation(
        date_list=['20260309', '20260310', '20260311'],
        lot_size=75,
    )
    print_v14_summary(summaries, trades, lot_size=75)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

DEFAULT_DATA_DIR = (
    "/Users/souravsmacbook/Desktop/python_projects/fin/"
    "algo_trading/daily_data/all_intraday_data"
)
DEFAULT_LOT_SIZE = 75
DEFAULT_EOD_EXIT = "15:20:00"


def _get_option_price(df_raw, ts, strike, otype):
    """Get option last_price at the nearest timestamp."""
    snap = df_raw[
        (df_raw['Timestamp'] == ts)
        & (df_raw['strike'] == strike)
        & (df_raw['type'] == otype)
    ]
    if len(snap) > 0:
        return snap['last_price'].iloc[0]
    nearby = df_raw[(df_raw['strike'] == strike) & (df_raw['type'] == otype)]
    if len(nearby) == 0:
        return None
    idx = (nearby['Timestamp'] - ts).abs().argsort().iloc[:1]
    return nearby.iloc[idx]['last_price'].iloc[0]


def _nearest_ts(all_timestamps, target):
    target = pd.Timestamp(target)
    diffs = [abs((t - target).total_seconds()) for t in all_timestamps]
    return all_timestamps[np.argmin(diffs)]


def run_v14_simulation(
    date_list,
    lot_size=DEFAULT_LOT_SIZE,
    data_dir=DEFAULT_DATA_DIR,
    eod_exit=DEFAULT_EOD_EXIT,
    config_override=None,
    verbose=True,
):
    """
    Run V14 option selling simulation across multiple dates.

    Returns (daily_summaries, all_trades).
    """
    from intraday_engine_v14 import load_artifacts, process_day

    artifacts = load_artifacts()

    if len(eod_exit) == 5:
        eod_exit += ':00'

    if verbose:
        print(f"V14 Option Selling Simulator")
        print(f"Lot size: {lot_size}  |  EOD exit: {eod_exit[:5]}")
        print(f"Dates: {len(date_list)}\n")

    daily_summaries = []
    all_trades = []

    for date_str in date_list:
        csv_path = os.path.join(data_dir, f"{date_str}_nifty_iv_data.csv")
        if not os.path.exists(csv_path):
            if verbose:
                print(f"  {date_str}: CSV not found, skipping.")
            continue

        try:
            output = process_day(
                csv_path, artifacts,
                config_override=config_override,
                verbose=False,
            )
        except Exception as e:
            if verbose:
                print(f"  {date_str}: ERROR processing - {e}")
            continue

        if output is None:
            if verbose:
                print(f"  {date_str}: No data returned, skipping.")
            continue

        signals_df = output['signals']
        if len(signals_df) == 0:
            if verbose:
                print(f"  {date_str}: No signals.")
            daily_summaries.append({
                'date': f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}",
                'date_str': date_str,
                'n_entries': 0, 'n_stops': 0,
                'n_trades': 0, 'pnl': 0,
            })
            continue

        df_raw = pd.read_csv(csv_path)
        df_raw['Timestamp'] = pd.to_datetime(df_raw['Timestamp'])
        df_raw = df_raw.sort_values('Timestamp')
        all_strikes = sorted(df_raw['strike'].unique())
        all_timestamps = sorted(df_raw['Timestamp'].unique())

        date_display = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"

        position = None
        day_trades = []
        n_entries = 0
        n_stops = 0

        for _, sig_row in signals_df.iterrows():
            sig_type = sig_row['signal_type']
            v14_sig = sig_row['v14_signal']
            sig_spot = sig_row['spot']
            sig_ts_raw = sig_row['timestamp']
            if isinstance(sig_ts_raw, str):
                sig_ts_raw = pd.Timestamp(sig_ts_raw)
            sig_ts = _nearest_ts(all_timestamps, sig_ts_raw)
            t_str = sig_ts_raw.strftime('%H:%M') if hasattr(sig_ts_raw, 'strftime') else str(sig_ts_raw)[11:16]

            if sig_type in ('ENTRY', 'FLIP'):
                if position is not None:
                    exit_price = _get_option_price(
                        df_raw, sig_ts,
                        position['strike'], position['otype'],
                    )
                    if exit_price is None:
                        exit_price = position['entry_price']
                    pnl_unit = position['entry_price'] - exit_price
                    pnl_rs = pnl_unit * lot_size
                    day_trades.append({
                        **position,
                        'exit_price': exit_price,
                        'exit_time': t_str,
                        'exit_reason': f'new {v14_sig} signal',
                        'pnl_unit': pnl_unit,
                        'pnl_rs': pnl_rs,
                    })
                    position = None

                if v14_sig == 'SELL PE':
                    strikes_below = [s for s in all_strikes if s < sig_spot]
                    if not strikes_below:
                        continue
                    sell_strike = max(strikes_below)
                    otype = 'PE'
                elif v14_sig == 'SELL CE':
                    strikes_above = [s for s in all_strikes if s > sig_spot]
                    if not strikes_above:
                        continue
                    sell_strike = min(strikes_above)
                    otype = 'CE'
                else:
                    continue

                entry_price = _get_option_price(
                    df_raw, sig_ts, sell_strike, otype,
                )
                if entry_price is None:
                    continue

                position = {
                    'label': f'Sell {sell_strike:.0f} {otype}',
                    'strike': sell_strike,
                    'otype': otype,
                    'entry_price': entry_price,
                    'entry_time': t_str,
                    'entry_spot': sig_spot,
                    'signal_type': sig_type,
                    'vwap_agrees': sig_row.get('vwap_agrees', np.nan),
                }
                n_entries += 1

            elif sig_type == 'STOP_EXIT' and position is not None:
                exit_price = _get_option_price(
                    df_raw, sig_ts,
                    position['strike'], position['otype'],
                )
                if exit_price is None:
                    exit_price = position['entry_price']
                pnl_unit = position['entry_price'] - exit_price
                pnl_rs = pnl_unit * lot_size
                day_trades.append({
                    **position,
                    'exit_price': exit_price,
                    'exit_time': t_str,
                    'exit_reason': 'STOP_EXIT',
                    'pnl_unit': pnl_unit,
                    'pnl_rs': pnl_rs,
                })
                n_stops += 1
                position = None

        if position is not None:
            eod_str = f"{date_display} {eod_exit}"
            exit_ts = _nearest_ts(all_timestamps, eod_str)
            exit_price = _get_option_price(
                df_raw, exit_ts,
                position['strike'], position['otype'],
            )
            if exit_price is None:
                exit_price = position['entry_price']
            pnl_unit = position['entry_price'] - exit_price
            pnl_rs = pnl_unit * lot_size
            day_trades.append({
                **position,
                'exit_price': exit_price,
                'exit_time': eod_exit[:5],
                'exit_reason': 'EOD',
                'pnl_unit': pnl_unit,
                'pnl_rs': pnl_rs,
            })
            position = None

        day_pnl = sum(t['pnl_rs'] for t in day_trades)

        if verbose:
            print(f"\n{'=' * 110}")
            print(f"  {date_display}  |  "
                  f"Entries: {n_entries}  Stops: {n_stops}  "
                  f"Trades: {len(day_trades)}")
            print(f"{'=' * 110}")
            if day_trades:
                print(f"  {'Leg':<22s} {'Type':<8s} {'Entry':>8s} "
                      f"{'Exit':>8s} {'PnL/u':>8s} {'PnL Rs':>10s} "
                      f"{'Reason':<16s} {'VWAP':>6s}")
                print(f"  {'-' * 100}")
                for t in day_trades:
                    va = t.get('vwap_agrees', np.nan)
                    va_str = ('+' if va == 1
                              else '-' if va == -1
                              else '~' if va == 0
                              else '')
                    print(
                        f"  {t['label']:<22s} "
                        f"{t['signal_type']:<8s} "
                        f"{t['entry_price']:>8.1f} "
                        f"{t['exit_price']:>8.1f} "
                        f"{t['pnl_unit']:>+8.1f} "
                        f"{t['pnl_rs']:>+10,.0f} "
                        f"{t['exit_reason']:<16s} "
                        f"{va_str:>6s}"
                    )
                print(f"  {'-' * 100}")
                print(f"  {'Day PnL':>72s} {day_pnl:>+10,.0f}")

        daily_summaries.append({
            'date': date_display,
            'date_str': date_str,
            'n_entries': n_entries,
            'n_stops': n_stops,
            'n_trades': len(day_trades),
            'pnl': day_pnl,
        })
        all_trades.extend(day_trades)

    return daily_summaries, all_trades


def print_v14_summary(daily_summaries, all_trades, lot_size=DEFAULT_LOT_SIZE):
    """Print grand summary across all simulated days."""
    if not daily_summaries:
        print("\n  No days simulated.")
        return

    print(f"\n\n{'=' * 110}")
    print(f"  V14 OPTION SELLING — GRAND SUMMARY")
    print(f"  Lot Size: {lot_size}  |  Strategy: Sell 1L nearest OTM  |"
          f"  Stop: 75pt adverse")
    print(f"{'=' * 110}")

    print(f"\n  {'Date':<12s} {'Entries':>8s} {'Stops':>6s} "
          f"{'Trades':>7s} {'Day PnL':>12s} {'Cumulative':>12s}")
    print(f"  {'-' * 65}")

    cumulative = 0
    winning_days = 0
    losing_days = 0
    flat_days = 0
    best_pnl, worst_pnl = -float('inf'), float('inf')
    best_day = worst_day = None

    for d in daily_summaries:
        cumulative += d['pnl']
        if d['pnl'] > 0:
            winning_days += 1
        elif d['pnl'] < 0:
            losing_days += 1
        else:
            flat_days += 1
        if d['pnl'] > best_pnl:
            best_pnl = d['pnl']
            best_day = d['date']
        if d['pnl'] < worst_pnl:
            worst_pnl = d['pnl']
            worst_day = d['date']

        marker = 'W' if d['pnl'] > 0 else 'L' if d['pnl'] < 0 else '-'
        print(f"  {d['date']:<12s} {d['n_entries']:>8d} {d['n_stops']:>6d} "
              f"{d['n_trades']:>7d} {d['pnl']:>+12,.0f} "
              f"{cumulative:>+12,.0f}  {marker}")

    n_days = len(daily_summaries)
    traded_days = sum(1 for d in daily_summaries if d['n_trades'] > 0)
    print(f"  {'-' * 65}")
    print(f"  {'TOTAL':<12s} {'':>8s} {'':>6s} "
          f"{len(all_trades):>7d} {cumulative:>+12,.0f}")

    print(f"\n  -- Key Metrics --")
    print(f"  Days in range:     {n_days}")
    print(f"  Days traded:       {traded_days}")
    print(f"  Winning days:      {winning_days} "
          f"({winning_days/max(traded_days,1)*100:.0f}%)")
    print(f"  Losing days:       {losing_days} "
          f"({losing_days/max(traded_days,1)*100:.0f}%)")
    print(f"  Flat/no-signal:    {flat_days}")
    print(f"  Total PnL:         Rs {cumulative:+,.0f}")
    print(f"  Avg PnL/traded day: Rs {cumulative/max(traded_days,1):+,.0f}")
    if best_day:
        print(f"  Best day:          {best_day} (Rs {best_pnl:+,.0f})")
    if worst_day:
        print(f"  Worst day:         {worst_day} (Rs {worst_pnl:+,.0f})")
    print(f"  Total trades:      {len(all_trades)}")

    stop_trades = [t for t in all_trades if t['exit_reason'] == 'STOP_EXIT']
    print(f"  Stop exits:        {len(stop_trades)}")

    gross_profit = sum(t['pnl_rs'] for t in all_trades if t['pnl_rs'] > 0)
    gross_loss = abs(sum(t['pnl_rs'] for t in all_trades if t['pnl_rs'] < 0))
    pf = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    print(f"  Gross Profit:      Rs {gross_profit:,.0f}")
    print(f"  Gross Loss:        Rs {gross_loss:,.0f}")
    print(f"  Profit Factor:     {pf:.2f}")

    cum_pnls = []
    c = 0
    for d in daily_summaries:
        c += d['pnl']
        cum_pnls.append(c)
    peak = cum_pnls[0]
    max_dd = 0
    for cp in cum_pnls:
        peak = max(peak, cp)
        max_dd = max(max_dd, peak - cp)
    print(f"  Max Drawdown:      Rs {max_dd:,.0f}")

    daily_pnls = [d['pnl'] for d in daily_summaries if d['n_trades'] > 0]
    if len(daily_pnls) > 1:
        avg_d = np.mean(daily_pnls)
        std_d = np.std(daily_pnls, ddof=1)
        sharpe = (avg_d / std_d) * np.sqrt(252) if std_d > 0 else 0
        down_pnls = [p for p in daily_pnls if p < 0]
        downside = np.std(down_pnls, ddof=1) if len(down_pnls) > 1 else 1
        sortino = (avg_d / downside) * np.sqrt(252) if downside > 0 else 0
        print(f"  Sharpe Ratio:      {sharpe:.2f} (annualized)")
        print(f"  Sortino Ratio:     {sortino:.2f} (annualized)")

    vwap_agree = [t for t in all_trades
                  if t.get('vwap_agrees') == 1 and t.get('signal_type') in ('ENTRY', 'FLIP')]
    vwap_disagree = [t for t in all_trades
                     if t.get('vwap_agrees') == -1 and t.get('signal_type') in ('ENTRY', 'FLIP')]
    if vwap_agree or vwap_disagree:
        agree_pnl = sum(t['pnl_rs'] for t in vwap_agree)
        disagree_pnl = sum(t['pnl_rs'] for t in vwap_disagree)
        print(f"\n  -- VWAP Breach Analysis --")
        print(f"  VWAP agrees:       {len(vwap_agree)} trades, "
              f"PnL Rs {agree_pnl:+,.0f} "
              f"(avg Rs {agree_pnl/max(len(vwap_agree),1):+,.0f})")
        print(f"  VWAP disagrees:    {len(vwap_disagree)} trades, "
              f"PnL Rs {disagree_pnl:+,.0f} "
              f"(avg Rs {disagree_pnl/max(len(vwap_disagree),1):+,.0f})")

    print(f"\n{'=' * 110}")
