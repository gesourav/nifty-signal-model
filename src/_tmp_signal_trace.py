"""Trace V14 signals on test days and check if they were profitable."""
import sys, os
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intraday_engine_v14 import load_artifacts, process_day

DATA_DIR = (
    '/Users/souravsmacbook/Desktop/python_projects/fin/'
    'algo_trading/daily_data/all_intraday_data'
)

artifacts = load_artifacts()


def trace_days(test_days):
    """Run V14 engine on a dict of {date: description} and trace signals."""
    total_pnl = 0
    total_signals = 0
    wins = 0
    losses = 0

    for date_str, description in test_days.items():
        csv_path = os.path.join(DATA_DIR, f'{date_str}_nifty_iv_data.csv')
        if not os.path.exists(csv_path):
            print(f"\n--- {date_str}: FILE NOT FOUND ---")
            continue

        result = process_day(csv_path, artifacts, verbose=False)
        if result is None:
            print(f"\n--- {date_str}: PROCESSING FAILED ---")
            continue

        df = result['result_df']
        signals = result['signals']

        print(f"\n{'='*72}")
        print(f"  {date_str}  |  DTE={result['dte']}  |  "
              f"Regime={result['regime']}({result['regime_score']:+.0f})  |  "
              f"IV=P{result['iv_percentile']:.0f}  |  "
              f"Straddle vs Baseline={result['straddle_vs_baseline']:+.0%}")
        print(f"  Description: {description}")
        print(f"  Spot: open={df['spot'].iloc[0]:.0f}  close={df['spot'].iloc[-1]:.0f}  "
              f"move={df['spot'].iloc[-1] - df['spot'].iloc[0]:+.0f}")
        print(f"{'='*72}")

        v13_signals = df[df['final_signal'] != 'NEUTRAL']
        print(f"\n  V13 signals (before regime filter): {len(v13_signals)}")
        if len(v13_signals) > 0:
            for idx, row in v13_signals.iterrows():
                ts = pd.to_datetime(row['timestamp']).strftime('%H:%M')
                regime_at = row.get('regime', '?')
                score_at = row.get('regime_score', 0)
                v14 = row.get('v14_signal', 'NO TRADE')
                print(f"    {ts}  {row['final_signal']:<8s}  conf={row['signal_confidence']:<6s}  "
                      f"regime={regime_at}({score_at:+.0f})  "
                      f"-> V14: {v14}")

        print(f"\n  V14 sell signals (would reach Telegram): {len(signals)}")

        if len(signals) == 0:
            if len(v13_signals) > 0:
                print(f"  -> {len(v13_signals)} V13 signals SUPPRESSED by regime filter")
            else:
                print(f"  -> No signals at all")

            rh = result['regime_history']
            print(f"\n  Regime timeline ({len(rh)} phases, showing >=10min):")
            for phase in rh:
                s = pd.to_datetime(phase['start']).strftime('%H:%M')
                e = pd.to_datetime(phase['end']).strftime('%H:%M')
                dur = (pd.to_datetime(phase['end']) - pd.to_datetime(phase['start'])).total_seconds() / 60
                if dur >= 10:
                    print(f"    {s} -> {e}  ({dur:.0f}min)  {phase['regime']}")
            continue

        raw_df = pd.read_csv(csv_path)
        raw_df['Timestamp'] = pd.to_datetime(raw_df['Timestamp'])
        all_strikes = sorted(raw_df['strike'].unique())

        for sig_idx, (_, sig_row) in enumerate(signals.iterrows()):
            sig_ts = pd.to_datetime(sig_row['timestamp'])
            sig_time = sig_ts.strftime('%H:%M')
            v14_signal = sig_row['v14_signal']
            spot_at_signal = sig_row['spot']
            regime_at = sig_row.get('regime', '?')
            score_at = sig_row.get('regime_score', 0)
            conf = sig_row.get('signal_confidence', '?')
            bull_p = sig_row.get('bull_prob', 0)
            bear_p = sig_row.get('bear_prob', 0)

            print(f"\n  --- Signal {sig_idx+1}: {v14_signal} at {sig_time} ---")
            print(f"  Spot: {spot_at_signal:.2f}")
            print(f"  Regime: {regime_at} ({score_at:+.0f})")
            print(f"  Confidence: {conf}")
            print(f"  P(bull)={bull_p:.3f}, P(bear)={bear_p:.3f}")

            snap = raw_df[raw_df['Timestamp'] == raw_df['Timestamp'].unique()[
                np.argmin(np.abs(raw_df['Timestamp'].unique() - sig_ts))
            ]]

            sell_strike = None
            entry_price = None
            opt_type = None

            if v14_signal == 'SELL PE':
                opt_type = 'PE'
                strikes_below = [s for s in all_strikes if s < spot_at_signal]
                if strikes_below:
                    sell_strike = max(strikes_below)
                    sell_rows = snap[(snap['strike'] == sell_strike) & (snap['type'] == 'PE')]
                    if len(sell_rows) > 0:
                        entry_price = sell_rows['last_price'].iloc[0]
                        print(f"  Trade: SELL {sell_strike:.0f} PE @ {entry_price:.2f}")

            elif v14_signal == 'SELL CE':
                opt_type = 'CE'
                strikes_above = [s for s in all_strikes if s > spot_at_signal]
                if strikes_above:
                    sell_strike = min(strikes_above)
                    sell_rows = snap[(snap['strike'] == sell_strike) & (snap['type'] == 'CE')]
                    if len(sell_rows) > 0:
                        entry_price = sell_rows['last_price'].iloc[0]
                        print(f"  Trade: SELL {sell_strike:.0f} CE @ {entry_price:.2f}")

            if sell_strike is None or entry_price is None:
                print(f"  Could not determine trade details.")
                continue

            future_data = raw_df[
                (raw_df['strike'] == sell_strike) &
                (raw_df['type'] == opt_type) &
                (raw_df['Timestamp'] >= sig_ts)
            ].sort_values('Timestamp')

            future_spot_df = df[pd.to_datetime(df['timestamp']) >= sig_ts]

            if len(future_data) == 0:
                print(f"  No future data for this strike.")
                continue

            checkpoints = [30, 60, 90]
            print(f"\n  {'Time':>8s}  {'Option':>8s}  {'PnL/lot':>10s}  {'Spot':>10s}  {'Spot Move':>10s}")
            print(f"  {'-'*8}  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}")

            for mins in checkpoints:
                target_ts = sig_ts + pd.Timedelta(minutes=mins)
                closest_idx = np.argmin(np.abs(future_data['Timestamp'] - target_ts))
                closest = future_data.iloc[closest_idx]

                if abs((closest['Timestamp'] - target_ts).total_seconds()) < 300:
                    opt_price = closest['last_price']
                    pnl_per_lot = (entry_price - opt_price) * 75

                    spot_future = future_spot_df[
                        pd.to_datetime(future_spot_df['timestamp']) <= closest['Timestamp']
                    ]
                    spot_now = spot_future['spot'].iloc[-1] if len(spot_future) > 0 else np.nan
                    spot_move = spot_now - spot_at_signal

                    print(f"  +{mins:>3d}min  {opt_price:>8.2f}  {pnl_per_lot:>+10.0f}  "
                          f"{spot_now:>10.0f}  {spot_move:>+10.0f}")

            eod = future_data.iloc[-1]
            eod_price = eod['last_price']
            eod_pnl = (entry_price - eod_price) * 75
            eod_spot = future_spot_df['spot'].iloc[-1] if len(future_spot_df) > 0 else np.nan
            eod_move = eod_spot - spot_at_signal
            eod_time = eod['Timestamp'].strftime('%H:%M')
            print(f"  {'EOD':>7s}  {eod_price:>8.2f}  {eod_pnl:>+10.0f}  "
                  f"{eod_spot:>10.0f}  {eod_move:>+10.0f}  ({eod_time})")

            winner = "WIN" if eod_pnl > 0 else "LOSS"
            print(f"\n  Result: {winner} -- "
                  f"Entry {entry_price:.2f} -> Exit {eod_price:.2f} = "
                  f"{eod_pnl:+,.0f} per lot")

            total_pnl += eod_pnl
            total_signals += 1
            if eod_pnl > 0:
                wins += 1
            else:
                losses += 1

    print(f"\n\n{'='*72}")
    print(f"  GRAND SUMMARY")
    print(f"{'='*72}")
    print(f"  Total V14 signals: {total_signals}")
    print(f"  Wins: {wins}  |  Losses: {losses}  |  "
          f"Win rate: {wins/(total_signals or 1)*100:.0f}%")
    print(f"  Total PnL (per lot): {total_pnl:+,.0f}")
    print(f"{'='*72}")


if __name__ == '__main__':
    test_days = {
        '20260318': 'Mar 18 — trendy day',
        '20260311': 'Mar 11 — Just kept falling',
        '20260304': 'Mar 04 — trendy day',
        '20260225': 'Feb 25 — trendy day',
        '20260218': 'Feb 18 — trendy day',
    }
    trace_days(test_days)
