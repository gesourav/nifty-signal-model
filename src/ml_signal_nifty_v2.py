"""
ML Signal Monitor V2 — V14 Engine (Regime-Aware Telegram Alerts)
================================================================
Runs on PythonAnywhere in a loop, processes live CSV through the V14 engine,
and sends Telegram alerts for sell signals.

Key differences from V1 (V10-based):
  - Uses V14 engine (regime detection + V13 direction model)
  - Suppresses all sell alerts when regime = BUYER
  - Sends "REGIME SHIFT" warning when market flips from SELLER to BUYER
  - Telegram messages include regime status, IV percentile, straddle info

Deploy: copy this file + intraday_engine_v14.py + options_signal_generator_v13.py
        to PythonAnywhere along with v13_model.pkl and historical_baseline.pkl.
"""

import os
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intraday_engine_v14 import load_artifacts, process_day

# ============================================
# CONFIGURATION
# ============================================
today_date = datetime.now().strftime('%Y%m%d')

CSV_FILE_PATH = f"/home/gesourav/dailydata/{today_date}_nifty_iv_data.csv"
V13_MODEL_PATH = "/home/gesourav/saved_models/v13_model.pkl"
BASELINE_PATH = "/home/gesourav/saved_models/historical_baseline.pkl"

CHECK_INTERVAL = 15
START_TIME = "03:50"
END_TIME = "09:50"
LOT_SIZE = 65


# ============================================
# TELEGRAM
# ============================================
def telegram_bot_sendtext(bot_message):
    try:
        bot_token = os.getenv("BOT_TOKEN_INDEX")
        bot_chatID = os.getenv("BOT_CHATID")
        send_text = (
            "https://api.telegram.org/bot"
            + bot_token
            + "/sendMessage?chat_id="
            + bot_chatID
            + "&parse_mode=MarkdownV2&text="
            + bot_message
        )
        response = requests.get(send_text, timeout=10)
        return response.json()
    except Exception as e:
        print(f"  Telegram send failed: {e}")
        return {"ok": False, "error": str(e)}


def escape_markdown(text):
    special_chars = [
        '_', '*', '[', ']', '(', ')', '~', '`', '>', '#',
        '+', '-', '=', '|', '{', '}', '.', '!',
    ]
    for char in special_chars:
        text = text.replace(char, f'\\{char}')
    return text


# ============================================
# LOAD ARTIFACTS
# ============================================
print("Loading V14 artifacts (V13 model + baseline) ...")
artifacts = load_artifacts(
    v13_model_path=V13_MODEL_PATH,
    baseline_path=BASELINE_PATH,
)
if artifacts.get('v13') is not None:
    print("V13 model loaded.")
else:
    print("WARNING: V13 model not found — regime-only mode.")
if artifacts.get('baseline') is not None:
    print("Historical baseline loaded.")
else:
    print("WARNING: Baseline not found — no historical comparison.")


# ============================================
# TRADE RECOMMENDATION
# ============================================
def get_trade_recommendations(raw_df, spot, v14_signal):
    """Find exact strikes for the sell recommendation."""
    try:
        df = raw_df.copy()
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        latest_ts = df['Timestamp'].max()
        snap = df[df['Timestamp'] == latest_ts]
        all_strikes = sorted(df['strike'].unique())

        if v14_signal == 'SELL PE':
            strikes_below = [s for s in all_strikes if s < spot]
            if not strikes_below:
                return None
            sell_strike = max(strikes_below)
            sell_rows = snap[
                (snap['strike'] == sell_strike) & (snap['type'] == 'PE')
            ]
            sell_price = (
                sell_rows['last_price'].iloc[0] if len(sell_rows) > 0 else None
            )
            if sell_price is None:
                return None
            return {
                'action': 'SELL PE',
                'sell_strike': sell_strike,
                'sell_price': sell_price,
            }

        elif v14_signal == 'SELL CE':
            strikes_above = [s for s in all_strikes if s > spot]
            if not strikes_above:
                return None
            sell_strike = min(strikes_above)
            sell_rows = snap[
                (snap['strike'] == sell_strike) & (snap['type'] == 'CE')
            ]
            sell_price = (
                sell_rows['last_price'].iloc[0] if len(sell_rows) > 0 else None
            )
            if sell_price is None:
                return None
            return {
                'action': 'SELL CE',
                'sell_strike': sell_strike,
                'sell_price': sell_price,
            }

    except Exception as e:
        print(f"  Error getting trade reco: {e}")
    return None


# ============================================
# SIGNAL CHECK
# ============================================
def check_and_send_signal(
    csv_path, last_signal_ts, last_direction, last_reco, last_regime,
):
    try:
        result = process_day(csv_path, artifacts, verbose=False)

        if result is None:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] No data")
            return last_signal_ts, last_direction, last_reco, last_regime

        df = result['result_df']
        regime = result['regime']
        regime_score = result['regime_score']
        signals_df = result['signals']

        # --- Regime shift warning ---
        if (
            last_regime == 'SELLER'
            and regime == 'BUYER'
        ):
            shift_msg = (
                f"REGIME SHIFT: SELLER -> BUYER\n"
                f"Score: {regime_score:+.0f}\n"
                f"ATM Straddle: {result['atm_straddle_premium']:.2f}\n"
                f"IV Percentile: P{result.get('iv_percentile', 0):.0f}\n\n"
                f"ACTION: Consider exiting selling positions"
            )
            print(f"\n{'='*50}\n{shift_msg}\n{'='*50}")
            telegram_bot_sendtext(escape_markdown(shift_msg))

        # --- No signals ---
        if signals_df is None or len(signals_df) == 0:
            last_row = df.iloc[-1]
            bp = last_row.get('bull_prob', 0)
            brp = last_row.get('bear_prob', 0)
            if pd.isna(bp):
                bp = 0.0
            if pd.isna(brp):
                brp = 0.0
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] "
                f"Regime={regime}({regime_score:+.0f}) "
                f"No V14 signals — "
                f"P(bull): {bp:.2%}, P(bear): {brp:.2%}"
            )
            return last_signal_ts, last_direction, last_reco, regime

        # --- Latest signal ---
        latest = signals_df.iloc[-1]
        signal_ts = pd.to_datetime(latest['timestamp'])

        if last_signal_ts is not None and signal_ts <= last_signal_ts:
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] "
                f"Regime={regime}({regime_score:+.0f}) "
                f"Holding: {last_direction}"
            )
            return last_signal_ts, last_direction, last_reco, regime

        v14_signal = latest['v14_signal']
        spot = latest.get('spot', 0)
        confidence = latest.get('signal_confidence', 'none')
        bull_prob = latest.get('bull_prob', 0)
        bear_prob = latest.get('bear_prob', 0)
        if pd.isna(bull_prob):
            bull_prob = 0.0
        if pd.isna(bear_prob):
            bear_prob = 0.0

        # --- Same direction continuation ---
        if last_direction == v14_signal and last_reco is not None:
            cont_msg = (
                f"CONTINUE HOLDING\n"
                f"Signal: {v14_signal}\n"
                f"Regime: {regime} ({regime_score:+.0f})\n"
                f"Spot: {spot:.2f}\n"
                f"P(bull): {bull_prob:.2%} | P(bear): {bear_prob:.2%}\n"
            )
            print(f"\n{'='*50}\n{cont_msg}\n{'='*50}")
            telegram_bot_sendtext(escape_markdown(cont_msg))
            return signal_ts, last_direction, last_reco, regime

        # --- New or reversed signal ---
        raw_df = pd.read_csv(csv_path)
        reco = get_trade_recommendations(raw_df, spot, v14_signal)

        if last_direction is not None and last_direction != v14_signal:
            header = (
                f"SIGNAL REVERSAL\n"
                f"EXIT previous {last_direction} positions!\n\n"
            )
        else:
            header = "NEW TRADE ALERT\n\n"

        trade_lines = ""
        if reco:
            trade_lines = (
                f"TRADE: {reco['action']} "
                f"{reco['sell_strike']:.0f} @ {reco['sell_price']:.2f}\n\n"
            )
        else:
            trade_lines = "TRADE: Could not determine strikes\n\n"

        straddle_str = f"{result['atm_straddle_premium']:.2f}"
        iv_pct_str = f"P{result.get('iv_percentile', 0):.0f}"

        alert_msg = (
            f"{header}"
            f"Signal: {v14_signal} | Confidence: {confidence}\n"
            f"Regime: {regime} ({regime_score:+.0f})\n"
            f"Spot: {spot:.2f}\n\n"
            f"{trade_lines}"
            f"ATM Straddle: {straddle_str} | IV: {iv_pct_str}\n"
            f"P(bull): {bull_prob:.2%} | P(bear): {bear_prob:.2%}\n"
        )

        print(f"\n{'='*50}\n{alert_msg}\n{'='*50}")
        telegram_bot_sendtext(escape_markdown(alert_msg))

        return signal_ts, v14_signal, reco, regime

    except FileNotFoundError:
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] "
            f"CSV not found: {csv_path}"
        )
        return last_signal_ts, last_direction, last_reco, last_regime
    except Exception as e:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")
        traceback.print_exc()
        return last_signal_ts, last_direction, last_reco, last_regime


# ============================================
# MAIN LOOP
# ============================================
def main():
    print(f"\nStarting ML Signal Monitor V2 (V14 Engine)")
    print(f"CSV: {CSV_FILE_PATH}")
    print(f"Interval: {CHECK_INTERVAL}s")
    print(f"Hours: {START_TIME} - {END_TIME}")
    print("-" * 50)

    last_signal_ts = None
    last_direction = None
    last_reco = None
    last_regime = None

    while True:
        current_time = datetime.now().strftime("%H:%M")

        if START_TIME <= current_time <= END_TIME:
            (
                last_signal_ts,
                last_direction,
                last_reco,
                last_regime,
            ) = check_and_send_signal(
                CSV_FILE_PATH,
                last_signal_ts,
                last_direction,
                last_reco,
                last_regime,
            )
        else:
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] "
                "Outside trading hours. Exiting..."
            )
            break

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()
