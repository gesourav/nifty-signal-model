import sys
import os
import time
import pandas as pd
import numpy as np
import joblib
import requests
import traceback
from datetime import datetime
from dotenv import find_dotenv, load_dotenv

# Load environment variables
load_dotenv(find_dotenv())

# Add path to your module
sys.path.insert(0, '/home/gesourav/myscripts/')
from options_signal_generator import process_new_day

# ============================================
# CONFIGURATION
# ============================================
today_date = datetime.now().strftime('%Y%m%d')

CSV_FILE_PATH = f"/home/gesourav/dailydata/{today_date}_nifty_iv_data.csv"
CHECK_INTERVAL = 15  # seconds (15s is safer for PythonAnywhere CPU quota)
START_TIME = "03:50"  # Market start time (UTC for PythonAnywhere)
END_TIME = "09:50"    # Market end time
LOT_SIZE = 65


# ============================================
# TELEGRAM FUNCTION
# ============================================
def telegram_bot_sendtext(bot_message):
    """Send message via Telegram with error handling and timeout."""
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
    """Escape special characters for Telegram MarkdownV2"""
    special_chars = ['_', '*', '[', ']', '(', ')', '~', '`', '>', '#', '+', '-', '=', '|', '{', '}', '.', '!']
    for char in special_chars:
        text = text.replace(char, f'\\{char}')
    return text


# ============================================
# LOAD MODEL (ONCE)
# ============================================
print("Loading V10 ML model artifacts...")
artifacts = joblib.load('/home/gesourav/saved_models/v10_model.pkl')
print("V10 model loaded successfully!")


# ============================================
# SIGNAL CONDITION — EDIT HERE TO CUSTOMISE
# ============================================
def should_alert(row):
    """
    Decide whether a signal row warrants a Telegram alert.

    Available columns:
        - final_signal        : 'BULLISH' / 'BEARISH' / 'NEUTRAL'
        - signal_confidence   : 'high' / 'normal' / 'none'
        - bull_prob           : float (0-1)
        - bear_prob           : float (0-1)
        - spot                : current Nifty spot price
    """
    signal = row.get('final_signal', 'NEUTRAL')
    confidence = row.get('signal_confidence', 'none')
    bull_prob = row.get('bull_prob', 0)
    bear_prob = row.get('bear_prob', 0)

    # NaN guard — probabilities can be NaN during warmup
    if pd.isna(bull_prob):
        bull_prob = 0.0
    if pd.isna(bear_prob):
        bear_prob = 0.0

    if signal == 'NEUTRAL':
        return False

    # ── EDIT THIS CONDITION ──
    return (
        ((signal == 'BULLISH' and (confidence == 'high' or bear_prob <= 0.1)) or (signal == 'BULLISH' and bear_prob <= 0.1 and bull_prob >= 0.6))
        or
        ((signal == 'BEARISH' and (confidence == 'high' or bull_prob <= 0.1)) or (signal == 'BEARISH' and bull_prob <= 0.1 and bear_prob >= 0.6))
    )


# ============================================
# TRADE RECOMMENDATION — FINDS EXACT STRIKES
# Accepts a DataFrame (no redundant CSV re-read)
# ============================================
def get_trade_recommendations(raw_df, spot, signal):
    """
    Use the raw option chain DataFrame to find exact strikes to trade.
    Returns dict with sell/hedge/straddle strikes and prices, or None.
    """
    try:
        df = raw_df.copy()
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])

        # Use the latest available snapshot
        latest_ts = df['Timestamp'].max()
        snap = df[df['Timestamp'] == latest_ts]
        all_strikes = sorted(df['strike'].unique())

        if signal == 'BULLISH':
            # Sell 2L next OTM PE below spot
            strikes_below = [s for s in all_strikes if s < spot]
            if not strikes_below:
                return None
            sell_strike = max(strikes_below)
            sell_rows = snap[(snap['strike'] == sell_strike) & (snap['type'] == 'PE')]
            sell_price = sell_rows['last_price'].iloc[0] if len(sell_rows) > 0 else None
            if sell_price is None:
                return None

            # Hedge: Buy 1L PE at ~half premium
            target_hedge = sell_price / 2
            pe_cands = snap[(snap['type'] == 'PE') & (snap['strike'] < sell_strike)].copy()
            hedge_strike, hedge_price = None, None
            if len(pe_cands) > 0:
                pe_cands['diff'] = (pe_cands['last_price'] - target_hedge).abs()
                best = pe_cands.loc[pe_cands['diff'].idxmin()]
                hedge_strike = best['strike']
                hedge_price = best['last_price']

            # Straddle: 2 strikes above sell strike (+100)
            straddle_strike = sell_strike + 100
            strad_ce = snap[(snap['strike'] == straddle_strike) & (snap['type'] == 'CE')]
            strad_pe = snap[(snap['strike'] == straddle_strike) & (snap['type'] == 'PE')]
            strad_ce_price = strad_ce['last_price'].iloc[0] if len(strad_ce) > 0 else None
            strad_pe_price = strad_pe['last_price'].iloc[0] if len(strad_pe) > 0 else None

            return {
                'sell_type': 'PE', 'sell_strike': sell_strike, 'sell_price': sell_price,
                'hedge_type': 'PE', 'hedge_strike': hedge_strike, 'hedge_price': hedge_price,
                'straddle_strike': straddle_strike,
                'strad_ce_price': strad_ce_price, 'strad_pe_price': strad_pe_price,
            }

        else:  # BEARISH
            # Sell 2L next OTM CE above spot
            strikes_above = [s for s in all_strikes if s > spot]
            if not strikes_above:
                return None
            sell_strike = min(strikes_above)
            sell_rows = snap[(snap['strike'] == sell_strike) & (snap['type'] == 'CE')]
            sell_price = sell_rows['last_price'].iloc[0] if len(sell_rows) > 0 else None
            if sell_price is None:
                return None

            # Hedge: Buy 1L CE at ~half premium
            target_hedge = sell_price / 2
            ce_cands = snap[(snap['type'] == 'CE') & (snap['strike'] > sell_strike)].copy()
            hedge_strike, hedge_price = None, None
            if len(ce_cands) > 0:
                ce_cands['diff'] = (ce_cands['last_price'] - target_hedge).abs()
                best = ce_cands.loc[ce_cands['diff'].idxmin()]
                hedge_strike = best['strike']
                hedge_price = best['last_price']

            # Straddle: 2 strikes below sell strike (-100)
            straddle_strike = sell_strike - 100
            strad_ce = snap[(snap['strike'] == straddle_strike) & (snap['type'] == 'CE')]
            strad_pe = snap[(snap['strike'] == straddle_strike) & (snap['type'] == 'PE')]
            strad_ce_price = strad_ce['last_price'].iloc[0] if len(strad_ce) > 0 else None
            strad_pe_price = strad_pe['last_price'].iloc[0] if len(strad_pe) > 0 else None

            return {
                'sell_type': 'CE', 'sell_strike': sell_strike, 'sell_price': sell_price,
                'hedge_type': 'CE', 'hedge_strike': hedge_strike, 'hedge_price': hedge_price,
                'straddle_strike': straddle_strike,
                'strad_ce_price': strad_ce_price, 'strad_pe_price': strad_pe_price,
            }

    except Exception as e:
        print(f"  Error getting trade reco: {e}")
        return None


def format_trade_msg(signal, reco):
    """Format the trade lines for the Telegram message."""
    lines = []
    st = reco['sell_type']
    lines.append(f"  SELL 2L {reco['sell_strike']:.0f} {st} @ {reco['sell_price']:.2f}")
    if reco['hedge_strike'] and reco['hedge_price']:
        lines.append(f"  BUY  1L {reco['hedge_strike']:.0f} {reco['hedge_type']} @ {reco['hedge_price']:.2f} (hedge)")
    ss = reco['straddle_strike']
    if reco['strad_ce_price']:
        lines.append(f"  SELL 1L {ss:.0f} CE @ {reco['strad_ce_price']:.2f} (straddle)")
    if reco['strad_pe_price']:
        lines.append(f"  SELL 1L {ss:.0f} PE @ {reco['strad_pe_price']:.2f} (straddle)")
    return "\n".join(lines)


def format_trade_summary_short(reco):
    """One-liner summary of an existing trade for continuation messages."""
    st = reco['sell_type']
    parts = [f"Sell {reco['sell_strike']:.0f} {st}"]
    if reco['hedge_strike']:
        parts.append(f"Hedge {reco['hedge_strike']:.0f} {reco['hedge_type']}")
    parts.append(f"Straddle {reco['straddle_strike']:.0f}")
    return " + ".join(parts)


# ============================================
# SIGNAL CHECK FUNCTION
# ============================================
def check_and_send_signal(csv_path, last_signal_ts, last_direction, last_reco):
    """
    Process CSV, find the LATEST signal, send Telegram if it's new.

    Tracks signals by timestamp (not row index) so we never miss or
    duplicate, even if multiple rows arrive between checks.

    Returns: (last_signal_ts, last_direction, last_reco)
    """
    try:
        result_df = process_new_day(csv_path, artifacts, verbose=False)

        if result_df is None or result_df.empty:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] No data in result_df")
            return last_signal_ts, last_direction, last_reco

        # ── Find ALL signals generated so far today ──
        all_signals = result_df[result_df['final_signal'] != 'NEUTRAL']

        if all_signals.empty:
            # No signals yet — just log latest probabilities
            last_row = result_df.iloc[-1]
            bp = last_row.get('bull_prob', 0)
            brp = last_row.get('bear_prob', 0)
            if pd.isna(bp): bp = 0.0
            if pd.isna(brp): brp = 0.0
            print(f"[{datetime.now().strftime('%H:%M:%S')}] No signals yet - "
                  f"P(bull): {bp:.2%}, P(bear): {brp:.2%}")
            return last_signal_ts, last_direction, last_reco

        # ── Get the LATEST signal ──
        latest_signal = all_signals.iloc[-1]
        signal_ts = pd.to_datetime(latest_signal['timestamp'])

        # ── Already sent this signal? Skip ──
        if last_signal_ts is not None and signal_ts <= last_signal_ts:
            last_row = result_df.iloc[-1]
            bp = last_row.get('bull_prob', 0)
            brp = last_row.get('bear_prob', 0)
            if pd.isna(bp): bp = 0.0
            if pd.isna(brp): brp = 0.0
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Holding: {last_direction} - "
                  f"P(bull): {bp:.2%}, P(bear): {brp:.2%}")
            return last_signal_ts, last_direction, last_reco

        # ── New signal found — check alert criteria ──
        if not should_alert(latest_signal):
            signal = latest_signal.get('final_signal', 'NEUTRAL')
            conf = latest_signal.get('signal_confidence', 'none')
            bp = latest_signal.get('bull_prob', 0)
            brp = latest_signal.get('bear_prob', 0)
            if pd.isna(bp): bp = 0.0
            if pd.isna(brp): brp = 0.0
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Signal {signal} ({conf}) "
                  f"below alert threshold - P(bull): {bp:.2%}, P(bear): {brp:.2%}")
            # Update timestamp so we don't re-check this signal
            return signal_ts, last_direction, last_reco

        # ── Signal qualifies for alert ──
        signal_value = latest_signal['final_signal']
        confidence = latest_signal['signal_confidence']
        bull_prob = latest_signal.get('bull_prob', 0)
        bear_prob = latest_signal.get('bear_prob', 0)
        spot = latest_signal.get('spot', 0)
        if pd.isna(bull_prob): bull_prob = 0.0
        if pd.isna(bear_prob): bear_prob = 0.0

        # ── SAME direction as previous → CONTINUATION ──
        if last_direction == signal_value and last_reco is not None:
            alert_msg = (
                f"✅ CONTINUE HOLDING ✅\n"
                f"Signal: {signal_value} (same)\n"
                f"Confidence: {confidence}\n"
                f"Spot: {spot:.2f}\n\n"
                f"ACTION: Hold existing positions\n"
                f"P(bull): {bull_prob:.2%} | P(bear): {bear_prob:.2%}\n"
            )
            print(f"\n{'='*50}")
            print(alert_msg)
            print(f"{'='*50}\n")

            escaped_msg = escape_markdown(alert_msg)
            response = telegram_bot_sendtext(escaped_msg)
            print(f"Telegram response: {response}")

            return signal_ts, last_direction, last_reco

        # ── DIFFERENT direction (or first signal) → NEW TRADE ──
        # Read raw CSV ONCE for trade recommendations
        raw_df = pd.read_csv(csv_path)
        reco = get_trade_recommendations(raw_df, spot, signal_value)

        if last_direction is not None and last_direction != signal_value:
            # Direction reversal — exit old + enter new
            header = f"🔄 SIGNAL REVERSAL 🔄\nEXIT previous {last_direction} positions!\n\n"
        else:
            # First signal of the day
            header = f"🚨 NEW TRADE ALERT 🚨\n\n"

        trade_lines = ""
        if reco:
            trade_lines = (
                f"TRADE:\n"
                f"{format_trade_msg(signal_value, reco)}\n\n"
            )
        else:
            trade_lines = "TRADE: Could not determine strikes\n\n"

        alert_msg = (
            f"{header}"
            f"Signal: {signal_value} | Confidence: {confidence}\n"
            f"Spot: {spot:.2f}\n\n"
            f"{trade_lines}"
            f"P(bull): {bull_prob:.2%} | P(bear): {bear_prob:.2%}\n"
        )

        print(f"\n{'='*50}")
        print(alert_msg)
        print(f"{'='*50}\n")

        escaped_msg = escape_markdown(alert_msg)
        response = telegram_bot_sendtext(escaped_msg)
        print(f"Telegram response: {response}")

        return signal_ts, signal_value, reco

    except FileNotFoundError:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] CSV not found yet: {csv_path}")
        return last_signal_ts, last_direction, last_reco
    except Exception as e:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")
        traceback.print_exc()
        return last_signal_ts, last_direction, last_reco


# ============================================
# MAIN LOOP
# ============================================
def main():
    print(f"\n🚀 Starting ML Signal Monitor (V10)")
    print(f"📁 CSV File: {CSV_FILE_PATH}")
    print(f"⏱️  Check Interval: {CHECK_INTERVAL} seconds")
    print(f"🕐 Trading Hours: {START_TIME} - {END_TIME}")
    print(f"📦 Lot Size: {LOT_SIZE}")
    print("-" * 50)

    last_signal_ts = None    # timestamp of last signal we processed
    last_direction = None    # tracks current active trade direction
    last_reco = None         # tracks current active trade strikes

    while True:
        current_time = datetime.now().strftime("%H:%M")

        if START_TIME <= current_time <= END_TIME:
            last_signal_ts, last_direction, last_reco = check_and_send_signal(
                CSV_FILE_PATH, last_signal_ts, last_direction, last_reco
            )
        else:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Outside trading hours. Exiting...")
            break

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()