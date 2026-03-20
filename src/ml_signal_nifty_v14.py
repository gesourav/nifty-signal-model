"""
V14 Live Signal Monitor — Telegram Alerts
==========================================
Polls the live CSV every 15 seconds, runs V14 engine, and sends
Telegram alerts for ENTRY, STOP_EXIT, and FLIP signals.

Deployment (PythonAnywhere):
  Files in /home/gesourav/myscripts/:
    ml_signal_nifty_v14.py, intraday_engine_v14.py, options_signal_generator_v13.py
  Models in /home/gesourav/saved_models/:
    v13_model.pkl, historical_baseline.pkl
  Task: python3 /home/gesourav/myscripts/ml_signal_nifty_v14.py
"""
import sys
import os
import time
import traceback
from datetime import datetime

import pandas as pd
import numpy as np
import requests
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

# ============================================
# CONFIGURATION — UPDATE THESE FOR YOUR SETUP
# ============================================
SCRIPTS_DIR = "/home/gesourav/myscripts"
DATA_DIR = "/home/gesourav/dailydata"
MODELS_DIR = "/home/gesourav/saved_models"

sys.path.insert(0, SCRIPTS_DIR)

today_date = datetime.now().strftime('%Y%m%d')
CSV_FILE_PATH = os.path.join(DATA_DIR, f"{today_date}_nifty_iv_data.csv")

CHECK_INTERVAL = 15
START_TIME = "03:50"   # UTC on PythonAnywhere (= 09:20 IST)
END_TIME = "09:50"     # UTC on PythonAnywhere (= 15:20 IST)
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
        '_', '*', '[', ']', '(', ')', '~', '`',
        '>', '#', '+', '-', '=', '|', '{', '}', '.', '!',
    ]
    for char in special_chars:
        text = text.replace(char, f'\\{char}')
    return text


# ============================================
# LOAD V14 ARTIFACTS (ONCE)
# ============================================
from intraday_engine_v14 import load_artifacts, process_day

print("Loading V14 artifacts (V13 model + baseline)...")
artifacts = load_artifacts(
    v13_model_path=os.path.join(MODELS_DIR, 'v13_model.pkl'),
    baseline_path=os.path.join(MODELS_DIR, 'historical_baseline.pkl'),
)
print("V14 artifacts loaded successfully!")


# ============================================
# TRADE RECOMMENDATION — FINDS EXACT STRIKES
# ============================================
def get_sell_strike(csv_path, spot, v14_signal):
    """Find the nearest OTM strike to sell."""
    try:
        df = pd.read_csv(csv_path)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        all_strikes = sorted(df['strike'].unique())
        latest_ts = df['Timestamp'].max()
        snap = df[df['Timestamp'] == latest_ts]

        if v14_signal == 'SELL PE':
            strikes_below = [s for s in all_strikes if s < spot]
            if not strikes_below:
                return None
            strike = max(strikes_below)
            rows = snap[(snap['strike'] == strike) & (snap['type'] == 'PE')]
            price = rows['last_price'].iloc[0] if len(rows) > 0 else None
            return {'strike': strike, 'type': 'PE', 'price': price}

        elif v14_signal == 'SELL CE':
            strikes_above = [s for s in all_strikes if s > spot]
            if not strikes_above:
                return None
            strike = min(strikes_above)
            rows = snap[(snap['strike'] == strike) & (snap['type'] == 'CE')]
            price = rows['last_price'].iloc[0] if len(rows) > 0 else None
            return {'strike': strike, 'type': 'CE', 'price': price}

    except Exception as e:
        print(f"  Error finding strike: {e}")
    return None


# ============================================
# SIGNAL CHECK + ALERT
# ============================================
def check_and_send_signals(csv_path, sent_signal_times):
    """
    Run V14 on the current CSV, detect new signals, send Telegram.

    V14 internally handles position tracking and stop loss.
    We just need to detect signals we haven't sent yet.

    Returns updated sent_signal_times set.
    """
    try:
        output = process_day(csv_path, artifacts, verbose=False)
        if output is None:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] No data from V14")
            return sent_signal_times

        result_df = output['result_df']
        signals_df = output['signals']
        morning_call = output.get('morning_call', {})
        regime = output.get('regime', 'MIXED')

        if result_df is None or len(result_df) == 0:
            return sent_signal_times

        last_row = result_df.iloc[-1]
        pos_state = last_row.get('position_state', 'FLAT')
        adverse = last_row.get('adverse_from_entry', np.nan)
        vwap = last_row.get('vwap_breach', 'MIXED')
        top_p = last_row.get('top_prob', 0)
        bot_p = last_row.get('bottom_prob', 0)
        if pd.isna(top_p):
            top_p = 0
        if pd.isna(bot_p):
            bot_p = 0

        if len(signals_df) == 0:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                  f"No signals | {regime} | {pos_state} | "
                  f"VWAP:{vwap} | top={top_p:.3f} bot={bot_p:.3f}")
            return sent_signal_times

        new_signals = []
        for _, sig in signals_df.iterrows():
            sig_ts = str(sig['timestamp'])
            if sig_ts not in sent_signal_times:
                new_signals.append(sig)

        if not new_signals:
            adv_str = f" adv={adverse:+.0f}" if not np.isnan(adverse) else ""
            print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                  f"Holding | {pos_state}{adv_str} | {regime} | "
                  f"VWAP:{vwap} | top={top_p:.3f} bot={bot_p:.3f}")
            return sent_signal_times

        for sig in new_signals:
            sig_ts = str(sig['timestamp'])
            sig_type = sig.get('signal_type', '')
            v14_sig = sig['v14_signal']
            sig_spot = sig['spot']
            sig_top = sig.get('top_prob', 0)
            sig_bot = sig.get('bottom_prob', 0)
            sig_vwap = sig.get('vwap_breach', '')
            sig_va = sig.get('vwap_agrees', np.nan)
            ts_display = pd.to_datetime(sig_ts).strftime('%H:%M')

            if pd.isna(sig_top):
                sig_top = 0
            if pd.isna(sig_bot):
                sig_bot = 0

            if sig_type in ('ENTRY', 'FLIP'):
                reco = get_sell_strike(csv_path, sig_spot, v14_sig)

                if sig_type == 'FLIP':
                    header = "SIGNAL REVERSAL\n"
                else:
                    header = "NEW TRADE ALERT\n"

                trade_line = ""
                if reco and reco['price']:
                    premium_rs = reco['price'] * LOT_SIZE
                    trade_line = (
                        f"\nTRADE: SELL {reco['strike']:.0f} {reco['type']} "
                        f"@ {reco['price']:.1f} "
                        f"(1L = Rs {premium_rs:,.0f})\n"
                    )
                else:
                    trade_line = f"\nTRADE: {v14_sig} (check strikes)\n"

                va_str = ''
                if not (isinstance(sig_va, float) and np.isnan(sig_va)):
                    va_str = (
                        'VWAP confirms' if sig_va > 0
                        else 'VWAP disagrees' if sig_va < 0
                        else 'VWAP neutral'
                    )

                alert_msg = (
                    f"{header}"
                    f"Signal: {v14_sig} [{sig_type}]\n"
                    f"Time: {ts_display} | Spot: {sig_spot:.0f}\n"
                    f"Regime: {regime}\n"
                    f"{trade_line}"
                    f"P(top)={sig_top:.3f} P(bot)={sig_bot:.3f}\n"
                )
                if va_str:
                    alert_msg += f"{va_str} ({sig_vwap})\n"
                alert_msg += f"Stop: 75pt adverse = EXIT\n"

            elif sig_type == 'STOP_EXIT':
                adv = sig.get('adverse_from_entry', 0)
                if pd.isna(adv):
                    adv = 0

                alert_msg = (
                    f"STOP EXIT\n"
                    f"Time: {ts_display} | Spot: {sig_spot:.0f}\n"
                    f"Adverse: {adv:.0f} pts\n"
                    f"Regime: {regime}\n"
                    f"\nACTION: Exit position, go FLAT\n"
                    f"Waiting for next quality entry...\n"
                )
            else:
                alert_msg = (
                    f"V14 Signal: {v14_sig} [{sig_type}]\n"
                    f"Time: {ts_display} | Spot: {sig_spot:.0f}\n"
                )

            print(f"\n{'=' * 50}")
            print(alert_msg)
            print(f"{'=' * 50}\n")

            escaped_msg = escape_markdown(alert_msg)
            response = telegram_bot_sendtext(escaped_msg)
            print(f"Telegram response: {response}")

            sent_signal_times.add(sig_ts)

        return sent_signal_times

    except FileNotFoundError:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] CSV not found: {csv_path}")
        return sent_signal_times
    except Exception as e:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Error: {e}")
        traceback.print_exc()
        return sent_signal_times


# ============================================
# STARTUP MORNING CALL
# ============================================
def send_morning_call(csv_path):
    """Send morning call once enough data is available."""
    try:
        output = process_day(csv_path, artifacts, verbose=False)
        if output is None:
            return False

        mc = output.get('morning_call', {})
        regime = output.get('regime', 'MIXED')
        bias = mc.get('bias', 'NEUTRAL')
        conf = mc.get('confidence', 'LOW')
        reasons = mc.get('reasons', [])

        if conf == 'LOW':
            return False

        alert_msg = (
            f"MORNING CALL\n"
            f"Bias: {bias} ({conf})\n"
            f"Regime: {regime}\n\n"
        )
        for r in reasons:
            alert_msg += f"  {r}\n"

        print(f"\n{'=' * 50}")
        print(alert_msg)
        print(f"{'=' * 50}\n")

        escaped_msg = escape_markdown(alert_msg)
        response = telegram_bot_sendtext(escaped_msg)
        print(f"Telegram response: {response}")
        return True

    except Exception:
        return False


# ============================================
# MAIN LOOP
# ============================================
def main():
    print(f"\nStarting V14 Signal Monitor")
    print(f"CSV: {CSV_FILE_PATH}")
    print(f"Interval: {CHECK_INTERVAL}s")
    print(f"Hours: {START_TIME} - {END_TIME} (UTC)")
    print(f"Lot Size: {LOT_SIZE}")
    print(f"Stop: 75pt adverse")
    print("-" * 50)

    sent_signal_times = set()
    morning_call_sent = False
    morning_call_attempts = 0

    while True:
        current_time = datetime.now().strftime("%H:%M")

        if current_time < START_TIME:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                  f"Before market hours, waiting...")
            time.sleep(60)
            continue

        if current_time > END_TIME:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                  f"Market closed. Exiting.")
            break

        if not morning_call_sent and morning_call_attempts < 10:
            morning_call_attempts += 1
            if os.path.exists(CSV_FILE_PATH):
                morning_call_sent = send_morning_call(CSV_FILE_PATH)
                if morning_call_sent:
                    print("Morning call sent successfully.")

        sent_signal_times = check_and_send_signals(
            CSV_FILE_PATH, sent_signal_times,
        )

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()
