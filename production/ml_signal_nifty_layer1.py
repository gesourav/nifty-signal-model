"""
Layer1 Live Signal Monitor — Telegram Alerts
=============================================
Fires ONE morning regime call once 10:30 IST data is available,
then monitors for 75-pt stop or EOD exit at 15:05 IST.

Deployment (PythonAnywhere):
  /home/gesourav/myscripts/
      ml_signal_nifty_layer1.py     ← this file
      layer1_engine.py              ← self-contained feature + inference engine
  /home/gesourav/saved_models/
      layer1_v1.pkl

  PythonAnywhere Task (Tasks tab):
      Time    : 04:55 UTC  (= 10:25 IST)   Daily
      Command : python3.11 /home/gesourav/myscripts/ml_signal_nifty_layer1.py
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

# ── Paths (PythonAnywhere) ────────────────────────────────────────────────────
SCRIPTS_DIR = "/home/gesourav/myscripts"
DATA_DIR    = "/home/gesourav/dailydata"
MODELS_DIR  = "/home/gesourav/saved_models"

sys.path.insert(0, SCRIPTS_DIR)

from layer1_engine import predict_day   # noqa: E402 — needs sys.path set first

# ── Config ────────────────────────────────────────────────────────────────────
# All times are UTC (PythonAnywhere); IST = UTC + 5:30
SIGNAL_READY_UTC  = "05:00"   # 10:30 IST — earliest we fire
SIGNAL_DEADLINE   = "05:10"   # 10:40 IST — give up if no 10:30 data by here
EOD_EXIT_UTC      = "09:35"   # 15:05 IST — mandatory exit
CHECK_INTERVAL    = 15        # seconds between polls
STOP_PTS          = 75.0
TAU               = 0.65
LOT_SIZE          = 65

today_str  = datetime.utcnow().strftime("%Y%m%d")
CSV_PATH   = os.path.join(DATA_DIR, f"{today_str}_nifty_iv_data.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "layer1_v1.pkl")


# ── Telegram ──────────────────────────────────────────────────────────────────
def _escape_md(text: str) -> str:
    for ch in r"_*[]()~`>#+-=|{}.!":
        text = text.replace(ch, f"\\{ch}")
    return text


def send_telegram(message: str) -> dict:
    try:
        token   = os.getenv("BOT_TOKEN_INDEX")
        chat_id = os.getenv("BOT_CHATID")
        url = (
            f"https://api.telegram.org/bot{token}/sendMessage"
            f"?chat_id={chat_id}&parse_mode=MarkdownV2&text={_escape_md(message)}"
        )
        r = requests.get(url, timeout=10)
        return r.json()
    except Exception as e:
        print(f"  Telegram error: {e}")
        return {"ok": False}


# ── CSV helpers ───────────────────────────────────────────────────────────────
def _csv_has_1030(csv_path: str) -> bool:
    """Return True once the live CSV contains a 10:30 IST row."""
    try:
        df = pd.read_csv(csv_path, usecols=["Timestamp"])
        ts = pd.to_datetime(df["Timestamp"], errors="coerce")
        return bool(((ts.dt.hour == 10) & (ts.dt.minute >= 30)).any()
                    | (ts.dt.hour > 10).any())
    except Exception:
        return False


def _get_atm_entry(csv_path: str) -> dict | None:
    """
    Read the live CSV at the 10:30 IST snapshot (nearest ≤5-min window).
    Returns {entry_spot, atm_strike, ce_entry, pe_entry} or None.
    """
    try:
        df = pd.read_csv(
            csv_path, low_memory=False,
            usecols=["Timestamp", "strike", "type", "underlying_price",
                     "last_price", "top_bid_price", "top_ask_price", "expiry_date"],
        )
        df["ts"]     = pd.to_datetime(df["Timestamp"], errors="coerce").dt.floor("min")
        df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
        df           = df.dropna(subset=["ts", "strike"])

        # nearest timestamp to 10:30 within ±5 min
        today = df["ts"].dt.normalize().iloc[0]
        target = today + pd.Timedelta(hours=10, minutes=30)
        valid = df[abs((df["ts"] - target).dt.total_seconds()) <= 300]
        if valid.empty:
            return None

        best_ts = valid.loc[(valid["ts"] - target).dt.total_seconds().abs().idxmin(), "ts"]
        snap    = df[df["ts"] == best_ts]

        # nearest-expiry only
        exps   = pd.to_datetime(snap["expiry_date"], errors="coerce").dropna().unique()
        future = [e for e in exps if e >= today]
        if not future:
            return None
        snap = snap[pd.to_datetime(snap["expiry_date"], errors="coerce") == min(future)]

        entry_spot = float(snap["underlying_price"].median())
        strikes    = sorted(snap["strike"].unique())
        atm        = min(strikes, key=lambda s: abs(s - entry_spot))

        def _mid(row):
            b, a = row.get("top_bid_price", np.nan), row.get("top_ask_price", np.nan)
            if b and a and b > 0 and a >= b:
                return 0.5 * (b + a)
            return float(row["last_price"])

        ce_rows = snap[(snap["strike"] == atm) & (snap["type"] == "CE")]
        pe_rows = snap[(snap["strike"] == atm) & (snap["type"] == "PE")]
        if ce_rows.empty or pe_rows.empty:
            return None

        return {
            "entry_spot": round(entry_spot, 2),
            "atm_strike": int(atm),
            "ce_entry":   round(_mid(ce_rows.iloc[0]), 2),
            "pe_entry":   round(_mid(pe_rows.iloc[0]), 2),
        }
    except Exception as e:
        print(f"  _get_atm_entry error: {e}")
        return None


def _latest_spot(csv_path: str) -> float | None:
    """Return the latest underlying_price from the live CSV."""
    try:
        df = pd.read_csv(csv_path, usecols=["Timestamp", "underlying_price"])
        df["ts"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df = df.dropna(subset=["ts", "underlying_price"])
        return float(df.sort_values("ts").iloc[-1]["underlying_price"])
    except Exception:
        return None


# ── Adverse-move calculator (mirrors layer1_simulator._backtest_one) ──────────
def _adverse(signal: str, entry_spot: float, current_spot: float) -> float:
    if signal == "UP":
        return entry_spot - current_spot    # stop if spot drops
    if signal == "DOWN":
        return current_spot - entry_spot    # stop if spot rises
    return abs(current_spot - entry_spot)   # RANGE: either direction


# ── Telegram message builders ─────────────────────────────────────────────────
def _entry_message(signal: str, pred: dict, entry: dict, now_str: str) -> str:
    spot = entry["entry_spot"]
    atm  = entry["atm_strike"]
    ce   = entry["ce_entry"]
    pe   = entry["pe_entry"]

    if signal == "UP":
        action    = "SELL PE"
        prem      = pe
        prem_rs   = round(prem * LOT_SIZE)
        stop_note = f"Stop: spot drops >{STOP_PTS:.0f} pts (below ~{spot - STOP_PTS:.0f})"
        leg_line  = f"TRADE: SELL {atm} PE @ {pe:.1f}  (1L = Rs {prem_rs:,})"

    elif signal == "DOWN":
        action    = "SELL CE"
        prem      = ce
        prem_rs   = round(prem * LOT_SIZE)
        stop_note = f"Stop: spot rises >{STOP_PTS:.0f} pts (above ~{spot + STOP_PTS:.0f})"
        leg_line  = f"TRADE: SELL {atm} CE @ {ce:.1f}  (1L = Rs {prem_rs:,})"

    else:  # RANGE
        action    = "SELL STRADDLE"
        prem      = ce + pe
        prem_rs   = round(prem * LOT_SIZE)
        stop_note = f"Stop: |spot move| >{STOP_PTS:.0f} pts from {spot:.0f}"
        leg_line  = (
            f"TRADE: SELL {atm} Straddle @ {prem:.1f}  (1L = Rs {prem_rs:,})\n"
            f"  CE {ce:.1f} + PE {pe:.1f}  |  Delta-neutral"
        )

    conf_pct = round(pred["conf"] * 100)
    return (
        f"LAYER1 ENTRY — {action}\n"
        f"Time: {now_str} | Spot: {spot:.0f}\n"
        f"Regime: {signal}  Confidence: {conf_pct}%\n"
        f"P(UP)={pred['p_UP']:.2f}  P(DN)={pred['p_DOWN']:.2f}  P(RNG)={pred['p_RANGE']:.2f}\n\n"
        f"{leg_line}\n\n"
        f"{stop_note}\n"
        f"EOD exit: 15:05 IST"
    )


def _exit_message(signal: str, reason: str, entry: dict,
                  exit_spot: float, now_str: str) -> str:
    atm   = entry["atm_strike"]
    adv   = _adverse(signal, entry["entry_spot"], exit_spot)

    if reason == "stop":
        header = "LAYER1 STOP EXIT"
        action = "EXIT position — go FLAT"
    else:
        header = "LAYER1 EOD EXIT"
        action = "Market close — position closed"

    return (
        f"{header}\n"
        f"Time: {now_str} | Spot: {exit_spot:.0f}\n"
        f"ATM: {atm}  |  Adverse move: {adv:.0f} pts\n\n"
        f"{action}"
    )


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print(f"\nLayer1 Signal Monitor starting")
    print(f"CSV : {CSV_PATH}")
    print(f"Model: {MODEL_PATH}")
    print(f"Signal window: {SIGNAL_READY_UTC}–{SIGNAL_DEADLINE} UTC")
    print(f"EOD exit: {EOD_EXIT_UTC} UTC")
    print("-" * 50)

    # ── Load model once ───────────────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: model not found at {MODEL_PATH}")
        return
    artifact = joblib.load(MODEL_PATH)
    print("Model loaded.")

    # ── Phase 1: wait for 10:30 IST data ─────────────────────────────────────
    signal_fired = False
    entry_info   = None
    pred_result  = None
    signal       = None

    while True:
        now_utc = datetime.utcnow().strftime("%H:%M")

        if now_utc >= SIGNAL_DEADLINE and not signal_fired:
            print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] "
                  f"Deadline passed without 10:30 data. Exiting.")
            send_telegram("LAYER1: No trade today — 10:30 data not available in time.")
            return

        if now_utc >= EOD_EXIT_UTC:
            print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] EOD reached before signal. Exiting.")
            return

        if now_utc >= SIGNAL_READY_UTC and not signal_fired:
            if not os.path.exists(CSV_PATH):
                print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] CSV not found yet, waiting...")
            elif not _csv_has_1030(CSV_PATH):
                print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] Waiting for 10:30 data...")
            else:
                # ── Fire the signal ───────────────────────────────────────────
                print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] 10:30 data found. Running prediction...")
                today_ts = pd.to_datetime(today_str, format="%Y%m%d") if len(today_str) == 8 else pd.Timestamp(today_str)
                try:
                    pred_result = predict_day(CSV_PATH, today_ts, artifact, tau=TAU)
                except Exception as e:
                    print(f"  predict_day failed: {e}")
                    traceback.print_exc()
                    send_telegram("LAYER1: predict_day() failed — check logs.")
                    return

                if pred_result is None:
                    print("  Features could not be built. Exiting.")
                    send_telegram("LAYER1: No trade today — feature build failed.")
                    return

                signal = pred_result["signal"]
                print(f"  Prediction: {pred_result['pred_class']}  conf={pred_result['conf']:.2f}  signal={signal}")

                if signal == "SKIP":
                    msg = (
                        f"LAYER1: No trade today\n"
                        f"Best class: {pred_result['pred_class']}  conf={pred_result['conf']:.2f} (below {TAU})\n"
                        f"P(UP)={pred_result['p_UP']:.2f}  P(DN)={pred_result['p_DOWN']:.2f}  "
                        f"P(RNG)={pred_result['p_RANGE']:.2f}"
                    )
                    print(f"\n{msg}\n")
                    send_telegram(msg)
                    return

                entry_info = _get_atm_entry(CSV_PATH)
                if entry_info is None:
                    print("  Could not read ATM entry from CSV. Exiting.")
                    send_telegram("LAYER1: Signal fired but could not read ATM premiums — check CSV.")
                    return

                now_ist = (datetime.utcnow().hour * 60 + datetime.utcnow().minute + 330) % (24 * 60)
                h, m    = divmod(now_ist, 60)
                now_str = f"{h:02d}:{m:02d}"

                alert = _entry_message(signal, pred_result, entry_info, now_str)
                print(f"\n{'=' * 55}")
                print(alert)
                print(f"{'=' * 55}\n")
                send_telegram(alert)
                signal_fired = True

        if signal_fired:
            break  # move to monitoring phase

        time.sleep(CHECK_INTERVAL)

    # ── Phase 2: monitor for stop / EOD ──────────────────────────────────────
    print(f"Monitoring position | signal={signal} | entry_spot={entry_info['entry_spot']}")

    while True:
        now_utc = datetime.utcnow().strftime("%H:%M")
        now_ist = (datetime.utcnow().hour * 60 + datetime.utcnow().minute + 330) % (24 * 60)
        h, m    = divmod(now_ist, 60)
        now_str = f"{h:02d}:{m:02d}"

        # ── EOD exit ──────────────────────────────────────────────────────────
        if now_utc >= EOD_EXIT_UTC:
            spot = _latest_spot(CSV_PATH) or entry_info["entry_spot"]
            msg  = _exit_message(signal, "eod", entry_info, spot, now_str)
            print(f"\n{'=' * 55}")
            print(msg)
            print(f"{'=' * 55}\n")
            send_telegram(msg)
            return

        # ── Stop check ────────────────────────────────────────────────────────
        spot = _latest_spot(CSV_PATH)
        if spot is not None:
            adv = _adverse(signal, entry_info["entry_spot"], spot)
            print(f"[{datetime.utcnow().strftime('%H:%M:%S')} UTC | {now_str} IST]  "
                  f"spot={spot:.0f}  adverse={adv:.1f} pts")
            if adv >= STOP_PTS:
                msg = _exit_message(signal, "stop", entry_info, spot, now_str)
                print(f"\n{'=' * 55}")
                print(msg)
                print(f"{'=' * 55}\n")
                send_telegram(msg)
                return
        else:
            print(f"[{datetime.utcnow().strftime('%H:%M:%S')}]  Could not read spot from CSV")

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()
