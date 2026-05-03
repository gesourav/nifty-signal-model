"""
Layer 2 Live Monitor — Continuous Regime Alerts
================================================
Runs from 9:15 IST to 15:20 IST, polling the live CSV every 15 seconds.
Rebuilds the per-minute options panel and runs the regime state machine
on every poll. Fires Telegram alerts when signals change.

Signals:
  ENTRY_SELL_PE  → BULL regime confirmed — sell ATM PE
  ENTRY_SELL_CE  → BEAR regime confirmed — sell ATM CE
  REGIME_MIXED   → momentum weakening — watch position (first warning)
  EXIT           → regime broken, close position
  STOP           → 75-pt adverse move, emergency exit

Deployment (PythonAnywhere):
  /home/gesourav/myscripts/
      layer2_live_monitor.py    ← this file
      regime_engine_v1.py       ← copy of src/regime_engine_v1.py

  PythonAnywhere Task (Tasks tab):
      Time    : 03:44 UTC  (= 9:14 IST)   Daily
      Command : python3.11 /home/gesourav/myscripts/layer2_live_monitor.py
"""

from __future__ import annotations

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

SCRIPTS_DIR = "/home/gesourav/myscripts"
DATA_DIR    = "/home/gesourav/dailydata"

sys.path.insert(0, SCRIPTS_DIR)

from regime_engine_v1 import (   # noqa: E402
    RegimeStateMachine,
    classify_vol_regime,
    compute_minute_panel,
    get_open_features,
)

# ── Config ────────────────────────────────────────────────────────────────────
START_UTC    = "03:44"    # 9:14 IST — start slightly before open
EOD_UTC      = "09:52"    # 15:22 IST — stop monitoring
CHECK_SEC    = 15         # poll interval
LOT_SIZE     = 75
STOP_PTS     = 75.0

today_str = datetime.utcnow().strftime("%Y%m%d")
CSV_PATH  = os.path.join(DATA_DIR, f"{today_str}_nifty_iv_data.csv")


# ── Telegram ──────────────────────────────────────────────────────────────────
def _escape(text: str) -> str:
    for ch in r"_*[]()~`>#+-=|{}.!":
        text = text.replace(ch, f"\\{ch}")
    return text


def send_telegram(message: str) -> None:
    try:
        token   = os.getenv("BOT_TOKEN_INDEX")
        chat_id = os.getenv("BOT_CHATID")
        url = (
            f"https://api.telegram.org/bot{token}/sendMessage"
            f"?chat_id={chat_id}&parse_mode=MarkdownV2&text={_escape(message)}"
        )
        requests.get(url, timeout=10)
    except Exception as e:
        print(f"  Telegram error: {e}")


# ── IST time string ───────────────────────────────────────────────────────────
def _ist_str() -> str:
    now = datetime.utcnow()
    ist_min = (now.hour * 60 + now.minute + 330) % (24 * 60)
    h, m = divmod(ist_min, 60)
    return f"{h:02d}:{m:02d}"


# ── CSV loader ────────────────────────────────────────────────────────────────
def _load_csv(path: str) -> pd.DataFrame | None:
    try:
        return pd.read_csv(
            path, low_memory=False,
            usecols=['Timestamp', 'strike', 'type', 'underlying_price',
                     'last_price', 'average_price', 'implied_volatility',
                     'oi', 'expiry_date'],
        )
    except Exception as e:
        print(f"  CSV load error: {e}")
        return None


def _csv_has_open(df: pd.DataFrame) -> bool:
    ts = pd.to_datetime(df['Timestamp'], errors='coerce')
    return bool(((ts.dt.hour == 9) & (ts.dt.minute >= 15)).any())


# ── Message builders ──────────────────────────────────────────────────────────
def _entry_msg(signal: str, spot: float, atm: int, prem: float,
               ce_av: float, pe_av: float, spread_vd: float,
               vol_regime: str, dte: int, ist: str) -> str:
    action  = "SELL PE" if signal == 'ENTRY_SELL_PE' else "SELL CE"
    prem_rs = round(prem * LOT_SIZE)
    side    = "PE" if signal == 'ENTRY_SELL_PE' else "CE"
    stop_dir = f"below ~{spot - STOP_PTS:.0f}" if signal == 'ENTRY_SELL_PE' else f"above ~{spot + STOP_PTS:.0f}"
    return (
        f"LAYER2 ENTRY — {action}\n"
        f"Time: {ist} | Spot: {spot:.0f} | DTE: {dte} | Vol: {vol_regime}\n"
        f"Trade: SELL {atm} {side} @ {prem:.1f}  (1L = Rs {prem_rs:,})\n"
        f"ce_av_5m={ce_av:.2f}  pe_av_5m={pe_av:.2f}  spread_vd={spread_vd:.3f}\n"
        f"Stop if spot {stop_dir}  (+{STOP_PTS:.0f} pts adverse)"
    )


def _warn_msg(spot: float, ce_av: float, pe_av: float, spread_vd: float, ist: str) -> str:
    return (
        f"LAYER2 REGIME MIXED — momentum weakening\n"
        f"Time: {ist} | Spot: {spot:.0f}\n"
        f"ce_av_5m={ce_av:.2f}  pe_av_5m={pe_av:.2f}  spread_vd={spread_vd:.3f}\n"
        f"Watch position — exit likely if this persists"
    )


def _exit_msg(reason: str, spot: float, entry_spot: float | None, ist: str) -> str:
    move = f"  |  Move from entry: {spot - (entry_spot or spot):.0f} pts" if entry_spot else ""
    if reason == 'EXIT':
        header = "LAYER2 EXIT — regime broken"
        body   = "Regime confirmed broken — CLOSE POSITION"
    else:  # STOP
        adv = abs(spot - (entry_spot or spot))
        header = f"LAYER2 STOP — {adv:.0f} pt adverse move"
        body   = "EMERGENCY EXIT — go flat immediately"
    return f"{header}\nTime: {ist} | Spot: {spot:.0f}{move}\n{body}"


def _eod_msg(spot: float, ist: str) -> str:
    return f"LAYER2 EOD EXIT\nTime: {ist} | Spot: {spot:.0f}\nMarket close — position closed"


# ── ATM premium snapshot ──────────────────────────────────────────────────────
def _atm_premium(df: pd.DataFrame, atm: int, side: str) -> float:
    """Return latest last_price for given ATM strike and side."""
    df2 = df.copy()
    df2['Timestamp'] = pd.to_datetime(df2['Timestamp'], errors='coerce')
    df2['strike'] = pd.to_numeric(df2['strike'], errors='coerce')
    latest = df2['Timestamp'].max()
    snap = df2[(df2['Timestamp'] == latest) & (df2['strike'] == atm) & (df2['type'] == side)]
    return float(snap['last_price'].iloc[-1]) if not snap.empty else 0.0


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print(f"\nLayer2 Regime Monitor starting | {today_str}")
    print(f"CSV : {CSV_PATH}")
    print(f"Window: {START_UTC}–{EOD_UTC} UTC | Poll: {CHECK_SEC}s")
    print("-" * 55)

    machine       = RegimeStateMachine()
    open_features: dict = {}
    session_init  = False     # True once we've classified the day's vol regime
    last_signal: str | None = None
    last_panel_ts: pd.Timestamp | None = None
    entry_spot: float | None = None
    entry_atm: int | None = None
    entry_side: str | None = None

    while True:
        now_utc = datetime.utcnow().strftime("%H:%M")
        ist     = _ist_str()

        # ── EOD ───────────────────────────────────────────────────────────────
        if now_utc >= EOD_UTC:
            df = _load_csv(CSV_PATH)
            if df is not None:
                spot = pd.to_numeric(df['underlying_price'], errors='coerce').dropna().iloc[-1]
                msg  = _eod_msg(float(spot), ist)
                print(f"\n{'='*55}\n{msg}\n{'='*55}\n")
                send_telegram(msg)
            return

        # ── Wait for session start ─────────────────────────────────────────────
        if now_utc < START_UTC:
            time.sleep(CHECK_SEC)
            continue

        # ── Load and check CSV ────────────────────────────────────────────────
        df_raw = _load_csv(CSV_PATH)
        if df_raw is None or not _csv_has_open(df_raw):
            print(f"[{datetime.utcnow().strftime('%H:%M:%S')}] Waiting for 9:15 data...")
            time.sleep(CHECK_SEC)
            continue

        # ── Build minute panel ────────────────────────────────────────────────
        try:
            panel = compute_minute_panel(df_raw)
        except Exception as e:
            print(f"  Panel build error: {e}")
            time.sleep(CHECK_SEC)
            continue

        if panel.empty:
            time.sleep(CHECK_SEC)
            continue

        # ── Classify session vol regime once ─────────────────────────────────
        if not session_init:
            open_features = get_open_features(panel)
            if open_features:
                session_init = True
                iv_open = open_features.get('iv_skew_open')
                if iv_open is not None and (abs(iv_open) > 6 or iv_open < 0):
                    machine.iv_skew_inverted = True
                msg = (
                    f"LAYER2 SESSION START\n"
                    f"Time: {ist} | DTE: {open_features.get('dte','?')} | "
                    f"Vol regime: {open_features.get('vol_regime','?')}\n"
                    f"Straddle: {open_features.get('straddle_pct_open', 0):.2f}%  "
                    f"z={open_features.get('straddle_pct_z', 0):.2f}"
                )
                if machine.iv_skew_inverted:
                    msg += "\nWARNING: iv_skew inverted at open — skew signal suppressed"
                print(f"\n{msg}\n")
                send_telegram(msg)

        # ── Process only new minutes ──────────────────────────────────────────
        if last_panel_ts is not None:
            new_rows = panel[panel.index > last_panel_ts]
        else:
            new_rows = panel

        if new_rows.empty:
            time.sleep(CHECK_SEC)
            continue

        # ── Run state machine over new rows ───────────────────────────────────
        for ts, row in new_rows.iterrows():
            state, signal = machine.update(row, ts)

            if signal is None:
                continue

            spot    = float(row.get('spot', 0))
            ce_av_v = float(row.get('ce_av_5m', np.nan))
            pe_av_v = float(row.get('pe_av_5m', np.nan))
            svd     = float(row.get('spread_vd', np.nan))
            atm_v   = int(row.get('atm', round(spot / 50) * 50))

            print(f"[{ts.strftime('%H:%M')} IST]  signal={signal}  state={state}  "
                  f"spot={spot:.0f}  ce_av_5m={ce_av_v:.2f}  pe_av_5m={pe_av_v:.2f}")

            if signal == 'ENTRY_SELL_PE':
                prem = _atm_premium(df_raw, atm_v, 'PE')
                entry_spot = spot
                entry_atm  = atm_v
                entry_side = 'PE'
                msg = _entry_msg(signal, spot, atm_v, prem, ce_av_v, pe_av_v, svd,
                                 open_features.get('vol_regime', '?'),
                                 open_features.get('dte', 0), ist)

            elif signal == 'ENTRY_SELL_CE':
                prem = _atm_premium(df_raw, atm_v, 'CE')
                entry_spot = spot
                entry_atm  = atm_v
                entry_side = 'CE'
                msg = _entry_msg(signal, spot, atm_v, prem, ce_av_v, pe_av_v, svd,
                                 open_features.get('vol_regime', '?'),
                                 open_features.get('dte', 0), ist)

            elif signal == 'REGIME_MIXED':
                msg = _warn_msg(spot, ce_av_v, pe_av_v, svd, ist)

            elif signal in ('EXIT', 'STOP'):
                msg = _exit_msg(signal, spot, entry_spot, ist)
                entry_spot = None
                entry_atm  = None
                entry_side = None

            else:
                continue

            print(f"\n{'='*55}\n{msg}\n{'='*55}\n")
            send_telegram(msg)
            last_signal = signal

        last_panel_ts = panel.index.max()
        time.sleep(CHECK_SEC)


if __name__ == "__main__":
    main()
