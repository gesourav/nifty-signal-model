"""
Toptail Live Monitor — Intraday Options Selling Alerts
======================================================
Polls the live options chain CSV every 60 seconds between 09:15–15:25 IST.
Detects new s60 stochastic crosses, fires the DTree-d4 model, and sends
Telegram alerts for SIGNAL, SL_HIT, and EOD_EXIT events.

Deployment (PythonAnywhere):
  /home/gesourav/myscripts/toptail_monitor.py   ← this file
  /home/gesourav/myscripts/toptail_engine.py    ← engine module

  PythonAnywhere Task (Tasks tab):
    Time    : 03:45 UTC  (= 09:15 IST)   Daily
    Command : python3.11 /home/gesourav/myscripts/toptail_monitor.py

Env vars required:
  BOT_TOKEN_INDEX  — Telegram bot token
  BOT_CHATID       — Telegram chat ID

Local run (IST machine):
  python toptail_monitor.py
  python toptail_monitor.py --date 20260430  # replay a past date (no Telegram)
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

sys.path.insert(0, os.path.dirname(__file__))
from toptail_engine import (
    load_spot, load_raw, resample2, compute_stochs,
    build_opts_features, lookup_opts, direction_adjust, should_fire,
    atm_strike, otm_strike, get_option_premium, compute_sl,
    EOD_EXIT_H, EOD_EXIT_M,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
LOCAL_DATA_DIR = (
    "/Users/souravsmacbook/Desktop/python_projects/fin/"
    "algo_trading/daily_data/all_intraday_data"
)
PA_DATA_DIR = "/home/gesourav/dailydata"


def get_data_dir() -> str:
    if os.path.isdir(PA_DATA_DIR):
        return PA_DATA_DIR
    return LOCAL_DATA_DIR


# ── IST / UTC helpers ─────────────────────────────────────────────────────────
IST = timezone(timedelta(hours=5, minutes=30))


def now_ist() -> datetime:
    return datetime.now(IST)


def ist_time(h: int, m: int) -> datetime:
    n = now_ist()
    return n.replace(hour=h, minute=m, second=0, microsecond=0)


SESSION_START = (9, 15)
SESSION_END   = (EOD_EXIT_H, EOD_EXIT_M)
POLL_SECS     = 60


# ── Telegram ──────────────────────────────────────────────────────────────────

def _esc(text: str) -> str:
    for ch in r"_*[]()~`>#+-=|{}.!":
        text = text.replace(ch, f"\\{ch}")
    return text


def send_telegram(message: str, dry_run: bool = False) -> None:
    print(f"[TG] {message}")
    if dry_run:
        return
    try:
        token   = os.getenv("BOT_TOKEN_INDEX")
        chat_id = os.getenv("BOT_CHATID")
        if not token or not chat_id:
            print("  Telegram env vars not set — skipping send")
            return
        url = (f"https://api.telegram.org/bot{token}/sendMessage"
               f"?chat_id={chat_id}&parse_mode=MarkdownV2&text={_esc(message)}")
        r = requests.get(url, timeout=10)
        if not r.json().get("ok"):
            print(f"  TG error: {r.text[:200]}")
    except Exception as e:
        print(f"  TG exception: {e}")


# ── Live CSV reader ───────────────────────────────────────────────────────────

def load_live_spot(csv_path: str) -> pd.Series | None:
    try:
        df = pd.read_csv(csv_path, usecols=["Timestamp", "underlying_price"],
                         low_memory=False)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        # detect UTC (PythonAnywhere may have UTC-stamped files)
        if df["Timestamp"].dt.hour.min() < 6:
            df["Timestamp"] += pd.Timedelta(hours=5, minutes=30)
        df["Timestamp"] = df["Timestamp"].dt.floor("1min")
        spot = df.groupby("Timestamp")["underlying_price"].first().sort_index()
        return spot.between_time("09:15", "15:29")
    except Exception:
        return None


def load_live_raw(csv_path: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(csv_path, low_memory=False)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        if df["Timestamp"].dt.hour.min() < 6:
            df["Timestamp"] += pd.Timedelta(hours=5, minutes=30)
        df["Timestamp"] = df["Timestamp"].dt.floor("1min")
        df = df.set_index("Timestamp").sort_index()
        return df.between_time("09:15", "15:30")
    except Exception:
        return None


# ── Cross detector (incremental) ──────────────────────────────────────────────

class CrossDetector:
    """
    Maintains running stochastics. Call update(spot_series) each poll cycle.
    Returns list of NEW crosses not seen before.
    """

    def __init__(self, prior_spot: pd.Series | None = None,
                 prior_eod_s60: float = 50.0):
        self.prior_spot    = prior_spot
        self.prior_eod_s60 = prior_eod_s60
        self.seen_ts: set  = set()

    def update(self, spot_curr: pd.Series) -> list[dict]:
        if self.prior_spot is not None:
            combined = pd.concat([self.prior_spot, spot_curr]).sort_index()
        else:
            combined = spot_curr.copy()

        combined_2m = resample2(combined)
        stochs_full = compute_stochs(combined_2m)
        curr_2m     = resample2(spot_curr)
        if curr_2m.empty:
            return []

        stochs_2m = stochs_full.loc[curr_2m.index[0]:]

        s60_arr  = stochs_2m["s60"].values
        s9_arr   = stochs_2m["s9"].values
        s14_arr  = stochs_2m["s14"].values
        s40_arr  = stochs_2m["s40"].values
        ts_list  = stochs_2m.index.tolist()

        new_crosses = []
        for i in range(3, len(s60_arr)):
            p, c = s60_arr[i-1], s60_arr[i]
            ts   = ts_list[i]
            if ts in self.seen_ts:
                continue

            if   p <  20 and c >= 20: direction, level = "UP",   20
            elif p >= 20 and c <  20: direction, level = "DOWN", 20
            elif p <  80 and c >= 80: direction, level = "UP",   80
            elif p >= 80 and c <  80: direction, level = "DOWN", 80
            else:
                continue

            is_bull = direction == "UP"
            def da(x):  return x if is_bull else (100.0 - x)
            def dd(dx): return dx if is_bull else -dx

            s9n, s9p1, s9p3   = s9_arr[i],  s9_arr[i-1],  s9_arr[i-3]
            s14n,s14p1,s14p3  = s14_arr[i], s14_arr[i-1], s14_arr[i-3]
            s40n,s40p1,s40p3  = s40_arr[i], s40_arr[i-1], s40_arr[i-3]

            cross: dict = {
                "ts": ts, "direction": direction, "level": level,
                "cross_type": ("↑" if is_bull else "↓") + str(level),
                "hour": ts.hour + ts.minute / 60.0,
                "s40_dir": round(da(s40n), 1),
                "prior_s60_dir": round(da(self.prior_eod_s60), 1),
            }

            if ts in spot_curr.index:
                spot_val = float(spot_curr.loc[ts])
            else:
                idx_ = spot_curr.index.searchsorted(ts)
                spot_val = float(spot_curr.iloc[min(idx_, len(spot_curr)-1)])
            cross["spot"] = spot_val

            self.seen_ts.add(ts)
            new_crosses.append(cross)

        return new_crosses


# ── Open position tracker ─────────────────────────────────────────────────────

class OpenPosition:
    def __init__(self, signal: dict):
        self.ts          = signal["ts"]
        self.opt_type    = signal["opt_type"]
        self.strike      = signal["strike"]
        self.initial     = signal["initial_prem"]
        self.sl_level    = signal["sl_level"]
        self.cross_type  = signal["cross_type"]
        self.direction   = signal["direction"]
        self.closed      = False
        self.exit_reason = None

    def check_sl(self, raw: pd.DataFrame, as_of: pd.Timestamp) -> tuple[bool, float | None]:
        """Check if SL hit as of this timestamp. Returns (sl_hit, current_prem)."""
        mask = (raw["type"] == self.opt_type) & (raw["strike"] == self.strike)
        s = raw[mask]["last_price"].groupby(level=0).first()

        window = s[(s.index > self.ts) & (s.index <= as_of)]
        if window.empty:
            return False, None

        current = float(window.iloc[-1])
        sl_hit  = any(window >= self.sl_level)
        return sl_hit, current

    def eod_exit(self, raw: pd.DataFrame, eod_ts: pd.Timestamp) -> float | None:
        mask = (raw["type"] == self.opt_type) & (raw["strike"] == self.strike)
        s = raw[mask]["last_price"].groupby(level=0).first()
        window = s[s.index <= eod_ts]
        if window.empty:
            return None
        return float(window.iloc[-1])


# ── Main monitor loop ─────────────────────────────────────────────────────────

def run(date_str: str, data_dir: str, dry_run: bool = False):
    csv_path = os.path.join(data_dir, f"{date_str}_nifty_iv_data.csv")
    print(f"[{now_ist().strftime('%H:%M:%S')}] Monitor starting for {date_str}")
    print(f"  CSV: {csv_path}")
    print(f"  Dry run: {dry_run}")

    # find prior day for stoch seeding
    all_files = sorted([
        f[:8] for f in os.listdir(data_dir)
        if f.endswith("_nifty_iv_data.csv") and len(f) == 26
        and f < date_str
    ])
    prior_spot = None
    prior_eod_s60 = 50.0
    for pdate in reversed(all_files[-5:]):
        ps = load_live_spot(os.path.join(data_dir, f"{pdate}_nifty_iv_data.csv"))
        if ps is not None:
            prior_spot    = ps
            prior_2m      = resample2(prior_spot)
            prior_st      = compute_stochs(prior_2m)
            prior_eod_s60 = float(prior_st["s60"].iloc[-1])
            print(f"  Prior day: {pdate}  EOD s60: {prior_eod_s60:.1f}")
            break

    detector    = CrossDetector(prior_spot, prior_eod_s60)
    open_pos: list[OpenPosition] = []
    fired_count = 0

    eod_ts = pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} "
                           f"{EOD_EXIT_H:02d}:{EOD_EXIT_M:02d}:00")

    while True:
        now = now_ist()
        now_ts = pd.Timestamp(now.replace(tzinfo=None))

        # stop after EOD exit + 2 min buffer
        if now_ts > eod_ts + pd.Timedelta(minutes=2):
            print(f"[{now.strftime('%H:%M')}] EOD reached, shutting down.")
            break

        # wait for market open
        market_open = ist_time(*SESSION_START)
        if now < market_open:
            wait = (market_open - now).total_seconds()
            print(f"[{now.strftime('%H:%M:%S')}] Market opens at 09:15, sleeping {wait:.0f}s")
            time.sleep(min(wait, 60))
            continue

        spot_curr = load_live_spot(csv_path)
        if spot_curr is None or len(spot_curr) < 10:
            print(f"[{now.strftime('%H:%M')}] Waiting for data …")
            time.sleep(POLL_SECS)
            continue

        raw  = load_live_raw(csv_path)
        feat = pd.DataFrame()
        if raw is not None:
            try:
                feat = build_opts_features(raw)
            except Exception:
                pass

        # detect new crosses
        new_crosses = detector.update(spot_curr)

        for cross in new_crosses:
            ts       = cross["ts"]
            ct       = cross["cross_type"]
            spot     = cross["spot"]
            direction = cross["direction"]

            # options features + direction adjustment
            opts = lookup_opts(feat, ts)
            cross.update(opts)
            cross = direction_adjust(cross, direction)

            fire, reason = should_fire(cross)
            print(f"[{now.strftime('%H:%M')}] Cross {ct} @ {ts.strftime('%H:%M')} "
                  f"spot={spot:.0f} → {'FIRE' if fire else 'SKIP'}: {reason}")

            if not fire:
                continue

            opt_type = "PE" if direction == "UP" else "CE"
            strike   = otm_strike(spot, direction)
            prem     = get_option_premium(raw, ts, opt_type, strike) if raw is not None else None

            if prem is None:
                print(f"  WARNING: {opt_type} {strike} premium not available")
                continue

            sl_inc, sl_level = compute_sl(prem)
            fired_count += 1

            signal_dict = {
                **cross,
                "opt_type": opt_type, "strike": strike,
                "initial_prem": prem,
                "sl_increase": round(sl_inc, 2), "sl_level": round(sl_level, 2),
            }

            pos = OpenPosition(signal_dict)
            open_pos.append(pos)

            msg = (
                f"SIGNAL #{fired_count} — {ct} cross\n"
                f"Time: {ts.strftime('%H:%M')}  Spot: {spot:.0f}\n"
                f"Action: SELL {opt_type} {strike}\n"
                f"Premium: {prem:.0f}  SL: {sl_level:.0f} (+{sl_inc:.0f})\n"
                f"Reason: {reason}"
            )
            send_telegram(msg, dry_run)

        # check open positions for SL
        if raw is not None:
            now_bar = spot_curr.index[-1]   # latest minute available
            for pos in open_pos:
                if pos.closed:
                    continue

                if now_ts >= eod_ts:
                    exit_prem = pos.eod_exit(raw, eod_ts)
                    pnl       = (pos.initial - exit_prem) if exit_prem else 0.0
                    pos.closed = True
                    pos.exit_reason = "EOD_EXIT"
                    msg = (
                        f"EOD EXIT — {pos.cross_type}\n"
                        f"Entry: {pos.initial:.0f}  Exit: {exit_prem:.0f if exit_prem else '?'}\n"
                        f"PnL: {pnl:+.0f} pts"
                    )
                    send_telegram(msg, dry_run)
                    continue

                sl_hit, cur = pos.check_sl(raw, now_bar)
                if sl_hit and cur is not None:
                    pnl = pos.initial - cur
                    pos.closed = True
                    pos.exit_reason = "SL_HIT"
                    msg = (
                        f"STOP LOSS HIT — {pos.cross_type}\n"
                        f"Sell {pos.opt_type} {pos.strike}\n"
                        f"Entry: {pos.initial:.0f}  SL@: {pos.sl_level:.0f}  "
                        f"Exit: {cur:.0f}\n"
                        f"Loss: {pnl:+.0f} pts"
                    )
                    send_telegram(msg, dry_run)

        open_count = sum(1 for p in open_pos if not p.closed)
        print(f"[{now.strftime('%H:%M')}] Poll done — "
              f"crosses seen: {len(detector.seen_ts)}  "
              f"fired: {fired_count}  open: {open_count}")

        time.sleep(POLL_SECS)

    # force EOD close for anything still open
    raw = load_live_raw(csv_path)
    for pos in open_pos:
        if pos.closed:
            continue
        exit_prem = pos.eod_exit(raw, eod_ts) if raw is not None else None
        pnl       = (pos.initial - exit_prem) if exit_prem else 0.0
        pos.closed = True
        msg = (
            f"EOD EXIT (forced) — {pos.cross_type}\n"
            f"Entry: {pos.initial:.0f}  Exit: {exit_prem:.0f if exit_prem else '?'}\n"
            f"PnL: {pnl:+.0f} pts"
        )
        send_telegram(msg, dry_run)

    print(f"[{now_ist().strftime('%H:%M:%S')}] Monitor finished for {date_str}. "
          f"Total signals fired: {fired_count}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Toptail live monitor")
    parser.add_argument("--date", default=None,
                        help="Override date (YYYYMMDD). Defaults to today IST.")
    parser.add_argument("--data-dir", default=None,
                        help="Override data directory path")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print Telegram messages without sending")
    args = parser.parse_args()

    date_str = args.date or now_ist().strftime("%Y%m%d")
    data_dir = args.data_dir or get_data_dir()

    print(f"Starting toptail monitor: date={date_str} data_dir={data_dir}")
    try:
        run(date_str, data_dir, dry_run=args.dry_run)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
