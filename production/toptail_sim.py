"""
Toptail Day Simulator
=====================
Replays a single trading day minute-by-minute, shows every s60 cross,
whether the model fires or skips it, and tracks each fired signal to
either SL hit or EOD exit (3:25pm).

Usage:
  python toptail_sim.py 20260430
  python toptail_sim.py 20260430 --data-dir /path/to/data
  python toptail_sim.py 20260430 --all-crosses   # show skipped crosses too
"""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import pandas as pd

# Allow running from any cwd
sys.path.insert(0, os.path.dirname(__file__))
from toptail_engine import (
    load_spot, load_raw, resample2, compute_stochs,
    build_opts_features, lookup_opts, direction_adjust, should_fire,
    atm_strike, otm_strike, get_option_premium, compute_sl,
    EOD_EXIT_H, EOD_EXIT_M,
)

LOCAL_DATA_DIR = (
    "/Users/souravsmacbook/Desktop/python_projects/fin/"
    "algo_trading/daily_data/all_intraday_data"
)
PA_DATA_DIR = "/home/gesourav/dailydata"


def get_data_dir(override: str | None) -> str:
    if override:
        return override
    if os.path.isdir(PA_DATA_DIR):
        return PA_DATA_DIR
    return LOCAL_DATA_DIR


# ── Outcome tracker ───────────────────────────────────────────────────────────

def track_outcome(raw: pd.DataFrame, signal: dict) -> dict:
    """
    Follow an open position from entry until EOD exit or SL hit.
    Returns updated dict with: exit_time, exit_prem, exit_reason, pnl_pts
    """
    ts       = signal["ts"]
    opt_type = signal["opt_type"]
    strike   = signal["strike"]
    initial  = signal["initial_prem"]
    sl_level = signal["sl_level"]

    eod = ts.normalize().replace(hour=EOD_EXIT_H, minute=EOD_EXIT_M)

    mask = (raw["type"] == opt_type) & (raw["strike"] == strike)
    prem_series = raw[mask]["last_price"].groupby(level=0).first()

    future = prem_series[(prem_series.index > ts) & (prem_series.index <= eod)]

    if future.empty:
        return {**signal,
                "exit_time":   None, "exit_prem":   initial,
                "exit_reason": "no_data", "pnl_pts": 0.0,
                "sl_hit": False, "success": True}

    # scan minute by minute for SL
    sl_hit = False
    exit_ts  = None
    exit_prem = None

    for t, p in future.items():
        if p >= sl_level:
            sl_hit    = True
            exit_ts   = t
            exit_prem = float(p)
            break

    if not sl_hit:
        exit_ts   = future.index[-1]
        exit_prem = float(future.iloc[-1])

    pnl = initial - exit_prem   # positive = profit (sold at initial, buy back at exit)

    return {**signal,
            "exit_time":   exit_ts,
            "exit_prem":   round(exit_prem, 2),
            "exit_reason": "SL_HIT" if sl_hit else "EOD_EXIT",
            "pnl_pts":     round(pnl, 2),
            "sl_hit":      sl_hit,
            "success":     not sl_hit}


def fmt_ts(ts) -> str:
    if ts is None:
        return "   —   "
    return pd.Timestamp(ts).strftime("%H:%M")


def sep(char="─", n=80) -> str:
    return char * n


# ── Main ──────────────────────────────────────────────────────────────────────

def simulate(date_str: str, data_dir: str, show_all: bool = False):
    print(sep("═"))
    print(f"  TOPTAIL SIM  —  {date_str}  ({date_str[:4]}-{date_str[4:6]}-{date_str[6:8]})")
    print(sep("═"))

    spot_curr = load_spot(date_str, data_dir)
    if spot_curr is None:
        print(f"  ERROR: could not load spot data for {date_str}")
        return

    # Find nearest prior trading day for stochastic seeding
    all_files = sorted([
        f[:8] for f in os.listdir(data_dir)
        if f.endswith("_nifty_iv_data.csv") and len(f) == 26
    ])
    try:
        idx = all_files.index(date_str)
        prior_spot = None
        for j in range(idx - 1, max(idx - 5, -1), -1):
            ps = load_spot(all_files[j], data_dir)
            if ps is not None:
                prior_spot = ps
                print(f"  Prior day for stoch seeding: {all_files[j]}")
                break
    except ValueError:
        prior_spot = None

    if prior_spot is not None:
        combined = pd.concat([prior_spot, spot_curr]).sort_index()
        prior_2m = resample2(prior_spot)
        prior_st = compute_stochs(prior_2m)
        prior_eod_s60 = float(prior_st["s60"].iloc[-1])
    else:
        combined      = spot_curr.copy()
        prior_eod_s60 = 50.0

    combined_2m = resample2(combined)
    stochs_full = compute_stochs(combined_2m)
    curr_2m     = resample2(spot_curr)
    stochs_2m   = stochs_full.loc[curr_2m.index[0]:]

    print(f"  Spot range: {spot_curr.min():.0f}–{spot_curr.max():.0f} "
          f"| Session: {spot_curr.index[0].strftime('%H:%M')}–{spot_curr.index[-1].strftime('%H:%M')}")
    print(f"  Prior EOD s60: {prior_eod_s60:.1f}")
    print()

    # load options chain
    try:
        raw  = load_raw(date_str, data_dir)
        feat = build_opts_features(raw)
        print(f"  Options chain loaded: {len(raw)} rows across "
              f"{raw.index.nunique()} minutes")
    except Exception as e:
        raw  = None
        feat = pd.DataFrame()
        print(f"  WARNING: options chain unavailable ({e})")

    print()

    s60_arr = stochs_2m["s60"].values
    s9_arr  = stochs_2m["s9"].values
    s14_arr = stochs_2m["s14"].values
    s40_arr = stochs_2m["s40"].values
    ts_list = stochs_2m.index.tolist()

    eod_cutoff = pd.Timestamp(
        f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} "
        f"{EOD_EXIT_H:02d}:{EOD_EXIT_M:02d}:00"
    )

    all_crosses = []
    for i in range(3, len(s60_arr)):
        p, c = s60_arr[i-1], s60_arr[i]
        ts   = ts_list[i]
        if   p <  20 and c >= 20: direction, level = "UP",   20
        elif p >= 20 and c <  20: direction, level = "DOWN", 20
        elif p <  80 and c >= 80: direction, level = "UP",   80
        elif p >= 80 and c <  80: direction, level = "DOWN", 80
        else:
            continue
        if ts >= eod_cutoff:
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
            "prior_s60_dir": round(da(prior_eod_s60), 1),
        }

        if ts in spot_curr.index:
            spot_val = float(spot_curr.loc[ts])
        else:
            idx_ = spot_curr.index.searchsorted(ts)
            spot_val = float(spot_curr.iloc[min(idx_, len(spot_curr)-1)])
        cross["spot"] = spot_val

        opts = lookup_opts(feat, ts)
        cross.update(opts)
        cross = direction_adjust(cross, direction)

        fire, reason = should_fire(cross)
        cross["model_fires"] = fire
        cross["fire_reason"] = reason

        all_crosses.append(cross)

    n_total  = len(all_crosses)
    n_fired  = sum(1 for c in all_crosses if c["model_fires"])
    n_skipped = n_total - n_fired

    print(f"  Total s60 crosses: {n_total}  →  FIRE: {n_fired}  SKIP: {n_skipped}")
    print()

    # ── Print each cross ─────────────────────────────────────────────────────
    fired_signals = []

    for cross in all_crosses:
        fire    = cross["model_fires"]
        ts      = cross["ts"]
        ct      = cross["cross_type"]
        spot    = cross["spot"]
        reason  = cross["fire_reason"]
        s40d    = cross.get("s40_dir", np.nan)
        rng30   = cross.get("spot_range_30m", np.nan)
        iv5     = cross.get("iv_sl_5m_dir", np.nan)

        if not fire and not show_all:
            continue

        tag = "FIRE" if fire else "SKIP"
        tag_str = f"[{tag}]"
        opt_type = "PE" if cross["direction"] == "UP" else "CE"
        strike   = otm_strike(spot, cross["direction"])

        line = (f"  {ts.strftime('%H:%M')}  {ct}  spot={spot:.0f}  "
                f"sell={opt_type} {strike}  "
                f"s40={s40d:.0f}  rng30={rng30:.1f}  iv5={iv5:.2f}  "
                f"{tag_str}  {reason}")
        print(line)

        if not fire:
            continue

        # get premium and SL
        prem = get_option_premium(raw, ts, opt_type, strike) if raw is not None else None
        if prem is None:
            print(f"       └─ WARNING: {opt_type} {strike} premium not found, skipping track")
            continue

        sl_inc, sl_level = compute_sl(prem)
        signal = {**cross,
                  "opt_type": opt_type, "strike": strike,
                  "initial_prem": prem,
                  "sl_increase": round(sl_inc, 2), "sl_level": round(sl_level, 2)}

        # track outcome
        outcome = track_outcome(raw, signal) if raw is not None else signal
        fired_signals.append(outcome)

        exit_time   = outcome.get("exit_time")
        exit_prem   = outcome.get("exit_prem", prem)
        exit_reason = outcome.get("exit_reason", "unknown")
        pnl         = outcome.get("pnl_pts", 0.0)
        success     = outcome.get("success", True)

        result_tag = "✓ PROFIT" if success else "✗ SL HIT"
        print(f"       └─ Entry {prem:.0f}rs  SL@{sl_level:.0f}rs  "
              f"→ {result_tag}  exit={fmt_ts(exit_time)} @ {exit_prem:.0f}rs  "
              f"PnL={pnl:+.0f}rs")

    # ── Day summary ──────────────────────────────────────────────────────────
    print()
    print(sep())
    print(f"  DAY SUMMARY — {date_str}")
    print(sep())

    if not fired_signals:
        print(f"  No signals fired today.")
        return

    n_success = sum(1 for s in fired_signals if s.get("success"))
    n_fail    = len(fired_signals) - n_success
    total_pnl = sum(s.get("pnl_pts", 0) for s in fired_signals)

    print(f"  Signals fired : {len(fired_signals)}")
    print(f"  Successes     : {n_success}  ({n_success/len(fired_signals):.0%})")
    print(f"  SL hits       : {n_fail}")
    print(f"  Total PnL     : {total_pnl:+.0f} pts  (sum of premium deltas)")
    print()
    print(f"  {'Time':>6}  {'Type':>8}  {'Entry':>6}  {'SL@':>6}  "
          f"{'ExitAt':>6}  {'Exit':>6}  {'PnL':>6}  Result")
    print(f"  {'─'*6}  {'─'*8}  {'─'*6}  {'─'*6}  "
          f"{'─'*6}  {'─'*6}  {'─'*6}  ──────")
    for s in fired_signals:
        print(f"  {s['ts'].strftime('%H:%M'):>6}  "
              f"{s.get('opt_type','?')+' '+str(s.get('strike','?')):>8}  "
              f"{s.get('initial_prem', 0):>6.0f}  "
              f"{s.get('sl_level', 0):>6.0f}  "
              f"{fmt_ts(s.get('exit_time')):>6}  "
              f"{s.get('exit_prem', 0):>6.0f}  "
              f"{s.get('pnl_pts', 0):>+6.0f}  "
              f"{'✓' if s.get('success') else '✗ SL'}")


def main():
    parser = argparse.ArgumentParser(description="Toptail day simulator")
    parser.add_argument("date", help="Trading date in YYYYMMDD format (e.g. 20260430)")
    parser.add_argument("--data-dir", default=None, help="Override data directory path")
    parser.add_argument("--all-crosses", action="store_true",
                        help="Show all crosses including skipped ones")
    args = parser.parse_args()

    data_dir = get_data_dir(args.data_dir)
    simulate(args.date, data_dir, show_all=args.all_crosses)


if __name__ == "__main__":
    main()
