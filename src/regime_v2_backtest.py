"""
Regime Engine V2 — Backtest
============================
Continuous rolling-score engine. No paths, no quadrant gates, no fixed-at-open labels.
Compares first entry signal per day against EOD spot direction.

Run:
    source /Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/.venv/bin/activate
    python src/regime_v2_backtest.py
"""

from __future__ import annotations

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

from regime_engine_v2 import compute_minute_panel, run_session

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"

ENTRY_SIGNALS = {"ENTRY_SELL_PE": "BULLISH", "ENTRY_SELL_CE": "BEARISH"}
EXIT_SIGNALS  = {"EXIT", "STOP"}
EOD_TIME      = pd.Timestamp("15:15").time()


# ── Data loading ──────────────────────────────────────────────────────────────

def _add_average_price(df: pd.DataFrame) -> pd.DataFrame:
    if "average_price" in df.columns:
        return df
    df = df.sort_values(["strike", "type", "Timestamp"]).reset_index(drop=True)
    vwap = np.full(len(df), np.nan)
    for (strike, typ), grp in df.groupby(["strike", "type"], sort=False):
        idx   = grp.index.values
        price = grp["last_price"].values.astype(float)
        vol   = grp["volume"].values.astype(float)
        dvol  = np.concatenate([[vol[0]], np.diff(vol)])
        dvol  = np.where(dvol < 0, 0.0, dvol)
        num   = np.cumsum(price * dvol)
        den   = np.cumsum(dvol)
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap[idx] = np.where(den > 0, num / den, price)
    df["average_price"] = vwap
    return df


def load_day(csv_path: str) -> tuple[pd.DataFrame | None, list[dict]]:
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception:
        return None, []
    df = _add_average_price(df)
    panel = compute_minute_panel(df)
    if panel is None or panel.empty:
        return None, []
    events = run_session(panel)
    return panel, events


# ── Per-signal evaluation ─────────────────────────────────────────────────────

def evaluate_entry(entry_evt: dict, events: list[dict], panel: pd.DataFrame) -> dict:
    sig_ts     = pd.Timestamp(entry_evt["timestamp"])
    direction  = ENTRY_SIGNALS[entry_evt["signal"]]
    entry_spot = float(entry_evt["spot"])

    next_exit = next(
        (e for e in events
         if pd.Timestamp(e["timestamp"]) > sig_ts and e["signal"] in EXIT_SIGNALS),
        None,
    )

    false_break = False
    hold_min    = None
    if next_exit is not None:
        hold_min    = int((pd.Timestamp(next_exit["timestamp"]) - sig_ts).total_seconds() / 60)
        false_break = hold_min <= 20

    future_spot = panel[panel.index >= sig_ts]["spot"].dropna()
    if future_spot.empty:
        return {}

    eod_spot  = float(future_spot.iloc[-1])
    spot_move = eod_spot - entry_spot

    if direction == "BULLISH":
        max_fav = float((future_spot - entry_spot).max())
        max_adv = float((entry_spot - future_spot).max())
        correct = spot_move > 20
    else:
        max_fav = float((entry_spot - future_spot).max())
        max_adv = float((future_spot - entry_spot).max())
        correct = spot_move < -20

    future_30 = panel.loc[panel.index >= sig_ts].head(30)["spot"]
    future_60 = panel.loc[panel.index >= sig_ts].head(60)["spot"]
    spot_30 = future_30.iloc[-1] if not future_30.empty else eod_spot
    spot_60 = future_60.iloc[-1] if not future_60.empty else eod_spot
    correct_30 = (spot_30 - entry_spot > 20) if direction == "BULLISH" else (entry_spot - spot_30 > 20)
    correct_60 = (spot_60 - entry_spot > 20) if direction == "BULLISH" else (entry_spot - spot_60 > 20)

    return dict(
        direction=direction,
        signal_time=sig_ts,
        entry_spot=round(entry_spot, 1),
        eod_spot=round(eod_spot, 1),
        spot_move=round(spot_move, 1),
        max_fav=round(max_fav, 1),
        max_adv=round(max_adv, 1),
        correct=int(correct),
        correct_30=int(correct_30),
        correct_60=int(correct_60),
        false_break=int(false_break),
        hold_min=hold_min,
        net_score=entry_evt.get("net_score", np.nan),
    )


# ── Collect results ───────────────────────────────────────────────────────────

def collect_results(all_days: list[dict]) -> pd.DataFrame:
    rows = []
    for day in all_days:
        date   = day["date"]
        panel  = day["panel"]
        events = day["events"]

        entry_evt = next(
            (e for e in events if e["signal"] in ENTRY_SIGNALS),
            None,
        )

        if entry_evt is None:
            rows.append(dict(date=date, direction="SIDEWAYS", signal=None,
                             correct=np.nan, correct_30=np.nan, correct_60=np.nan,
                             false_break=np.nan, hold_min=np.nan,
                             entry_spot=np.nan, eod_spot=np.nan,
                             spot_move=np.nan, max_fav=np.nan, max_adv=np.nan,
                             signal_time=None, net_score=np.nan))
            continue

        ev = evaluate_entry(entry_evt, events, panel)
        if not ev:
            continue
        rows.append(dict(date=date, signal=entry_evt["signal"], **ev))

    return pd.DataFrame(rows)


# ── Print results ─────────────────────────────────────────────────────────────

def print_results(df: pd.DataFrame) -> None:
    n_days   = len(df)
    traded   = df[df["direction"] != "SIDEWAYS"]
    silent   = df[df["direction"] == "SIDEWAYS"]
    n_signal = len(traded)

    W = 84
    print(f"\n{'═' * W}")
    print(f"  REGIME ENGINE V2 (continuous rolling score)  —  {n_days} days")
    print(f"{'─' * W}")

    if n_signal == 0:
        print("  No signals fired.")
        print(f"{'═' * W}")
        return

    acc_eod = traded["correct"].mean() * 100
    acc_30  = traded["correct_30"].mean() * 100
    acc_60  = traded["correct_60"].mean() * 100
    fb_rate = traded["false_break"].mean() * 100
    avg_fav = traded["max_fav"].mean()
    avg_adv = traded["max_adv"].mean()
    cov     = n_signal / n_days * 100

    bull = traded[traded["direction"] == "BULLISH"]
    bear = traded[traded["direction"] == "BEARISH"]
    bull_acc = bull["correct"].mean() * 100 if len(bull) else 0.0
    bear_acc = bear["correct"].mean() * 100 if len(bear) else 0.0

    print(f"  Signals  : {n_signal}  ({cov:.1f}% coverage,  {len(silent)} silent days)")
    print(f"  Accuracy →  +30 min: {acc_30:.1f}%   +60 min: {acc_60:.1f}%   EOD: {acc_eod:.1f}%")
    print(f"  BULLISH  : {len(bull):>3} signals   accuracy {bull_acc:.1f}%")
    print(f"  BEARISH  : {len(bear):>3} signals   accuracy {bear_acc:.1f}%")
    print(f"  False breaks (EXIT ≤20 min): {int(traded['false_break'].sum())} / {n_signal}  ({fb_rate:.1f}%)")
    print(f"  Avg max favorable move     : {avg_fav:.1f} pts")
    print(f"  Avg max adverse move       : {avg_adv:.1f} pts")

    print(f"\n  V7 baseline (for comparison):  35 signals  24.0% cov  68.6% acc  Bull 76.9%  Bear 63.6%")
    print(f"{'─' * W}")

    print(f"\n  {'Date':<12} {'Dir':<10} {'Time':<7} {'Entry':>8} {'EOD':>8} {'Move':>7} "
          f"{'30m':>5} {'60m':>5} {'FalseBreak':>11} {'Score':>6}")
    print(f"  {'─'*12} {'─'*10} {'─'*7} {'─'*8} {'─'*8} {'─'*7} {'─'*5} {'─'*5} {'─'*11} {'─'*6}")

    for _, r in traded.sort_values("date").iterrows():
        st  = pd.Timestamp(r["signal_time"]).strftime("%H:%M") if r["signal_time"] else "—"
        mv  = f"{r['spot_move']:+.0f}"
        ok3 = "Y" if r["correct_30"] else "N"
        ok6 = "Y" if r["correct_60"] else "N"
        ok  = "✓" if r["correct"]    else "✗"
        fb  = f"YES ({r['hold_min']:.0f}m)" if r["false_break"] else "—"
        sc  = f"{r['net_score']:.0f}" if not np.isnan(r["net_score"]) else "—"
        print(f"  {str(r['date'])[:10]:<12} {r['direction']:<10} {st:<7} "
              f"{r['entry_spot']:>8.1f} {r['eod_spot']:>8.1f} {mv:>7} "
              f"{ok3:>5} {ok6:>5} {fb:>11} {sc:>6} {ok}")

    print(f"{'═' * W}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    csv_files = sorted(
        f for f in os.listdir(DATA_DIR) if f.endswith("_nifty_iv_data.csv")
    )
    print(f"Found {len(csv_files)} day files. Building V2 panels...")

    all_days = []
    failed   = 0
    for fname in csv_files:
        path  = os.path.join(DATA_DIR, fname)
        date  = pd.to_datetime(fname[:8], format="%Y%m%d").date()
        panel, events = load_day(path)
        if panel is None:
            failed += 1
            continue
        all_days.append(dict(date=date, panel=panel, events=events))

    print(f"  OK: {len(all_days)}   Failed: {failed}")

    df = collect_results(all_days)
    print_results(df)

    out_path = os.path.join(SRC_DIR, "..", "temp_files", "regime_v2_backtest.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Full results saved to: {os.path.normpath(out_path)}")


if __name__ == "__main__":
    main()
