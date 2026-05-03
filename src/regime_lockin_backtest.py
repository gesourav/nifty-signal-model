"""
Regime Engine V1 — Lock-in Period Backtest
==========================================
Tests 4 first-signal cutoffs: 9:15 (baseline), 9:30, 9:45, 10:00

For each cutoff, only the first BULLISH / BEARISH signal that fires
*at or after* that time is considered. Signal meaning:
  BULLISH  (was ENTRY_SELL_PE) : regime says spot trending up
  BEARISH  (was ENTRY_SELL_CE) : regime says spot trending down
  SIDEWAYS : no signal fired after cutoff

"Correct" = spot moved > 20 pts in predicted direction by EOD (15:15).
"False break" = regime emitted EXIT within 20 min of entry.

Run:
    source /Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/.venv/bin/activate
    python src/regime_lockin_backtest.py
"""

from __future__ import annotations

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

from regime_engine_v1 import compute_minute_panel, get_open_features, run_session

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
CUTOFFS  = ["09:15", "09:30"]  # 09:15 = V1 baseline, 09:30 = V2 with all fixes

ENTRY_SIGNALS = {"ENTRY_SELL_PE": "BULLISH", "ENTRY_SELL_CE": "BEARISH"}
EXIT_SIGNALS  = {"EXIT", "STOP"}

EOD_TIME = pd.Timestamp("15:15").time()


# ── Data loading ──────────────────────────────────────────────────────────────

def _add_average_price(df: pd.DataFrame) -> pd.DataFrame:
    """Compute session VWAP proxy as average_price if the column is absent."""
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


def load_day(csv_path: str, date: pd.Timestamp) -> tuple[pd.DataFrame | None, list[dict]]:
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception:
        return None, []
    df = _add_average_price(df)
    panel = compute_minute_panel(df)
    if panel is None or panel.empty:
        return None, []
    open_feats = get_open_features(panel)
    events = run_session(panel, open_feats)
    return panel, events


# ── Per-signal evaluation ─────────────────────────────────────────────────────

def evaluate_entry(entry_evt: dict, events: list[dict], panel: pd.DataFrame) -> dict:
    """
    Given an entry event, compute directional outcome using EOD spot.
    Also checks whether EXIT came within 20 min (false break).
    """
    sig_ts     = pd.Timestamp(entry_evt["timestamp"])
    direction  = ENTRY_SIGNALS[entry_evt["signal"]]
    entry_spot = float(entry_evt["spot"])

    # Find first EXIT/STOP event after this entry
    next_exit = None
    for e in events:
        if pd.Timestamp(e["timestamp"]) > sig_ts and e["signal"] in EXIT_SIGNALS:
            next_exit = e
            break

    false_break = False
    hold_min    = None
    if next_exit is not None:
        hold_min    = int((pd.Timestamp(next_exit["timestamp"]) - sig_ts).total_seconds() / 60)
        false_break = hold_min <= 20

    # Spot path from entry to EOD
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

    # 30-min and 60-min spot check
    spot_30 = panel.loc[panel.index >= sig_ts].head(30)["spot"].iloc[-1] if len(panel.loc[panel.index >= sig_ts]) >= 30 else eod_spot
    spot_60 = panel.loc[panel.index >= sig_ts].head(60)["spot"].iloc[-1] if len(panel.loc[panel.index >= sig_ts]) >= 60 else eod_spot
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
        false_break=int(false_break) if false_break is not None else np.nan,
        hold_min=hold_min,
    )


# ── Per-day, per-cutoff aggregation ──────────────────────────────────────────

def collect_results(all_days: list[dict]) -> pd.DataFrame:
    rows = []
    for day in all_days:
        date   = day["date"]
        panel  = day["panel"]
        events = day["events"]

        for cutoff in CUTOFFS:
            cutoff_t = pd.Timestamp(cutoff).time()

            # First entry signal on or after cutoff
            entry_evt = next(
                (e for e in events
                 if e["signal"] in ENTRY_SIGNALS
                 and pd.Timestamp(e["timestamp"]).time() >= cutoff_t),
                None,
            )

            if entry_evt is None:
                rows.append(dict(date=date, cutoff=cutoff,
                                 direction="SIDEWAYS", signal=None,
                                 correct=np.nan, correct_30=np.nan, correct_60=np.nan,
                                 false_break=np.nan, hold_min=np.nan,
                                 entry_spot=np.nan, eod_spot=np.nan,
                                 spot_move=np.nan, max_fav=np.nan, max_adv=np.nan,
                                 signal_time=None))
                continue

            ev = evaluate_entry(entry_evt, events, panel)
            if not ev:
                continue

            rows.append(dict(date=date, cutoff=cutoff, signal=entry_evt["signal"],
                             entry_path=entry_evt.get("entry_path"), **ev))

    return pd.DataFrame(rows)


# ── Printing ──────────────────────────────────────────────────────────────────

def print_cutoff_detail(df: pd.DataFrame, cutoff: str) -> None:
    sub = df[df["cutoff"] == cutoff].copy()
    n_days   = len(sub)
    traded   = sub[sub["direction"] != "SIDEWAYS"]
    silent   = sub[sub["direction"] == "SIDEWAYS"]
    n_signal = len(traded)

    W = 78
    print(f"\n{'═' * W}")
    print(f"  CUTOFF {cutoff}  |  {n_days} days  |  {n_signal} signals  |  {len(silent)} silent")
    print(f"{'─' * W}")

    if n_signal == 0:
        print("  No signals fired after this cutoff.")
        print(f"{'═' * W}")
        return

    acc_eod = traded["correct"].mean() * 100
    acc_30  = traded["correct_30"].mean() * 100
    acc_60  = traded["correct_60"].mean() * 100
    fb_rate = traded["false_break"].mean() * 100
    avg_fav = traded["max_fav"].mean()
    avg_adv = traded["max_adv"].mean()

    bull = traded[traded["direction"] == "BULLISH"]
    bear = traded[traded["direction"] == "BEARISH"]
    bull_acc = bull["correct"].mean() * 100 if len(bull) else 0.0
    bear_acc = bear["correct"].mean() * 100 if len(bear) else 0.0

    print(f"  Directional accuracy  →  +30 min: {acc_30:.1f}%   +60 min: {acc_60:.1f}%   EOD: {acc_eod:.1f}%")
    print(f"  BULLISH: {len(bull):>3} signals  accuracy {bull_acc:.1f}%")
    print(f"  BEARISH: {len(bear):>3} signals  accuracy {bear_acc:.1f}%")
    print(f"  False breaks (EXIT ≤20 min) : {traded['false_break'].sum():.0f} / {n_signal}  ({fb_rate:.1f}%)")
    print(f"  Avg max favorable move      : {avg_fav:.1f} pts")
    print(f"  Avg max adverse move        : {avg_adv:.1f} pts")

    # Per-path breakdown
    if 'entry_path' in traded.columns:
        for path_label, path_key in [('Path A (reactive)', 'A'), ('Path B (setup)', 'B'), ('Path C (consol)', 'C')]:
            p = traded[traded['entry_path'] == path_key]
            if len(p):
                pacc = p['correct'].mean() * 100
                print(f"    {path_label}: {len(p)} signals  accuracy {pacc:.1f}%")

    print(f"\n  {'Date':<12} {'Dir':<10} {'Path':<5} {'Time':<7} {'Entry':>8} {'EOD':>8} {'Move':>7} {'30m':>5} {'60m':>5} {'FalseBreak':>11}")
    print(f"  {'─'*12} {'─'*10} {'─'*5} {'─'*7} {'─'*8} {'─'*8} {'─'*7} {'─'*5} {'─'*5} {'─'*11}")

    for _, r in traded.sort_values("date").iterrows():
        st  = pd.Timestamp(r["signal_time"]).strftime("%H:%M") if r["signal_time"] else "—"
        mv  = f"{r['spot_move']:+.0f}" if r["spot_move"] is not None else "—"
        ok  = "YES" if r["correct"]    else "NO "
        ok3 = "Y"   if r["correct_30"] else "N"
        ok6 = "Y"   if r["correct_60"] else "N"
        fb  = f"YES ({r['hold_min']:.0f}m)" if r["false_break"] else "—"
        path = r.get('entry_path') or '?'
        print(f"  {str(r['date'])[:10]:<12} {r['direction']:<10} {path:<5} {st:<7} "
              f"{r['entry_spot']:>8.1f} {r['eod_spot']:>8.1f} {mv:>7} "
              f"{ok3:>5} {ok6:>5} {fb:>11}")

    print(f"{'═' * W}")


def print_comparison(df: pd.DataFrame) -> None:
    W = 78
    print(f"\n{'#' * W}")
    print(f"  REGIME ENGINE V1 — LOCK-IN CUTOFF COMPARISON  ({df['date'].nunique()} days)")
    print(f"{'#' * W}")
    print(f"\n  {'Cutoff':<8} {'Signals':>8} {'Coverage':>10} {'Acc@30m':>9} {'Acc@60m':>9} {'AccEOD':>8} {'FalseBrk':>10} {'AvgFav':>8}")
    print(f"  {'─'*8} {'─'*8} {'─'*10} {'─'*9} {'─'*9} {'─'*8} {'─'*10} {'─'*8}")

    for cutoff in CUTOFFS:
        sub    = df[df["cutoff"] == cutoff]
        traded = sub[sub["direction"] != "SIDEWAYS"]
        if len(traded) == 0:
            print(f"  {cutoff:<8} {'0':>8}")
            continue
        n_sig  = len(traded)
        cov    = n_sig / len(sub) * 100
        a30    = traded["correct_30"].mean() * 100
        a60    = traded["correct_60"].mean() * 100
        aeod   = traded["correct"].mean() * 100
        fb     = traded["false_break"].mean() * 100
        avfav  = traded["max_fav"].mean()
        print(f"  {cutoff:<8} {n_sig:>8} {cov:>9.1f}% {a30:>8.1f}% {a60:>8.1f}% {aeod:>7.1f}% {fb:>9.1f}% {avfav:>7.1f}p")

    print(f"  {'─'*78}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    csv_files = sorted(
        f for f in os.listdir(DATA_DIR) if f.endswith("_nifty_iv_data.csv")
    )
    print(f"Found {len(csv_files)} day files. Building panels...")

    all_days  = []
    failed    = 0
    for fname in csv_files:
        path = os.path.join(DATA_DIR, fname)
        date = pd.to_datetime(fname[:8], format="%Y%m%d").date()
        panel, events = load_day(path, pd.Timestamp(date))
        if panel is None:
            failed += 1
            continue
        all_days.append(dict(date=date, panel=panel, events=events))

    print(f"  OK: {len(all_days)}   Failed: {failed}\n")

    df = collect_results(all_days)

    print_comparison(df)

    for cutoff in CUTOFFS:
        print_cutoff_detail(df, cutoff)

    # Save to CSV for further analysis
    out_path = os.path.join(SRC_DIR, "..", "temp_files", "regime_lockin_backtest.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nFull results saved to: {os.path.normpath(out_path)}")


if __name__ == "__main__":
    main()
