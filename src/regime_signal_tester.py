"""
Regime Engine V7 — Single-day signal tester
============================================
Usage:
    python src/regime_signal_tester.py /path/to/YYYYMMDD_nifty_iv_data.csv

Prints:
  - Opening context (quadrant, vol regime, DTE, straddle)
  - Every signal fired during the day with time, direction, spot, key features
  - End-of-day summary

Activate venv first:
    source /Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/.venv/bin/activate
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

from regime_engine_v1 import (
    compute_minute_panel,
    get_open_features,
    run_session,
)


# ── VWAP proxy (same as backtest) ─────────────────────────────────────────────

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


# ── Signal label helpers ───────────────────────────────────────────────────────

_SIGNAL_LABELS = {
    "ENTRY_SELL_PE": ("BULLISH", "ENTRY"),
    "ENTRY_SELL_CE": ("BEARISH", "ENTRY"),
    "REGIME_MIXED":  ("—",       "WARNING"),
    "EXIT":          ("—",       "EXIT"),
    "STOP":          ("—",       "STOP"),
}

_DIRECTION_COLOR = {
    "BULLISH": "▲",
    "BEARISH": "▼",
    "—":       "◈",
}

_PATH_LABELS = {
    "A": "Path A  (reactive)",
    "B": "Path B  (skew-setup)",
    "C": "Path C  (consol-breakout)",
    None: "—",
}


# ── Main ──────────────────────────────────────────────────────────────────────

def run_tester(csv_path: str) -> None:
    if not os.path.exists(csv_path):
        print(f"ERROR: file not found → {csv_path}")
        sys.exit(1)

    print(f"\nLoading: {os.path.basename(csv_path)}")

    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        print(f"ERROR reading CSV: {e}")
        sys.exit(1)

    df = _add_average_price(df)
    panel = compute_minute_panel(df)

    if panel is None or panel.empty:
        print("ERROR: could not build minute panel — check CSV format.")
        sys.exit(1)

    open_feats = get_open_features(panel)
    events     = run_session(panel, open_feats)

    date_str  = panel.index[0].strftime("%Y-%m-%d")
    eod_spot  = panel["spot"].dropna().iloc[-1]
    open_spot = panel["spot"].dropna().iloc[0]
    day_move  = eod_spot - open_spot

    W = 80
    print(f"\n{'═' * W}")
    print(f"  REGIME ENGINE V7  —  {date_str}")
    print(f"{'─' * W}")

    # Opening context
    q     = open_feats.get("quadrant", "?")
    dte   = open_feats.get("dte", "?")
    vreg  = open_feats.get("vol_regime", "?")
    sz    = open_feats.get("straddle_pct_open", float("nan"))
    szz   = open_feats.get("straddle_pct_z", float("nan"))
    panic = "YES ⚠" if (not np.isnan(szz) and szz > 2.5) else "no"

    quadrant_desc = {
        "A": "A — POS GEX + NORMAL SKEW  (range day, signals suppressed)",
        "B": "B — POS GEX + STEEP SKEW   (trap, BULLISH suppressed)",
        "C": "C — NEG GEX + STEEP SKEW   (crash setup, BULLISH suppressed)",
        "D": "D — NEG GEX + NORMAL SKEW  (stealth, both OK, higher BULL threshold)",
    }.get(q, q)

    print(f"  Open spot    : {open_spot:.1f}")
    print(f"  DTE          : {dte}")
    print(f"  Quadrant     : {quadrant_desc}")
    print(f"  Vol regime   : {vreg}  (straddle {sz:.2f}%,  z={szz:.2f})")
    print(f"  Panic vol    : {panic}")
    print(f"{'─' * W}")

    # Signal table header
    entry_events = [e for e in events if e["signal"] in ("ENTRY_SELL_PE", "ENTRY_SELL_CE")]
    other_events = [e for e in events if e["signal"] not in ("ENTRY_SELL_PE", "ENTRY_SELL_CE")]

    if not events:
        print("  No signals fired today.")
    else:
        print(f"  {'Time':<7} {'Signal':<9} {'Dir':<8} {'Spot':>8} {'ce_av':>6} {'pe_av':>6} {'iv_skew':>8}  {'Path'}")
        print(f"  {'─'*7} {'─'*9} {'─'*8} {'─'*8} {'─'*6} {'─'*6} {'─'*8}  {'─'*22}")

        for e in events:
            ts  = pd.Timestamp(e["timestamp"]).strftime("%H:%M")
            sig = e["signal"]
            dir_label, sig_type = _SIGNAL_LABELS.get(sig, ("—", sig))
            arrow = _DIRECTION_COLOR.get(dir_label, " ")
            spot  = e.get("spot", np.nan)
            ce    = e.get("ce_av_5m", np.nan)
            pe    = e.get("pe_av_5m", np.nan)
            path  = _PATH_LABELS.get(e.get("entry_path"), "—")

            # Fetch iv_skew from panel at this timestamp
            try:
                iv_sk = panel.loc[pd.Timestamp(e["timestamp"]), "iv_skew"]
                iv_sk_str = f"{iv_sk:>8.2f}"
            except Exception:
                iv_sk_str = "       —"

            ce_str = f"{ce:>6.3f}" if not np.isnan(ce) else "     —"
            pe_str = f"{pe:>6.3f}" if not np.isnan(pe) else "     —"
            sp_str = f"{spot:>8.1f}" if not np.isnan(spot) else "       —"

            print(f"  {ts:<7} {sig_type:<9} {arrow} {dir_label:<7} {sp_str} {ce_str} {pe_str} {iv_sk_str}  {path}")

    print(f"{'─' * W}")

    # EOD summary
    dir_char = "▲ UP" if day_move >= 0 else "▼ DOWN"
    print(f"  EOD: {open_spot:.1f} → {eod_spot:.1f}  ({day_move:+.0f} pts)  {dir_char}")
    print(f"  Signals fired: {len(entry_events)} entries + {len(other_events)} exits/warnings")

    if entry_events:
        print(f"\n  Entry detail:")
        for e in entry_events:
            ts        = pd.Timestamp(e["timestamp"]).strftime("%H:%M")
            dir_label = _SIGNAL_LABELS[e["signal"]][0]
            spot      = e.get("spot", np.nan)
            path      = e.get("entry_path", "?")
            path_desc = _PATH_LABELS.get(path, path)

            # Rough EOD outcome
            future = panel.loc[panel.index >= pd.Timestamp(e["timestamp"]), "spot"].dropna()
            if not future.empty:
                move = future.iloc[-1] - spot
                if dir_label == "BULLISH":
                    outcome = f"+{move:.0f} pts EOD" if move > 0 else f"{move:.0f} pts EOD"
                else:
                    outcome = f"+{-move:.0f} pts EOD" if move < 0 else f"{move:.0f} pts EOD"
            else:
                outcome = "—"

            print(f"    {ts}  {dir_label:<8}  entry={spot:.1f}  {path_desc}  →  {outcome}")

    print(f"{'═' * W}\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    run_tester(sys.argv[1])
