"""
Hybrid Regime Test
==================
Three approaches compared against V7 baseline (35 sig, 24% cov, 68.6% acc):

  A. V2-with-gates  : V2 continuous scoring + hard iv_skew gate
                      BULLISH blocked when iv_skew > 1.5 (elevated fear = trap)
                      BEARISH blocked when iv_skew < 0.8 (low fear = mechanical VWAP gap)

  B. V7+V2-hybrid   : V7 for primary signals, V2 supplements on V7-silent days only.
                      V2 uses best-of-sweep params (lookback=15, score=7, confirm=8).
                      Silent-day V2 has stricter entry: score 8 only (max conviction).

  C. V7+V2-hybrid-X : Same hybrid but also apply iv_skew gate to V2's supplement signals.

Run:
    source /Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/.venv/bin/activate
    python src/regime_hybrid_test.py
"""

from __future__ import annotations

import os
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
sys.path.insert(0, SRC_DIR)

from regime_engine_v1 import (
    compute_minute_panel as v1_compute_panel,
    get_open_features,
    run_session as v1_run_session,
)

ENTRY_SIGS = {"ENTRY_SELL_PE": "BULLISH", "ENTRY_SELL_CE": "BEARISH"}
EXIT_SIGS  = {"EXIT", "STOP"}


# ── V2-style panel builder (parameterised) ────────────────────────────────────

def _add_average_price(df):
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


def compute_v2_panel(df, lookback=15, vel_window=15):
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    for col in ["strike", "last_price", "average_price", "implied_volatility", "oi", "underlying_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Timestamp", "strike", "last_price"])
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    trade_date  = df["Timestamp"].dt.normalize().iloc[0]
    future_exps = df[df["expiry_date"] >= trade_date]["expiry_date"].dropna().unique()
    if len(future_exps) == 0:
        return pd.DataFrame()
    df = df[df["expiry_date"] == min(future_exps)].copy()

    rows = []
    for ts, grp in df.groupby(pd.Grouper(key="Timestamp", freq="1min")):
        if grp.empty: continue
        spot = grp["underlying_price"].iloc[-1]
        if pd.isna(spot) or spot <= 0: continue
        ce = grp[grp["type"] == "CE"].copy()
        pe = grp[grp["type"] == "PE"].copy()
        if ce.empty or pe.empty: continue

        ce_v = ce[ce["average_price"] > 0]
        pe_v = pe[pe["average_price"] > 0]
        ce_av = (ce_v["last_price"] > ce_v["average_price"]).mean() if len(ce_v) > 2 else np.nan
        pe_av = (pe_v["last_price"] > pe_v["average_price"]).mean() if len(pe_v) > 2 else np.nan

        ce_oi = ce["oi"].sum(); pe_oi = pe["oi"].sum()
        ce_wiv = (ce["implied_volatility"] * ce["oi"]).sum() / ce_oi if ce_oi > 0 else np.nan
        pe_wiv = (pe["implied_volatility"] * pe["oi"]).sum() / pe_oi if pe_oi > 0 else np.nan
        iv_skew = (pe_wiv - ce_wiv) if not (pd.isna(ce_wiv) or pd.isna(pe_wiv)) else np.nan

        rows.append({"timestamp": ts, "spot": spot, "ce_av": ce_av, "pe_av": pe_av, "iv_skew": iv_skew})

    if not rows:
        return pd.DataFrame()
    panel = pd.DataFrame(rows).set_index("timestamp")
    panel["ce_av_fast"]  = panel["ce_av"].rolling(lookback, min_periods=2).mean()
    panel["pe_av_fast"]  = panel["pe_av"].rolling(lookback, min_periods=2).mean()
    panel["iv_skew_vel"] = panel["iv_skew"].diff(vel_window)
    return panel


# ── V2 scoring ────────────────────────────────────────────────────────────────

def v2_score(ce_av, pe_av, iv_vel):
    bull = bear = 0
    if not np.isnan(ce_av):
        if   ce_av >= 0.70: bull += 3
        elif ce_av >= 0.55: bull += 2
        elif ce_av >= 0.40: bull += 1
        if   ce_av <= 0.15: bear += 2
        elif ce_av <= 0.35: bear += 1
    if not np.isnan(pe_av):
        if   pe_av >= 0.70: bear += 3
        elif pe_av >= 0.55: bear += 2
        elif pe_av >= 0.40: bear += 1
        if   pe_av <= 0.15: bull += 2
        elif pe_av <= 0.35: bull += 1
    if not np.isnan(iv_vel):
        if   iv_vel < -0.40: bull += 3
        elif iv_vel < -0.10: bull += 2
        elif iv_vel <  0.0:  bull += 1
        if   iv_vel >  0.40: bear += 3
        elif iv_vel >  0.10: bear += 2
        elif iv_vel >  0.0:  bear += 1
    return bull, bear, bull - bear


def run_v2_engine(panel, entry_score=7, confirm_min=8, apply_skew_gate=False):
    """
    Simplified V2 engine — first entry only (for supplement use).
    apply_skew_gate: BULLISH blocked when iv_skew > 1.5; BEARISH blocked when iv_skew < 0.8
    """
    LOCK_BEFORE = pd.Timestamp("09:30").time()
    LOCK_AFTER  = pd.Timestamp("13:30").time()

    entry_cnt = 0
    events = []

    for ts, row in panel.iterrows():
        ce_av  = row.get("ce_av_fast",  np.nan)
        pe_av  = row.get("pe_av_fast",  np.nan)
        iv_vel = row.get("iv_skew_vel", np.nan)
        iv_sk  = row.get("iv_skew",     np.nan)
        spot   = row.get("spot",        np.nan)
        _, _, net = v2_score(ce_av, pe_av, iv_vel)

        ts_time = ts.time()
        if not (LOCK_BEFORE <= ts_time <= LOCK_AFTER):
            entry_cnt = max(0, entry_cnt - 1) if entry_cnt > 0 else min(0, entry_cnt + 1)
            continue

        if net >= entry_score:
            entry_cnt += 1
        elif net <= -entry_score:
            entry_cnt -= 1
        else:
            entry_cnt = max(0, entry_cnt - 1) if entry_cnt > 0 else min(0, entry_cnt + 1)

        if entry_cnt >= confirm_min:
            bull_ok = not (apply_skew_gate and not np.isnan(iv_sk) and iv_sk > 1.5)
            if bull_ok:
                events.append({"timestamp": ts, "signal": "ENTRY_SELL_PE", "spot": spot,
                                "ce_av_fast": ce_av, "pe_av_fast": pe_av,
                                "iv_skew_vel": iv_vel, "net_score": net, "source": "V2"})
                break

        elif entry_cnt <= -confirm_min:
            bear_ok = not (apply_skew_gate and not np.isnan(iv_sk) and iv_sk < 0.8)
            if bear_ok:
                events.append({"timestamp": ts, "signal": "ENTRY_SELL_CE", "spot": spot,
                                "ce_av_fast": ce_av, "pe_av_fast": pe_av,
                                "iv_skew_vel": iv_vel, "net_score": net, "source": "V2"})
                break

    return events


# ── Evaluation helper ─────────────────────────────────────────────────────────

def eval_entry(sig_ts, direction, entry_spot, events, panel):
    next_exit = next((e for e in events
                      if pd.Timestamp(e["timestamp"]) > sig_ts and e.get("signal") in EXIT_SIGS), None)
    hold_min = false_break = None
    if next_exit:
        hold_min    = int((pd.Timestamp(next_exit["timestamp"]) - sig_ts).total_seconds() / 60)
        false_break = hold_min <= 20

    future = panel[panel.index >= sig_ts]["spot"].dropna()
    if future.empty:
        return None
    eod_spot  = float(future.iloc[-1])
    spot_move = eod_spot - entry_spot
    correct   = (spot_move > 20) if direction == "BULLISH" else (spot_move < -20)
    max_fav   = float((future - entry_spot).max()) if direction == "BULLISH" else float((entry_spot - future).max())

    return dict(direction=direction, correct=int(correct),
                false_break=int(false_break) if false_break is not None else 0,
                hold_min=hold_min, eod_spot=round(eod_spot, 1),
                spot_move=round(spot_move, 1), max_fav=round(max_fav, 1),
                entry_spot=round(entry_spot, 1))


# ── Per-approach results ──────────────────────────────────────────────────────

def summarise(results, label, n_days):
    traded = [r for r in results if r is not None]
    if not traded:
        print(f"\n  {label}: no signals")
        return

    n  = len(traded)
    acc = np.mean([r["correct"] for r in traded]) * 100
    fb  = np.mean([r["false_break"] for r in traded]) * 100
    fav = np.mean([r["max_fav"] for r in traded])
    cov = n / n_days * 100
    bull = [r for r in traded if r["direction"] == "BULLISH"]
    bear = [r for r in traded if r["direction"] == "BEARISH"]
    bull_acc = np.mean([r["correct"] for r in bull]) * 100 if bull else 0.0
    bear_acc = np.mean([r["correct"] for r in bear]) * 100 if bear else 0.0

    W = 82
    print(f"\n{'═' * W}")
    print(f"  {label}")
    print(f"{'─' * W}")
    print(f"  Signals  : {n}  ({cov:.1f}% coverage)")
    print(f"  Accuracy →  EOD: {acc:.1f}%")
    print(f"  BULLISH  : {len(bull):>3} signals   accuracy {bull_acc:.1f}%")
    print(f"  BEARISH  : {len(bear):>3} signals   accuracy {bear_acc:.1f}%")
    print(f"  False breaks (EXIT ≤20 min): {int(sum(r['false_break'] for r in traded))} / {n}  ({fb:.1f}%)")
    print(f"  Avg max favorable move     : {fav:.1f} pts")
    print(f"{'─' * W}")
    print(f"  V7 baseline:  35 signals  24.0% cov  68.6% acc  Bull 76.9%  Bear 63.6%")
    print(f"{'═' * W}")
    return dict(n=n, cov=cov, acc=acc, bull_acc=bull_acc, bear_acc=bear_acc, fb=fb, fav=fav)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    csv_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith("_nifty_iv_data.csv"))
    print(f"Loading {len(csv_files)} days...")

    days = []
    for fname in csv_files:
        path = os.path.join(DATA_DIR, fname)
        date = pd.to_datetime(fname[:8], format="%Y%m%d").date()
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        df = _add_average_price(df)

        # V1 panel + events
        v1_panel = v1_compute_panel(df)
        if v1_panel is None or v1_panel.empty:
            continue
        open_feats = get_open_features(v1_panel)
        v1_events  = v1_run_session(v1_panel, open_feats)

        # V2 panel (best sweep params: lookback=15)
        v2_panel = compute_v2_panel(df, lookback=15)

        days.append(dict(date=date, df=df, v1_panel=v1_panel, v1_events=v1_events, v2_panel=v2_panel))

    print(f"  OK: {len(days)} days\n")
    n_days = len(days)

    # ── Approach A: V2 with hard iv_skew gates ────────────────────────────────
    results_a = []
    for d in days:
        if d["v2_panel"].empty:
            results_a.append(None); continue
        events = run_v2_engine(d["v2_panel"], entry_score=7, confirm_min=8, apply_skew_gate=True)
        entry = next((e for e in events if e["signal"] in ENTRY_SIGS), None)
        if entry is None:
            results_a.append(None); continue
        r = eval_entry(pd.Timestamp(entry["timestamp"]), ENTRY_SIGS[entry["signal"]],
                       float(entry["spot"]), events, d["v2_panel"])
        results_a.append(r)

    # ── Approach B: V7 primary + V2 supplement on V7-silent days ─────────────
    results_b = []
    b_detail  = []
    for d in days:
        # Does V7 fire?
        v1_entry = next((e for e in d["v1_events"] if e["signal"] in ENTRY_SIGS), None)
        if v1_entry is not None:
            r = eval_entry(pd.Timestamp(v1_entry["timestamp"]),
                           ENTRY_SIGS[v1_entry["signal"]],
                           float(v1_entry["spot"]), d["v1_events"], d["v1_panel"])
            results_b.append(r)
            b_detail.append(dict(date=d["date"], source="V7"))
            continue

        # V7 silent → try V2 supplement (score=7, confirm=8)
        if d["v2_panel"].empty:
            results_b.append(None); b_detail.append(dict(date=d["date"], source="silent")); continue
        events_v2 = run_v2_engine(d["v2_panel"], entry_score=7, confirm_min=8, apply_skew_gate=False)
        entry = next((e for e in events_v2 if e["signal"] in ENTRY_SIGS), None)
        if entry is None:
            results_b.append(None); b_detail.append(dict(date=d["date"], source="silent")); continue
        r = eval_entry(pd.Timestamp(entry["timestamp"]), ENTRY_SIGS[entry["signal"]],
                       float(entry["spot"]), events_v2, d["v2_panel"])
        results_b.append(r)
        b_detail.append(dict(date=d["date"], source="V2_supp"))

    # ── Approach C: V7 primary + V2-gated supplement ─────────────────────────
    results_c = []
    c_detail  = []
    for d in days:
        v1_entry = next((e for e in d["v1_events"] if e["signal"] in ENTRY_SIGS), None)
        if v1_entry is not None:
            r = eval_entry(pd.Timestamp(v1_entry["timestamp"]),
                           ENTRY_SIGS[v1_entry["signal"]],
                           float(v1_entry["spot"]), d["v1_events"], d["v1_panel"])
            results_c.append(r)
            c_detail.append(dict(date=d["date"], source="V7"))
            continue

        if d["v2_panel"].empty:
            results_c.append(None); c_detail.append(dict(date=d["date"], source="silent")); continue
        events_v2 = run_v2_engine(d["v2_panel"], entry_score=7, confirm_min=8, apply_skew_gate=True)
        entry = next((e for e in events_v2 if e["signal"] in ENTRY_SIGS), None)
        if entry is None:
            results_c.append(None); c_detail.append(dict(date=d["date"], source="silent")); continue
        r = eval_entry(pd.Timestamp(entry["timestamp"]), ENTRY_SIGS[entry["signal"]],
                       float(entry["spot"]), events_v2, d["v2_panel"])
        results_c.append(r)
        c_detail.append(dict(date=d["date"], source="V2_supp_gated"))

    # ── Approach D: Strictest hybrid — V7 primary + V2 max-score supplement ──
    results_d = []
    d_detail  = []
    for d in days:
        v1_entry = next((e for e in d["v1_events"] if e["signal"] in ENTRY_SIGS), None)
        if v1_entry is not None:
            r = eval_entry(pd.Timestamp(v1_entry["timestamp"]),
                           ENTRY_SIGS[v1_entry["signal"]],
                           float(v1_entry["spot"]), d["v1_events"], d["v1_panel"])
            results_d.append(r)
            d_detail.append(dict(date=d["date"], source="V7"))
            continue

        if d["v2_panel"].empty:
            results_d.append(None); d_detail.append(dict(date=d["date"], source="silent")); continue
        # score=8 (absolute max conviction), confirm=8, skew gate on
        events_v2 = run_v2_engine(d["v2_panel"], entry_score=8, confirm_min=8, apply_skew_gate=True)
        entry = next((e for e in events_v2 if e["signal"] in ENTRY_SIGS), None)
        if entry is None:
            results_d.append(None); d_detail.append(dict(date=d["date"], source="silent")); continue
        r = eval_entry(pd.Timestamp(entry["timestamp"]), ENTRY_SIGS[entry["signal"]],
                       float(entry["spot"]), events_v2, d["v2_panel"])
        results_d.append(r)
        d_detail.append(dict(date=d["date"], source="V2_max"))

    # ── Print results ─────────────────────────────────────────────────────────
    summarise(results_a, "A  V2 + hard iv_skew gate  (lookback=15, score=7, confirm=8)", n_days)
    s_b = summarise(results_b, "B  V7 primary + V2 supplement on silent days  (score=7, confirm=8)", n_days)
    s_c = summarise(results_c, "C  V7 primary + V2-gated supplement  (score=7, confirm=8, skew gate)", n_days)
    s_d = summarise(results_d, "D  V7 primary + V2 max-conviction supplement  (score=8, confirm=8, skew gate)", n_days)

    # ── V2 supplement accuracy in isolation (B) ───────────────────────────────
    supp_b = [(r, det) for r, det in zip(results_b, b_detail) if det["source"] == "V2_supp" and r is not None]
    if supp_b:
        supp_acc = np.mean([r["correct"] for r, _ in supp_b]) * 100
        supp_bull = [r for r, _ in supp_b if r["direction"] == "BULLISH"]
        supp_bear = [r for r, _ in supp_b if r["direction"] == "BEARISH"]
        bull_a = np.mean([r["correct"] for r in supp_bull]) * 100 if supp_bull else 0.0
        bear_a = np.mean([r["correct"] for r in supp_bear]) * 100 if supp_bear else 0.0
        print(f"\n  V2 supplement signals in isolation (B, on V7-silent days):")
        print(f"    {len(supp_b)} signals  |  acc {supp_acc:.1f}%  |  Bull {len(supp_bull)} @ {bull_a:.1f}%  |  Bear {len(supp_bear)} @ {bear_a:.1f}%")

    supp_c = [(r, det) for r, det in zip(results_c, c_detail) if det["source"] == "V2_supp_gated" and r is not None]
    if supp_c:
        supp_acc = np.mean([r["correct"] for r, _ in supp_c]) * 100
        supp_bull = [r for r, _ in supp_c if r["direction"] == "BULLISH"]
        supp_bear = [r for r, _ in supp_c if r["direction"] == "BEARISH"]
        bull_a = np.mean([r["correct"] for r in supp_bull]) * 100 if supp_bull else 0.0
        bear_a = np.mean([r["correct"] for r in supp_bear]) * 100 if supp_bear else 0.0
        print(f"\n  V2-gated supplement signals in isolation (C, on V7-silent days):")
        print(f"    {len(supp_c)} signals  |  acc {supp_acc:.1f}%  |  Bull {len(supp_bull)} @ {bull_a:.1f}%  |  Bear {len(supp_bear)} @ {bear_a:.1f}%")

    supp_d = [(r, det) for r, det in zip(results_d, d_detail) if det["source"] == "V2_max" and r is not None]
    if supp_d:
        supp_acc = np.mean([r["correct"] for r, _ in supp_d]) * 100
        supp_bull = [r for r, _ in supp_d if r["direction"] == "BULLISH"]
        supp_bear = [r for r, _ in supp_d if r["direction"] == "BEARISH"]
        bull_a = np.mean([r["correct"] for r in supp_bull]) * 100 if supp_bull else 0.0
        bear_a = np.mean([r["correct"] for r in supp_bear]) * 100 if supp_bear else 0.0
        print(f"\n  V2-max supplement signals in isolation (D, on V7-silent days):")
        print(f"    {len(supp_d)} signals  |  acc {supp_acc:.1f}%  |  Bull {len(supp_bull)} @ {bull_a:.1f}%  |  Bear {len(supp_bear)} @ {bear_a:.1f}%")

    print()


if __name__ == "__main__":
    main()
