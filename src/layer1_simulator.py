"""
Layer 1 simulator — V14-style API for testing on any date(s).

Usage:
    from layer1_simulator import run_simulation, print_grand_summary

    daily_summaries, all_trades = run_simulation(
        ['20260415', '20260416', '20260417'],
        tau=0.65,
    )
    print_grand_summary(daily_summaries, all_trades, lot_size=75)

Deployment-friendly: no saved panel parquet is read or rebuilt. For each
requested date the module reads that one CSV, builds morning features
in-memory (chaining the same per-day functions used in training: scripts
09 → 11 → 16 → 19), feeds them to the saved XGBoost model, and runs a
V14-style minute-by-minute backtest.

Strategy mapping:
  UP    → SELL ATM PE       (stop if spot drops ≥ 75 pts)
  DOWN  → SELL ATM CE       (stop if spot rises ≥ 75 pts)
  RANGE → SELL ATM STRADDLE (stop if |spot move| ≥ 75 pts)
"""

from __future__ import annotations

import importlib.util
import os
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESEARCH_SCRIPTS = os.path.join(PROJECT, "research", "scripts")
MODELS_DIR       = os.path.join(PROJECT, "models")
MODEL_PATH       = os.path.join(MODELS_DIR, "layer1_v1.pkl")
DATA_DIR         = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"

DEFAULT_ENTRY_HM = "10:30"
DEFAULT_EXIT_HM  = "15:05"
DEFAULT_STOP_PTS = 75.0


# ── 1. Load the per-day feature functions from the numeric-prefixed scripts ──
def _load_script(filename: str):
    """Import a research script whose module name starts with a digit."""
    name = "_" + os.path.splitext(filename)[0]
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(RESEARCH_SCRIPTS, filename))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_mod09 = _load_script("09_rebuild_minute_panel.py")
_mod11 = _load_script("11_morning_panel_v2.py")
_mod16 = _load_script("16_morning_panel_v3.py")
_mod19 = _load_script("19_morning_panel_v4.py")


# ── 2. Build the full feature row for ONE day, in-memory ─────────────────────
def _build_features_one_day(csv_path: str, date: pd.Timestamp) -> dict | None:
    """Return a single-row feature dict for `date` built in-memory."""
    minute_df, _summary = _mod09.process_file(csv_path)
    if minute_df is None:
        return None
    row_v2 = _mod11.morning_features(minute_df)
    if row_v2 is None:
        return None
    row_v3 = _mod16.snapshot_features(minute_df)
    if row_v3 is None:
        return None
    row_v4 = _mod19.greek_features(minute_df)
    if row_v4 is None:
        return None

    merged = {**row_v2, **row_v3, **row_v4}
    merged["date"] = pd.to_datetime(date).normalize()
    return merged


# ── 3. Feature engineering (mirrors script 24 exactly) ───────────────────────
def _add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["time_to_first_vwap_touch"] = d["time_to_first_vwap_touch"].fillna(75)
    d["abs_m_eff"] = d["m_eff"].abs()
    d["straddle_comp"] = np.where(
        d["str_open"] > 0, (d["str_open"] - d["str_1030"]) / d["str_open"], 0.0)
    d["iv_spot_div"] = -(d["iv_slope_morn"].fillna(0)) * d["m_eff"]
    d["oi_dir_confirm"] = d["oi_imb"] * d["m_eff"]
    d["pcr_dir_confirm"] = -(d["pcr_chg"].fillna(0)) * d["m_eff"]
    or_width = (d["or_hi"] - d["or_lo"]).clip(lower=1.0)
    d["or_break_strength"] = np.where(
        d["m_or_break_up"] == 1, (d["spot_1030"] - d["or_hi"]) / or_width,
        np.where(d["m_or_break_dn"] == 1, (d["or_lo"] - d["spot_1030"]) / or_width, 0.0))
    d["chop_score"] = d["vwap_cross_count"] / (d["abs_m_eff"] + 0.1)
    d["straddle_vs_range"] = d["str_1030"] / d["m_range"].clip(lower=1.0)
    d["trend_conviction"] = d["abs_m_eff"] * d["oi_imb"].abs()
    d["range_per_iv"] = d["m_range"] / d["iv_open"].clip(lower=0.01)
    d["abs_oi_imb"] = d["oi_imb"].abs()
    d["or_inside"] = ((d["m_or_break_up"] == 0) & (d["m_or_break_dn"] == 0)).astype(int)
    return d


# ── 4. Raw-CSV load for the intraday backtest leg ────────────────────────────
def _load_day_chain(csv_path: str, date: pd.Timestamp) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(
            csv_path, low_memory=False,
            usecols=["Timestamp","strike","type","underlying_price","last_price",
                     "expiry_date","top_bid_price","top_ask_price"])
    except Exception:
        return None
    df["Timestamp"]   = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    if df["Timestamp"].dt.tz is not None:
        df["Timestamp"] = df["Timestamp"].dt.tz_convert(None)
    df["ts"]          = df["Timestamp"].dt.floor("min")
    df["strike"]      = pd.to_numeric(df["strike"], errors="coerce")
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    df = df.dropna(subset=["strike", "expiry_date"])
    exps  = df["expiry_date"].unique()
    future = [e for e in exps if pd.Timestamp(e) >= date]
    if not future:
        return None
    we = min(future)
    df = df[df["expiry_date"] == we]
    df = df.sort_values("Timestamp").drop_duplicates(
        subset=["ts", "strike", "type"], keep="last")
    return df


def _mid_or_last(row) -> float:
    b = row.get("top_bid_price", np.nan)
    a = row.get("top_ask_price", np.nan)
    if b is not None and a is not None and b > 0 and a > 0 and a >= b:
        return 0.5 * (b + a)
    return float(row["last_price"])


# ── 5. Per-day backtest (V14-style) ───────────────────────────────────────────
def _backtest_one(date: pd.Timestamp, signal: str, df_chain: pd.DataFrame,
                  entry_hm: str, exit_hm: str, stop_pts: float) -> dict:
    entry_ts = date + pd.Timedelta(hours=int(entry_hm[:2]), minutes=int(entry_hm[3:]))
    exit_ts  = date + pd.Timedelta(hours=int(exit_hm[:2]),  minutes=int(exit_hm[3:]))

    base = {
        "date": date, "signal": signal,
        "action": "NA", "pnl_pts": 0.0, "exit_reason": "NA",
        "entry_spot": np.nan, "atm_strike": np.nan,
        "ce_entry": np.nan, "pe_entry": np.nan,
        "ce_exit":  np.nan, "pe_exit":  np.nan,
        "exit_spot": np.nan, "exit_time": pd.NaT,
        "max_adverse": 0.0, "duration_min": 0,
    }

    if signal == "SKIP":
        base.update(action="SKIP", exit_reason="no_signal")
        return base

    at_entry = df_chain[df_chain["ts"] == entry_ts]
    if at_entry.empty:
        diffs  = (df_chain["ts"] - entry_ts).dt.total_seconds().abs()
        within = df_chain[diffs <= 300]
        if within.empty:
            base.update(action="SKIP", exit_reason="no_data_at_entry")
            return base
        nearest = within.loc[diffs.idxmin(), "ts"]
        at_entry = df_chain[df_chain["ts"] == nearest]

    entry_spot = float(at_entry["underlying_price"].iloc[0])
    strikes    = sorted(at_entry["strike"].unique())
    atm        = min(strikes, key=lambda s: abs(s - entry_spot))

    ce_row = at_entry[(at_entry["strike"] == atm) & (at_entry["type"] == "CE")]
    pe_row = at_entry[(at_entry["strike"] == atm) & (at_entry["type"] == "PE")]
    if ce_row.empty or pe_row.empty:
        base.update(action="SKIP", exit_reason="missing_atm_premium")
        return base
    ce_entry = _mid_or_last(ce_row.iloc[0])
    pe_entry = _mid_or_last(pe_row.iloc[0])

    track = df_chain[(df_chain["strike"] == atm) &
                     (df_chain["ts"] >= entry_ts) &
                     (df_chain["ts"] <= exit_ts)].sort_values("ts")
    ce_df = track[track["type"] == "CE"].drop_duplicates("ts").set_index("ts")
    pe_df = track[track["type"] == "PE"].drop_duplicates("ts").set_index("ts")
    if ce_df.empty or pe_df.empty:
        base.update(action="SKIP", exit_reason="no_minute_track")
        return base

    ce_s   = ce_df["last_price"].astype(float)
    pe_s   = pe_df["last_price"].astype(float)
    spot_s = ce_df["underlying_price"].astype(float)

    exit_reason  = "time_exit"
    exit_ts_used = spot_s.index[-1]
    max_adv      = 0.0
    for ts in spot_s.index[1:]:
        spot = float(spot_s[ts])
        if signal == "UP":
            adverse = entry_spot - spot
        elif signal == "DOWN":
            adverse = spot - entry_spot
        else:
            adverse = abs(spot - entry_spot)
        if adverse > max_adv:
            max_adv = adverse
        if adverse >= stop_pts:
            exit_reason  = "stop"
            exit_ts_used = ts
            break

    ce_exit   = float(ce_s.loc[exit_ts_used])   if exit_ts_used in ce_s.index   else float(ce_s.iloc[-1])
    pe_exit   = float(pe_s.loc[exit_ts_used])   if exit_ts_used in pe_s.index   else float(pe_s.iloc[-1])
    exit_spot = float(spot_s.loc[exit_ts_used]) if exit_ts_used in spot_s.index else float(spot_s.iloc[-1])

    if signal == "UP":
        action, pnl_pts = "SELL_PE",        pe_entry - pe_exit
    elif signal == "DOWN":
        action, pnl_pts = "SELL_CE",        ce_entry - ce_exit
    else:
        action, pnl_pts = "SELL_STRADDLE", (ce_entry + pe_entry) - (ce_exit + pe_exit)

    base.update(
        action=action, pnl_pts=round(pnl_pts, 2), exit_reason=exit_reason,
        entry_spot=round(entry_spot, 2), atm_strike=atm,
        ce_entry=round(ce_entry, 2), pe_entry=round(pe_entry, 2),
        ce_exit=round(ce_exit, 2),   pe_exit=round(pe_exit, 2),
        exit_spot=round(exit_spot, 2), exit_time=exit_ts_used,
        max_adverse=round(max_adv, 1),
        duration_min=int((exit_ts_used - entry_ts).total_seconds() / 60),
    )
    return base


# ── 6. Core per-day inference (the "deployable" unit) ────────────────────────
def predict_day(csv_path: str, date: pd.Timestamp,
                model_artifact: dict, tau: float = 0.65) -> dict | None:
    """
    Build features for one day and return prediction. Deployment entry-point.
    Returns {pred_class, conf, signal, proba{...}, features_row} or None.
    """
    feats = _build_features_one_day(csv_path, date)
    if feats is None:
        return None

    row_df = _add_engineered(pd.DataFrame([feats]))
    X = row_df[model_artifact["features"]].fillna(0).to_numpy()
    proba = model_artifact["model"].predict_proba(X)[0]
    cls_idx = int(np.argmax(proba))
    pred_class = model_artifact["inv_map"][cls_idx]
    conf = float(proba.max())

    return {
        "pred_class": pred_class,
        "conf":       conf,
        "signal":     pred_class if conf >= tau else "SKIP",
        "p_DOWN":     float(proba[0]),
        "p_RANGE":    float(proba[1]),
        "p_UP":       float(proba[2]),
        "features":   feats,
    }


# ── 7. Verbose per-day printer ───────────────────────────────────────────────
def _print_day_detail(date: pd.Timestamp, pred: dict, trade: dict,
                      entry_hm: str, lot_size: int = 75) -> None:
    W = 90
    date_str = date.strftime("%Y-%m-%d")
    print(f"\n{'═' * W}")
    print(f"  DATE: {date_str}  |  pred={pred['pred_class']}  conf={pred['conf']:.2f}  "
          f"P(UP)={pred['p_UP']:.2f}  P(DN)={pred['p_DOWN']:.2f}  P(RNG)={pred['p_RANGE']:.2f}")
    print(f"{'═' * W}")

    sig = pred["signal"]
    if sig == "SKIP":
        print(f"  SIGNAL: SKIP  (conf below threshold)")
        print(f"{'─' * W}")
        return

    act = trade["action"]
    if act == "SKIP":
        print(f"  SIGNAL: {sig}  →  ACTION: SKIP  ({trade['exit_reason']})")
        print(f"{'─' * W}")
        return

    entry_time = date + pd.Timedelta(
        hours=int(entry_hm[:2]), minutes=int(entry_hm[3:]))
    exit_time  = trade["exit_time"]
    atm        = int(trade["atm_strike"])

    print(f"  SIGNAL: {sig:<6}  ACTION: {act}")
    print(f"{'─' * W}")

    # entry block
    if act == "SELL_PE":
        leg_entry = f"Sell ATM {atm} PE"
        entry_prem = trade["pe_entry"]
        exit_prem  = trade["pe_exit"]
        pnl_pts    = trade["pnl_pts"]
    elif act == "SELL_CE":
        leg_entry = f"Sell ATM {atm} CE"
        entry_prem = trade["ce_entry"]
        exit_prem  = trade["ce_exit"]
        pnl_pts    = trade["pnl_pts"]
    else:  # SELL_STRADDLE
        leg_entry = f"Sell ATM {atm} Straddle"
        entry_prem = trade["ce_entry"] + trade["pe_entry"]
        exit_prem  = trade["ce_exit"]  + trade["pe_exit"]
        pnl_pts    = trade["pnl_pts"]

    pnl_rs = round(pnl_pts * lot_size)

    print(f"  {'':4s}{'Leg':<30s} {'Entry Time':<12s} {'Exit Time':<12s} "
          f"{'Entry Spot':>12s} {'Exit Spot':>12s} {'ATM':>6s}")
    print(f"  {'':4s}{leg_entry:<30s} {entry_time.strftime('%H:%M'):<12s} "
          f"{pd.Timestamp(exit_time).strftime('%H:%M'):<12s} "
          f"{trade['entry_spot']:>12.2f} {trade['exit_spot']:>12.2f} {atm:>6d}")
    print(f"{'─' * W}")

    if act == "SELL_STRADDLE":
        print(f"  {'':4s}{'CE entry':>12s}  {'PE entry':>12s}  {'CE exit':>12s}  {'PE exit':>12s}")
        print(f"  {'':4s}{trade['ce_entry']:>12.2f}  {trade['pe_entry']:>12.2f}  "
              f"{trade['ce_exit']:>12.2f}  {trade['pe_exit']:>12.2f}")
    else:
        print(f"  {'':4s}{'Entry premium':>15s}  {'Exit premium':>15s}")
        print(f"  {'':4s}{entry_prem:>15.2f}  {exit_prem:>15.2f}")

    print(f"{'─' * W}")
    marker = "✓" if pnl_pts > 0 else "✗"
    print(f"  {marker}  PnL: {pnl_pts:+.2f} pts   ≈ ₹{pnl_rs:+,}  |  "
          f"Exit: {trade['exit_reason']}  |  Max adverse: {trade['max_adverse']:.1f} pts  |  "
          f"Duration: {trade['duration_min']} min")
    print(f"{'═' * W}")


# ── 8. Public API ────────────────────────────────────────────────────────────
def run_simulation(
    dates: list[str],
    tau: float = 0.65,
    entry_hm: str = DEFAULT_ENTRY_HM,
    exit_hm:  str = DEFAULT_EXIT_HM,
    stop_pts: float = DEFAULT_STOP_PTS,
    data_dir: str = DATA_DIR,
    verbose: bool = True,
    lot_size: int = 75,
) -> tuple[list[dict], list[dict]]:
    """
    Run Layer 1 simulation for a list of YYYYMMDD date strings.

    Loads the saved model once, then for each date:
      1. Builds morning features in-memory from that date's CSV.
      2. Predicts UP / DOWN / RANGE with confidence.
      3. Runs V14-style ATM backtest from 10:30 to forced exit or 75-pt stop.

    Returns
    -------
    daily_summaries : list[dict]  (one entry per date, incl. SKIP rows)
    all_trades      : list[dict]  (one entry per traded day)
    """
    artifact = joblib.load(MODEL_PATH)

    dates_norm = [pd.to_datetime(d, format="%Y%m%d" if len(str(d)) == 8 else None)
                  for d in dates]

    daily_summaries: list[dict] = []
    all_trades:       list[dict] = []

    for date in dates_norm:
        csv_path = os.path.join(data_dir, f"{date.strftime('%Y%m%d')}_nifty_iv_data.csv")
        if not os.path.exists(csv_path):
            daily_summaries.append({"date": date, "status": "no_csv",
                                     "signal": "SKIP", "pnl_pts": 0.0})
            if verbose:
                print(f"[{date.date()}] CSV missing at {csv_path}")
            continue

        pred = predict_day(csv_path, date, artifact, tau=tau)
        if pred is None:
            daily_summaries.append({"date": date, "status": "no_features",
                                     "signal": "SKIP", "pnl_pts": 0.0})
            if verbose:
                print(f"[{date.date()}] could not build features → SKIP")
            continue

        chain = _load_day_chain(csv_path, date)
        if chain is None:
            daily_summaries.append({"date": date, "status": "bad_chain",
                                     "signal": pred["signal"], "pnl_pts": 0.0})
            continue

        trade = _backtest_one(date, pred["signal"], chain, entry_hm, exit_hm, stop_pts)
        trade.update({
            "pred_class": pred["pred_class"],
            "conf":       round(pred["conf"], 4),
            "p_DOWN":     round(pred["p_DOWN"], 4),
            "p_RANGE":    round(pred["p_RANGE"], 4),
            "p_UP":       round(pred["p_UP"], 4),
        })

        summary = {
            "date":         date,
            "pred_class":   pred["pred_class"],
            "conf":         round(pred["conf"], 4),
            "signal":       pred["signal"],
            "action":       trade["action"],
            "atm_strike":   trade["atm_strike"],
            "entry_spot":   trade["entry_spot"],
            "exit_spot":    trade["exit_spot"],
            "exit_time":    trade["exit_time"],
            "ce_entry":     trade["ce_entry"],
            "pe_entry":     trade["pe_entry"],
            "ce_exit":      trade["ce_exit"],
            "pe_exit":      trade["pe_exit"],
            "pnl_pts":      trade["pnl_pts"],
            "exit_reason":  trade["exit_reason"],
            "duration_min": trade["duration_min"],
            "status":       "ok",
        }
        daily_summaries.append(summary)
        if pred["signal"] != "SKIP" and trade["action"] != "SKIP":
            all_trades.append(trade)

        if verbose:
            _print_day_detail(date, pred, trade, entry_hm, lot_size=lot_size)

    return daily_summaries, all_trades


def print_grand_summary(
    daily_summaries: list[dict],
    all_trades: list[dict],
    lot_size: int = 75,
) -> None:
    """Aggregate across all days in the run."""
    ds = pd.DataFrame(daily_summaries)
    tr = pd.DataFrame(all_trades)

    n_days  = len(ds)
    n_trade = len(tr)

    print("\n" + "=" * 72)
    print(f"  GRAND SUMMARY  ({n_days} days · {n_trade} trades · lot={lot_size})")
    print("=" * 72)

    if n_trade == 0:
        print("  No trades were taken.")
        return

    pnl_pts  = float(tr["pnl_pts"].sum())
    pnl_rs   = int(round(pnl_pts * lot_size))
    win_rate = float((tr["pnl_pts"] > 0).mean())
    avg_pnl  = float(tr["pnl_pts"].mean())
    max_win  = float(tr["pnl_pts"].max())
    max_loss = float(tr["pnl_pts"].min())
    n_stops  = int((tr["exit_reason"] == "stop").sum())

    print(f"  Coverage   : {n_trade/n_days*100:.1f}%  ({n_trade} traded / {n_days} days)")
    print(f"  Total P&L  : {pnl_pts:+.1f} pts   ≈ ₹{pnl_rs:+,} per lot")
    print(f"  Avg / trade: {avg_pnl:+.2f} pts")
    print(f"  Win rate   : {win_rate*100:.1f}%")
    print(f"  Stops hit  : {n_stops} / {n_trade}  ({n_stops/n_trade*100:.0f}%)")
    print(f"  Max win    : {max_win:+.1f} pts   Max loss: {max_loss:+.1f} pts")

    print("\n  --- by action ---")
    for act in ["SELL_PE", "SELL_CE", "SELL_STRADDLE"]:
        sub = tr[tr["action"] == act]
        if not len(sub):
            continue
        wr = (sub["pnl_pts"] > 0).mean()
        print(f"    {act:<14} n={len(sub):>3}  pnl={sub['pnl_pts'].sum():+7.1f} pts  "
              f"avg={sub['pnl_pts'].mean():+6.2f}  win={wr*100:>4.0f}%")

    print("\n  --- per-day log ---")
    cols = ["date", "pred_class", "conf", "signal", "action",
            "atm_strike", "entry_spot", "exit_spot", "exit_time",
            "ce_entry", "pe_entry", "ce_exit", "pe_exit",
            "pnl_pts", "exit_reason", "duration_min"]
    shown = ds[[c for c in cols if c in ds.columns]].copy()
    if "date" in shown.columns:
        shown["date"] = pd.to_datetime(shown["date"]).dt.strftime("%Y-%m-%d")
    if "exit_time" in shown.columns:
        shown["exit_time"] = pd.to_datetime(shown["exit_time"]).dt.strftime("%H:%M").fillna("—")
    print(shown.to_string(index=False))
    print("=" * 72)
