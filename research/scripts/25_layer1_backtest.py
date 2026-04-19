"""
Script 25: Layer 1 V14-style backtest.

Uses OOF predictions (script 24) as honest out-of-sample signals.
For each day, opens an ATM position at 10:30 based on the signal:
  UP    → SELL ATM PE       (stop if spot drops ≥ 75 pts)
  DOWN  → SELL ATM CE       (stop if spot rises ≥ 75 pts)
  RANGE → SELL ATM STRADDLE (stop if |spot move| ≥ 75 pts)
Forced exit at 15:05 if no stop triggered.

Sweeps τ ∈ {0.40, 0.50, 0.65, 0.80} and reports per-day and aggregate P&L.

Outputs:
  research/outputs/layer1_backtest_log_tau{τ}.csv  — per-day trade log
  research/outputs/layer1_backtest_report.md       — aggregated summary
"""

from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
DATA_DIR   = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OOF_PATH   = os.path.join(OUT_DIR, "layer1_oof.parquet")
REPORT     = os.path.join(OUT_DIR, "layer1_backtest_report.md")

ENTRY_HM   = "10:30"
EXIT_HM    = "15:05"
STOP_PTS   = 75.0
LOT_SIZE   = 75  # Nifty lot (current)
TAU_GRID   = [0.40, 0.50, 0.65, 0.80]


def raw_csv_path(date) -> str | None:
    date_str = pd.to_datetime(date).strftime("%Y%m%d")
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    return path if os.path.exists(path) else None


def load_day_chain(csv_path: str, date) -> pd.DataFrame | None:
    """Load raw CSV filtered to the nearest-weekly expiry, minute-floored."""
    try:
        df = pd.read_csv(csv_path, low_memory=False,
                         usecols=["Timestamp","strike","type","underlying_price",
                                  "last_price","expiry_date","top_bid_price","top_ask_price"])
    except Exception:
        return None

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    if df["Timestamp"].dt.tz is not None:
        df["Timestamp"] = df["Timestamp"].dt.tz_convert(None)
    df["ts"]          = df["Timestamp"].dt.floor("min")
    df["strike"]      = pd.to_numeric(df["strike"], errors="coerce")
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    df = df.dropna(subset=["strike", "expiry_date"])

    # Pick nearest-weekly expiry
    date_t = pd.to_datetime(date)
    exps   = df["expiry_date"].unique()
    future = [e for e in exps if pd.Timestamp(e) >= date_t]
    if not future:
        return None
    we = min(future)
    df = df[df["expiry_date"] == we]

    # 1-min dedup
    df = df.sort_values("Timestamp").drop_duplicates(
        subset=["ts", "strike", "type"], keep="last"
    )
    return df


def mid_or_last(row) -> float:
    """Prefer (bid+ask)/2 if both > 0, else last_price."""
    b = row.get("top_bid_price", np.nan)
    a = row.get("top_ask_price", np.nan)
    if b is not None and a is not None and b > 0 and a > 0 and a >= b:
        return 0.5 * (b + a)
    return float(row["last_price"])


def backtest_day(date, signal, df_chain) -> dict:
    """Run V14-style backtest for one day given a signal."""
    date_t   = pd.to_datetime(date)
    entry_ts = date_t + pd.Timedelta(hours=int(ENTRY_HM[:2]),  minutes=int(ENTRY_HM[3:]))
    exit_ts  = date_t + pd.Timedelta(hours=int(EXIT_HM[:2]),   minutes=int(EXIT_HM[3:]))

    base = {
        "date": date_t, "signal": signal,
        "action": "NA", "pnl_pts": 0.0, "exit_reason": "NA",
        "entry_spot": np.nan, "atm_strike": np.nan,
        "ce_entry": np.nan, "pe_entry": np.nan,
        "ce_exit": np.nan, "pe_exit": np.nan,
        "exit_spot": np.nan, "exit_time": pd.NaT,
        "max_adverse": 0.0, "duration_min": 0,
    }

    if signal == "SKIP" or signal is None:
        base.update(action="SKIP", exit_reason="no_signal")
        return base

    # Entry snapshot (at or nearest within 5 min)
    at_entry = df_chain[df_chain["ts"] == entry_ts]
    if at_entry.empty:
        diffs = (df_chain["ts"] - entry_ts).dt.total_seconds().abs()
        within = df_chain[diffs <= 300]
        if within.empty:
            base.update(action="SKIP", exit_reason="no_data_at_entry")
            return base
        nearest_ts = within.loc[diffs.idxmin(), "ts"]
        at_entry = df_chain[df_chain["ts"] == nearest_ts]

    entry_spot = float(at_entry["underlying_price"].iloc[0])
    strikes    = sorted(at_entry["strike"].unique())
    atm_strike = min(strikes, key=lambda s: abs(s - entry_spot))

    ce_row = at_entry[(at_entry["strike"] == atm_strike) & (at_entry["type"] == "CE")]
    pe_row = at_entry[(at_entry["strike"] == atm_strike) & (at_entry["type"] == "PE")]
    if ce_row.empty or pe_row.empty:
        base.update(action="SKIP", exit_reason="missing_atm_premium")
        return base
    ce_entry = mid_or_last(ce_row.iloc[0])
    pe_entry = mid_or_last(pe_row.iloc[0])

    # Build minute-by-minute trajectory for the entry strike
    track = df_chain[(df_chain["strike"] == atm_strike) &
                     (df_chain["ts"] >= entry_ts) &
                     (df_chain["ts"] <= exit_ts)].sort_values("ts")
    ce_df = track[track["type"] == "CE"].drop_duplicates("ts").set_index("ts")
    pe_df = track[track["type"] == "PE"].drop_duplicates("ts").set_index("ts")
    if ce_df.empty or pe_df.empty:
        base.update(action="SKIP", exit_reason="no_minute_track")
        return base

    ce_series   = ce_df["last_price"].astype(float)
    pe_series   = pe_df["last_price"].astype(float)
    spot_series = ce_df["underlying_price"].astype(float)

    # Walk forward, check stop
    exit_reason   = "time_exit"
    exit_ts_used  = spot_series.index[-1]
    max_adv       = 0.0

    minute_idx = spot_series.index.tolist()
    for ts in minute_idx[1:]:  # skip the entry minute itself
        spot = float(spot_series[ts])
        if signal == "UP":
            adverse = entry_spot - spot       # sold PE; bad if spot falls
        elif signal == "DOWN":
            adverse = spot - entry_spot       # sold CE; bad if spot rises
        else:  # RANGE
            adverse = abs(spot - entry_spot)  # straddle; bad either way
        if adverse > max_adv:
            max_adv = adverse
        if adverse >= STOP_PTS:
            exit_reason  = "stop"
            exit_ts_used = ts
            break

    ce_exit   = float(ce_series.loc[exit_ts_used])   if exit_ts_used in ce_series.index   else float(ce_series.iloc[-1])
    pe_exit   = float(pe_series.loc[exit_ts_used])   if exit_ts_used in pe_series.index   else float(pe_series.iloc[-1])
    exit_spot = float(spot_series.loc[exit_ts_used]) if exit_ts_used in spot_series.index else float(spot_series.iloc[-1])

    if signal == "UP":
        action  = "SELL_PE"
        pnl_pts = pe_entry - pe_exit
    elif signal == "DOWN":
        action  = "SELL_CE"
        pnl_pts = ce_entry - ce_exit
    else:
        action  = "SELL_STRADDLE"
        pnl_pts = (ce_entry + pe_entry) - (ce_exit + pe_exit)

    base.update(
        action=action, pnl_pts=round(pnl_pts, 2), exit_reason=exit_reason,
        entry_spot=round(entry_spot, 2), atm_strike=atm_strike,
        ce_entry=round(ce_entry, 2), pe_entry=round(pe_entry, 2),
        ce_exit=round(ce_exit, 2),   pe_exit=round(pe_exit, 2),
        exit_spot=round(exit_spot, 2), exit_time=exit_ts_used,
        max_adverse=round(max_adv, 1),
        duration_min=int((exit_ts_used - entry_ts).total_seconds() / 60),
    )
    return base


def pick_signal(row, tau: float) -> str:
    """Return predicted class if confidence >= tau, else SKIP."""
    if row["pred_conf"] >= tau:
        return row["pred_class"]
    return "SKIP"


def run_backtest(oof: pd.DataFrame, tau: float) -> pd.DataFrame:
    logs = []
    skipped_no_csv = 0
    for _, row in oof.iterrows():
        signal = pick_signal(row, tau)
        csv_path = raw_csv_path(row["date"])
        if csv_path is None:
            skipped_no_csv += 1
            logs.append({"date": row["date"], "signal": signal, "action": "SKIP",
                         "pnl_pts": 0.0, "exit_reason": "no_csv_file"})
            continue
        chain = load_day_chain(csv_path, row["date"])
        if chain is None:
            logs.append({"date": row["date"], "signal": signal, "action": "SKIP",
                         "pnl_pts": 0.0, "exit_reason": "bad_chain"})
            continue
        res = backtest_day(row["date"], signal, chain)
        res["pred_conf"]   = float(row["pred_conf"])
        res["target_pnl"]  = row["target_pnl"]
        res["day_net"]     = float(row["day_net"])
        res["dte"]         = int(row["dte"])
        logs.append(res)
    if skipped_no_csv:
        print(f"  [τ={tau}] {skipped_no_csv} days had no matching raw CSV")
    return pd.DataFrame(logs)


def summarize(log: pd.DataFrame) -> dict:
    traded = log[log["action"] != "SKIP"].copy()
    n_total = len(log)
    n_trade = len(traded)
    pnl_sum = traded["pnl_pts"].sum() if n_trade else 0.0

    per_action = {}
    for act in ["SELL_PE", "SELL_CE", "SELL_STRADDLE"]:
        sub = traded[traded["action"] == act]
        if len(sub):
            per_action[act] = {
                "n":        int(len(sub)),
                "pnl":      round(sub["pnl_pts"].sum(), 1),
                "avg_pnl":  round(sub["pnl_pts"].mean(), 2),
                "median":   round(sub["pnl_pts"].median(), 2),
                "win_rate": round((sub["pnl_pts"] > 0).mean(), 3),
                "n_stops":  int((sub["exit_reason"] == "stop").sum()),
                "max_win":  round(sub["pnl_pts"].max(), 1),
                "max_loss": round(sub["pnl_pts"].min(), 1),
            }

    return {
        "n_days":     int(n_total),
        "n_skip":     int((log["action"] == "SKIP").sum()),
        "n_trade":    int(n_trade),
        "coverage":   round(n_trade / n_total, 3) if n_total else 0,
        "total_pnl":  round(pnl_sum, 1),
        "avg_pnl":    round(traded["pnl_pts"].mean(), 2) if n_trade else 0,
        "win_rate":   round((traded["pnl_pts"] > 0).mean(), 3) if n_trade else 0,
        "n_stops":    int((traded["exit_reason"] == "stop").sum()),
        "stop_rate":  round((traded["exit_reason"] == "stop").mean(), 3) if n_trade else 0,
        "max_win":    round(traded["pnl_pts"].max(), 1) if n_trade else 0,
        "max_loss":   round(traded["pnl_pts"].min(), 1) if n_trade else 0,
        "per_action": per_action,
    }


def equity_curve_stats(log: pd.DataFrame) -> dict:
    """Max drawdown and sharpe-ish."""
    x = log.sort_values("date").copy()
    x["pnl_pts"] = x["pnl_pts"].fillna(0)
    x["equity"]  = x["pnl_pts"].cumsum()
    peak = x["equity"].cummax()
    dd   = x["equity"] - peak
    max_dd = float(dd.min())
    traded = x[x["action"] != "SKIP"]
    if len(traded) > 1:
        std = traded["pnl_pts"].std()
        sharpe = traded["pnl_pts"].mean() / std if std > 0 else 0
    else:
        sharpe = 0
    return {"max_drawdown_pts": round(max_dd, 1), "daily_sharpe": round(float(sharpe), 3)}


def main():
    oof = pd.read_parquet(OOF_PATH)
    oof["date"] = pd.to_datetime(oof["date"])
    print(f"Loaded OOF: {len(oof)} days")

    reports = []
    reports.append("# Layer 1 V1 — Backtest (V14-style, 75pt adverse stop)\n")
    reports.append(f"- Days: **{len(oof)}**")
    reports.append(f"- Entry: {ENTRY_HM} · Forced exit: {EXIT_HM} · Stop: {STOP_PTS} pts adverse")
    reports.append(f"- ATM strike at 10:30 (fixed for day) · mid-price entry when bid/ask present")
    reports.append(f"- Position: 1 lot = {LOT_SIZE} shares\n")

    summaries = []
    for tau in TAU_GRID:
        print(f"\n=== τ = {tau} ===")
        log = run_backtest(oof, tau)
        log_path = os.path.join(OUT_DIR, f"layer1_backtest_log_tau{int(tau*100):02d}.csv")
        log.to_csv(log_path, index=False)
        print(f"  wrote {log_path}")

        summ = summarize(log)
        eq   = equity_curve_stats(log)
        summ.update(eq)
        summ["tau"] = tau
        summaries.append(summ)

        print(f"  trades={summ['n_trade']}/{summ['n_days']} (cov {summ['coverage']*100:.0f}%)"
              f" | pnl={summ['total_pnl']} pts | win {summ['win_rate']*100:.0f}%"
              f" | stops {summ['n_stops']}")

    # ── aggregate summary table ───────────────────────────────────────────────
    summ_df = pd.DataFrame([{
        "tau":         s["tau"],
        "coverage":    s["coverage"],
        "n_trade":     s["n_trade"],
        "total_pnl":   s["total_pnl"],
        "total_rs":    int(round(s["total_pnl"] * LOT_SIZE)),
        "avg_pnl":     s["avg_pnl"],
        "win_rate":    s["win_rate"],
        "n_stops":     s["n_stops"],
        "stop_rate":   s["stop_rate"],
        "max_win":     s["max_win"],
        "max_loss":    s["max_loss"],
        "max_dd_pts":  s["max_drawdown_pts"],
        "sharpe":      s["daily_sharpe"],
    } for s in summaries])

    print("\n--- Aggregate summary ---")
    print(summ_df.to_string(index=False))

    reports.append("## Aggregate (per τ)\n")
    reports.append(summ_df.to_markdown(index=False))
    reports.append("")

    # per-action breakdown at each τ
    for s in summaries:
        reports.append(f"\n### τ = {s['tau']} — action-level breakdown\n")
        if not s["per_action"]:
            reports.append("*(no trades)*")
            continue
        rows = []
        for act, v in s["per_action"].items():
            rows.append({"action": act, **v})
        reports.append(pd.DataFrame(rows).to_markdown(index=False))

    with open(REPORT, "w") as f:
        f.write("\n".join(reports))
    print(f"\nWrote report: {REPORT}")


if __name__ == "__main__":
    main()
