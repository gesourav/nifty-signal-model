"""
Script 21: Extract morning greek snapshots from raw CSVs for every day.

At each of {09:15, 09:45, 10:00, 10:15, 10:30}, pulls for each day:
  - Chain aggregates (OI-weighted): Σ delta*oi, Σ gamma*oi, Σ theta*oi, Σ vega*oi
    for CE and PE separately, and chain totals for gamma/theta/vega magnitudes.
  - ATM bucket greeks (delta, gamma, theta, vega, IV) for CE and PE.
  - OTM±1 (atm±50) and OTM±2 (atm±100) bucket greeks.

Output: research/outputs/greek_snapshots.parquet
   One row per (date, time_label).

Motivation (from user):
  Θ/Δ ratio  — higher = better theta efficiency per unit directional risk
  Θ/ν ratio  — higher = lower volatility risk
  ITM/ATM/OTM collective behavior varies by DTE; captured for downstream
    feature engineering in morning_panel_v5.
"""

from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUT_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
OUT_PATH = os.path.join(OUT_DIR, "greek_snapshots.parquet")

BROKEN_DATES = {
    "20250917", "20251210", "20251211", "20251212", "20251215", "20251216",
    "20260216",
}

SNAPSHOT_TIMES = [("0915", "09:15"), ("0945", "09:45"), ("1000", "10:00"),
                  ("1015", "10:15"), ("1030", "10:30")]


def nearest_strike_row(side_df: pd.DataFrame, target_strike: float):
    """Return the row at target_strike, or None if not present."""
    m = side_df[side_df["strike"] == target_strike]
    if m.empty:
        return None
    return m.iloc[0]


def snapshot_at(df_w: pd.DataFrame, target_time) -> dict | None:
    """Compute greek snapshot for a single minute. Returns None if no data."""
    # Pick the row closest to (but not before) target_time within 5 minutes
    cand = df_w[df_w["time_min"] == target_time]
    if cand.empty:
        # fall back to nearest within 5 mins
        diffs = (df_w["time_min"] - target_time).dt.total_seconds().abs()
        within = df_w[diffs <= 300]
        if within.empty:
            return None
        nearest_tm = within.iloc[(within["time_min"] - target_time).abs().argsort()]["time_min"].iloc[0]
        cand = df_w[df_w["time_min"] == nearest_tm]
    if cand.empty:
        return None

    spot = float(cand["underlying_price"].iloc[0])
    strikes = np.sort(cand["strike"].unique())
    atm = float(strikes[np.argmin(np.abs(strikes - spot))])

    ce = cand[cand["type"] == "CE"].copy()
    pe = cand[cand["type"] == "PE"].copy()
    if ce.empty or pe.empty:
        return None

    out = {"spot": spot, "atm_strike": atm}

    # Chain OI-weighted aggregates
    for side, side_df in [("ce", ce), ("pe", pe)]:
        oi = side_df["oi"].astype(float).values
        for g in ["delta", "gamma", "theta", "vega"]:
            v = side_df[g].astype(float).values
            out[f"chain_{side}_{g}_oi"] = float(np.nansum(v * oi))

    # Total chain gamma/theta/vega (sum of |CE|+|PE| OI-weighted)
    out["chain_gamma_total"] = out["chain_ce_gamma_oi"] + out["chain_pe_gamma_oi"]
    out["chain_theta_total"] = out["chain_ce_theta_oi"] + out["chain_pe_theta_oi"]  # negative
    out["chain_vega_total"]  = out["chain_ce_vega_oi"] + out["chain_pe_vega_oi"]

    # Moneyness buckets
    buckets = {
        "atm_ce":  (ce, atm),
        "atm_pe":  (pe, atm),
        "otm1_ce": (ce, atm + 50.0),
        "otm1_pe": (pe, atm - 50.0),
        "otm2_ce": (ce, atm + 100.0),
        "otm2_pe": (pe, atm - 100.0),
        "itm1_ce": (ce, atm - 50.0),
        "itm1_pe": (pe, atm + 50.0),
    }
    for key, (side_df, strike) in buckets.items():
        row = nearest_strike_row(side_df, strike)
        if row is None:
            for g in ["delta", "gamma", "theta", "vega", "iv", "oi"]:
                out[f"{key}_{g}"] = np.nan
            continue
        out[f"{key}_delta"] = float(row["delta"])
        out[f"{key}_gamma"] = float(row["gamma"])
        out[f"{key}_theta"] = float(row["theta"])
        out[f"{key}_vega"]  = float(row["vega"])
        out[f"{key}_iv"]    = float(row["implied_volatility"])
        out[f"{key}_oi"]    = float(row["oi"])

    return out


def weekly_expiry(expiries: pd.Series, current_date: pd.Timestamp):
    exps = pd.to_datetime(expiries.unique())
    future = exps[exps >= current_date]
    return future.min() if len(future) > 0 else None


def process_file(path: str) -> list[dict]:
    basename = os.path.basename(path)
    date_str = basename[:8]
    if date_str in BROKEN_DATES:
        return []

    try:
        current_date = pd.to_datetime(date_str, format="%Y%m%d")
    except Exception:
        return []

    try:
        df = pd.read_csv(path, low_memory=False,
                         usecols=["strike","type","delta","gamma","theta","vega",
                                  "implied_volatility","oi","Timestamp",
                                  "underlying_price","expiry_date"])
    except Exception:
        return []

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    if df["Timestamp"].dt.tz is not None:
        df["Timestamp"] = df["Timestamp"].dt.tz_convert(None)
    df["strike"]      = pd.to_numeric(df["strike"], errors="coerce")
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    df["time_min"]    = df["Timestamp"].dt.floor("min")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.dropna(subset=["strike", "expiry_date"])

    we = weekly_expiry(df["expiry_date"], current_date)
    if we is None:
        return []
    dte = int((we - current_date).days)

    df_w = df[df["expiry_date"] == we].copy()
    if df_w.empty:
        return []

    # 1-min dedup
    df_w = df_w.sort_values("Timestamp").drop_duplicates(
        subset=["time_min", "strike", "type"], keep="last"
    )

    rows = []
    for label, time_str in SNAPSHOT_TIMES:
        target = current_date + pd.Timedelta(hours=int(time_str[:2]), minutes=int(time_str[3:]))
        snap = snapshot_at(df_w, target)
        if snap is None:
            continue
        snap["date"] = current_date
        snap["dte"] = dte
        snap["time_label"] = label
        rows.append(snap)

    return rows


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_nifty_iv_data.csv")))
    print(f"Found {len(files)} CSVs")

    all_rows = []
    for i, f in enumerate(files, 1):
        date_str = os.path.basename(f)[:8]
        if date_str in BROKEN_DATES:
            continue
        rows = process_file(f)
        all_rows.extend(rows)
        if i % 20 == 0:
            print(f"  {i}/{len(files)} processed, rows so far: {len(all_rows)}", flush=True)

    out = pd.DataFrame(all_rows)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nWrote {OUT_PATH}")
    print(f"Shape: {out.shape}")
    print(f"Unique days: {out['date'].nunique()}")
    print(f"Time labels per day:\n{out.groupby('time_label').size()}")
    print("\nSample (first date, all times):")
    first = out[out["date"] == out["date"].min()]
    print(first[["time_label","spot","atm_strike","chain_gamma_total",
                 "atm_ce_theta","atm_pe_theta","otm1_ce_gamma","otm1_pe_gamma"]].to_string())


if __name__ == "__main__":
    main()
