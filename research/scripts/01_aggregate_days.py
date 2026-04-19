"""
Phase A — Aggregate each day's raw option-chain CSV to a 1-minute, single-row
per-timestamp panel with the core state variables the research needs:

    spot, atm_strike, dte_weekly, atm_straddle, atm_straddle_pct_spot,
    atm_ce_iv, atm_pe_iv, atm_ce_last, atm_pe_last,
    total_ce_oi_weekly, total_pe_oi_weekly, pcr_oi, pcr_vol,
    total_ce_vol, total_pe_vol,
    net_delta, max_pain, spot_realized_vol_30m,
    ce_oi_change_15m, pe_oi_change_15m,
    bid_ask_spread_atm_ce, bid_ask_spread_atm_pe,
    iv_skew (25d PE - 25d CE proxy via closest-OTM strikes)

Also attaches the 1-min VIX close to each timestamp.

Saves one row per (date, minute) to research/outputs/daily_1min.parquet.
Also writes a day-level summary to research/outputs/daily_summary.parquet.
"""

from __future__ import annotations

import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
VIX_PATH = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/info/20260416_20260117_india_vix.csv"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

MIN_DATE = pd.Timestamp("2026-01-22")   # user's required study window
MAX_DATE = pd.Timestamp("2026-04-16")


def load_vix() -> pd.DataFrame:
    vix = pd.read_csv(VIX_PATH)
    vix["Timestamp"] = pd.to_datetime(vix["Timestamp"]).dt.tz_convert(None)
    vix["time_min"] = vix["Timestamp"].dt.floor("min")
    vix = vix.rename(columns={"close": "vix"})[["time_min", "vix"]]
    vix = vix.drop_duplicates("time_min", keep="last")
    return vix


def weekly_expiry(expiries: pd.Series, current_date: pd.Timestamp) -> pd.Timestamp | None:
    """Pick the nearest expiry >= current_date. Weekly = Tuesday-expiring."""
    expiries = pd.to_datetime(expiries.unique())
    future = expiries[expiries >= current_date]
    if len(future) == 0:
        return None
    return future.min()


def max_pain(strikes: np.ndarray, ce_oi: np.ndarray, pe_oi: np.ndarray) -> float:
    if len(strikes) == 0:
        return np.nan
    best, best_s = np.inf, strikes[0]
    for s in strikes:
        pain = np.sum(np.maximum(0.0, s - strikes) * ce_oi) + np.sum(
            np.maximum(0.0, strikes - s) * pe_oi
        )
        if pain < best:
            best, best_s = pain, s
    return float(best_s)


def process_file(path: str, vix_df: pd.DataFrame) -> tuple[pd.DataFrame | None, dict | None]:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return None, {"file": os.path.basename(path), "error": str(e)}

    date_str = os.path.basename(path)[:8]
    try:
        current_date = pd.to_datetime(date_str, format="%Y%m%d")
    except Exception:
        return None, {"file": os.path.basename(path), "error": "bad date"}

    if current_date < MIN_DATE or current_date > MAX_DATE:
        return None, None  # silently skip out-of-window files

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if df["Timestamp"].dt.tz is not None:
        df["Timestamp"] = df["Timestamp"].dt.tz_convert(None)
    df["strike"] = df["strike"].astype(float)
    df["expiry_date"] = pd.to_datetime(df["expiry_date"])
    df["time_min"] = df["Timestamp"].dt.floor("min")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # pick weekly expiry (first >= current date)
    we = weekly_expiry(df["expiry_date"], current_date)
    if we is None:
        return None, {"file": os.path.basename(path), "error": "no future expiry"}
    dte = int((we - current_date).days)

    df_w = df[df["expiry_date"] == we].copy()
    if df_w.empty:
        return None, {"file": os.path.basename(path), "error": "empty weekly df"}

    # 1-min dedup: keep last tick per (time_min, strike, type)
    df_w = df_w.sort_values("Timestamp").drop_duplicates(
        subset=["time_min", "strike", "type"], keep="last"
    )

    rows = []
    for tmin, grp in df_w.groupby("time_min"):
        spot = float(grp["underlying_price"].iloc[0])
        strikes = np.sort(grp["strike"].unique())
        atm = strikes[np.argmin(np.abs(strikes - spot))]

        ce = grp[grp["type"] == "CE"]
        pe = grp[grp["type"] == "PE"]
        if ce.empty or pe.empty:
            continue

        atm_ce_row = ce[ce["strike"] == atm]
        atm_pe_row = pe[pe["strike"] == atm]
        if atm_ce_row.empty or atm_pe_row.empty:
            continue
        atm_ce_last = float(atm_ce_row["last_price"].iloc[0])
        atm_pe_last = float(atm_pe_row["last_price"].iloc[0])
        atm_ce_iv = float(atm_ce_row["implied_volatility"].iloc[0])
        atm_pe_iv = float(atm_pe_row["implied_volatility"].iloc[0])
        atm_ce_bid = float(atm_ce_row["top_bid_price"].iloc[0])
        atm_ce_ask = float(atm_ce_row["top_ask_price"].iloc[0])
        atm_pe_bid = float(atm_pe_row["top_bid_price"].iloc[0])
        atm_pe_ask = float(atm_pe_row["top_ask_price"].iloc[0])

        # OI / volume totals (weekly)
        total_ce_oi = float(ce["oi"].sum())
        total_pe_oi = float(pe["oi"].sum())
        total_ce_vol = float(ce["volume"].sum())
        total_pe_vol = float(pe["volume"].sum())
        ce_oi_chg = float((ce["oi"] - ce["previous_oi"]).sum())
        pe_oi_chg = float((pe["oi"] - pe["previous_oi"]).sum())

        # Net delta
        net_delta = float((ce["delta"] * ce["oi"]).sum() + (pe["delta"] * pe["oi"]).sum())

        # Max pain (on weekly)
        ce_oi_by_strike = ce.groupby("strike")["oi"].sum().reindex(strikes, fill_value=0).values
        pe_oi_by_strike = pe.groupby("strike")["oi"].sum().reindex(strikes, fill_value=0).values
        mp = max_pain(strikes, ce_oi_by_strike, pe_oi_by_strike)

        # 25-delta skew proxy: strike that is 2 away from ATM (50pt Nifty strike gap → ATM±100 ≈ ~25d)
        skew_ce = np.nan
        skew_pe = np.nan
        otm_ce_target = atm + 100
        otm_pe_target = atm - 100
        ce_s = ce[ce["strike"] == otm_ce_target]
        pe_s = pe[pe["strike"] == otm_pe_target]
        if not ce_s.empty:
            skew_ce = float(ce_s["implied_volatility"].iloc[0])
        if not pe_s.empty:
            skew_pe = float(pe_s["implied_volatility"].iloc[0])

        rows.append(
            dict(
                time_min=tmin,
                spot=spot,
                atm_strike=float(atm),
                atm_ce_last=atm_ce_last,
                atm_pe_last=atm_pe_last,
                atm_straddle=atm_ce_last + atm_pe_last,
                atm_ce_iv=atm_ce_iv,
                atm_pe_iv=atm_pe_iv,
                atm_ce_bid=atm_ce_bid,
                atm_ce_ask=atm_ce_ask,
                atm_pe_bid=atm_pe_bid,
                atm_pe_ask=atm_pe_ask,
                total_ce_oi=total_ce_oi,
                total_pe_oi=total_pe_oi,
                total_ce_vol=total_ce_vol,
                total_pe_vol=total_pe_vol,
                ce_oi_chg=ce_oi_chg,
                pe_oi_chg=pe_oi_chg,
                net_delta=net_delta,
                max_pain=mp,
                skew_ce_iv=skew_ce,
                skew_pe_iv=skew_pe,
            )
        )

    if not rows:
        return None, {"file": os.path.basename(path), "error": "no valid minutes"}

    out = pd.DataFrame(rows).sort_values("time_min").reset_index(drop=True)
    out["date"] = current_date.normalize()
    out["dte"] = dte
    out["atm_straddle_pct_spot"] = 100.0 * out["atm_straddle"] / out["spot"]
    out["atm_iv_avg"] = (out["atm_ce_iv"] + out["atm_pe_iv"]) / 2.0
    out["pcr_oi"] = out["total_pe_oi"] / out["total_ce_oi"].replace(0, np.nan)
    out["pcr_vol"] = out["total_pe_vol"] / out["total_ce_vol"].replace(0, np.nan)
    out["iv_skew"] = out["skew_pe_iv"] - out["skew_ce_iv"]  # PE-CE; positive = put rich
    out["ba_spread_ce"] = out["atm_ce_ask"] - out["atm_ce_bid"]
    out["ba_spread_pe"] = out["atm_pe_ask"] - out["atm_pe_bid"]

    # Spot realized vol (30-min trailing stddev of minute returns, annualized in pts)
    out["spot_ret"] = out["spot"].diff()
    out["spot_rv_30m"] = out["spot_ret"].rolling(30, min_periods=10).std()

    # Join VIX by minute
    out = out.merge(vix_df, on="time_min", how="left")

    # Day summary
    open_px = out["spot"].iloc[0]
    close_px = out["spot"].iloc[-1]
    or15 = out[out["time_min"].dt.time.between(pd.Timestamp("09:15").time(), pd.Timestamp("09:30").time())]
    or_high = float(or15["spot"].max()) if not or15.empty else np.nan
    or_low = float(or15["spot"].min()) if not or15.empty else np.nan
    post_or = out[out["time_min"].dt.time > pd.Timestamp("09:30").time()]
    day_high = float(out["spot"].max())
    day_low = float(out["spot"].min())
    close_ret = (close_px - open_px) / open_px * 10000.0  # bps
    day_range_pct = (day_high - day_low) / open_px * 100.0

    # cumulative drawup/drawdown from open
    ups = out["spot"] - open_px
    max_drawup = float(ups.max())
    max_drawdown = float(ups.min())

    summary = dict(
        date=current_date.normalize(),
        dte=dte,
        expiry=we,
        n_minutes=len(out),
        first_min=out["time_min"].iloc[0],
        last_min=out["time_min"].iloc[-1],
        open=open_px,
        close=close_px,
        day_high=day_high,
        day_low=day_low,
        or_high=or_high,
        or_low=or_low,
        close_ret_bps=close_ret,
        close_ret_pts=close_px - open_px,
        day_range_pct=day_range_pct,
        day_range_pts=day_high - day_low,
        max_drawup_pts=max_drawup,
        max_drawdown_pts=max_drawdown,
        open_straddle_pct=float(out["atm_straddle_pct_spot"].iloc[0]),
        close_straddle_pct=float(out["atm_straddle_pct_spot"].iloc[-1]),
        mean_atm_iv=float(out["atm_iv_avg"].mean()),
        mean_pcr_oi=float(out["pcr_oi"].mean()),
        mean_vix=float(out["vix"].mean()) if out["vix"].notna().any() else np.nan,
    )

    return out, summary


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_nifty_iv_data.csv")))
    print(f"Found {len(files)} CSVs")
    vix_df = load_vix()
    print(f"VIX rows: {len(vix_df):,}")

    all_minute = []
    summaries = []
    errors = []

    for i, f in enumerate(files, 1):
        minute_df, summary = process_file(f, vix_df)
        if minute_df is None:
            if summary is not None:
                errors.append(summary)
            continue
        all_minute.append(minute_df)
        summaries.append(summary)
        if i % 10 == 0 or i == len(files):
            print(f"  {i}/{len(files)} processed", flush=True)

    minute_all = pd.concat(all_minute, ignore_index=True)
    summary_all = pd.DataFrame(summaries).sort_values("date").reset_index(drop=True)

    minute_path = os.path.join(OUT_DIR, "daily_1min.parquet")
    summary_path = os.path.join(OUT_DIR, "daily_summary.parquet")
    minute_all.to_parquet(minute_path, index=False)
    summary_all.to_parquet(summary_path, index=False)

    print(f"\nWrote {minute_path}: {len(minute_all):,} rows")
    print(f"Wrote {summary_path}: {len(summary_all):,} days")
    if errors:
        print(f"Errors: {len(errors)}")
        for e in errors[:10]:
            print("  ", e)


if __name__ == "__main__":
    main()
