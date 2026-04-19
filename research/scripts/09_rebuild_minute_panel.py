"""
Phase 2 rebuild — minute panel for ALL 131 usable days with VWAP features.

Differences from 01_aggregate_days.py:
  1. Removes MIN_DATE cutoff — uses all days from 2025-07-25 to 2026-04-16.
  2. Skips 7 broken files identified by 08_data_sanity_vwap.
  3. Adds VWAP features:
       atm_ce_vwap, atm_pe_vwap         — VWAP of the current-minute ATM strike
       atm_open_ce_vwap, atm_open_pe_vwap — VWAP of the fixed open-ATM strike
       atm_ce_vs_vwap, atm_pe_vs_vwap   — ratio of last_price / vwap
     Uses average_price if present in the CSV, else validated proxy formula.
  4. Skips VIX join (VIX data only covers post-Jan-19; 95% missing for earlier).

Output: research/outputs/daily_1min.parquet (overwrites old file)
        research/outputs/daily_summary.parquet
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

# Days with known data-collection failures (from 08_data_sanity.md)
BROKEN_DATES = {
    "20250917", "20251210", "20251211", "20251212", "20251215", "20251216",
    "20260216",
}

# ── helpers ──────────────────────────────────────────────────────────────────

def weekly_expiry(expiries: pd.Series, current_date: pd.Timestamp):
    exps = pd.to_datetime(expiries.unique())
    future = exps[exps >= current_date]
    return future.min() if len(future) > 0 else None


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


def compute_vwap_proxy_for_group(grp: pd.DataFrame) -> np.ndarray:
    """Cumulative VWAP proxy using last_price * Δvolume (volume is cumulative)."""
    price = grp["last_price"].values.astype(float)
    vol   = grp["volume"].values.astype(float)
    dvol  = np.concatenate([[vol[0]], np.diff(vol)])
    dvol  = np.where(dvol < 0, 0.0, dvol)  # reset safety
    num   = np.cumsum(price * dvol)
    den   = np.cumsum(dvol)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = np.where(den > 0, num / den, price)
    return vwap


def add_vwap_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure df has a 'vwap' column per row.  Uses average_price if present &
    non-null, else computed per (strike, type) with proxy formula.
    """
    has_avg = "average_price" in df.columns
    df = df.sort_values(["strike", "type", "Timestamp"]).reset_index(drop=True)

    if has_avg:
        df["average_price"] = pd.to_numeric(df["average_price"], errors="coerce")

    vwap_all = np.empty(len(df), dtype=float)
    vwap_all[:] = np.nan

    for (strike, typ), grp in df.groupby(["strike", "type"], sort=False):
        idx = grp.index.values
        if has_avg and grp["average_price"].notna().all() and (grp["average_price"] > 0).all():
            vwap_all[idx] = grp["average_price"].values
        else:
            vwap_all[idx] = compute_vwap_proxy_for_group(grp)

    df["vwap"] = vwap_all
    return df


# ── per-file processor ───────────────────────────────────────────────────────

def process_file(path: str):
    basename = os.path.basename(path)
    date_str = basename[:8]
    if date_str in BROKEN_DATES:
        return None, None

    try:
        current_date = pd.to_datetime(date_str, format="%Y%m%d")
    except Exception:
        return None, {"file": basename, "error": "bad date"}

    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        return None, {"file": basename, "error": str(e)}

    if "Timestamp" not in df.columns or "strike" not in df.columns:
        return None, {"file": basename, "error": "missing cols"}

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
        return None, {"file": basename, "error": "no future expiry"}
    dte = int((we - current_date).days)

    df_w = df[df["expiry_date"] == we].copy()
    if df_w.empty:
        return None, {"file": basename, "error": "empty weekly"}

    # VWAP column (uses average_price if present, else proxy)
    df_w = add_vwap_columns(df_w)

    # 1-min dedup: keep last tick per (time_min, strike, type)
    df_w = df_w.sort_values("Timestamp").drop_duplicates(
        subset=["time_min", "strike", "type"], keep="last"
    )

    # opening-minute ATM strike (fixed-strike VWAP reference)
    first_min = df_w["time_min"].min()
    open_rows = df_w[df_w["time_min"] == first_min]
    if open_rows.empty:
        return None, {"file": basename, "error": "no open rows"}
    spot_open = float(open_rows["underlying_price"].iloc[0])
    strikes_open = np.sort(open_rows["strike"].unique())
    atm_at_open = float(strikes_open[np.argmin(np.abs(strikes_open - spot_open))])

    rows = []
    for tmin, grp in df_w.groupby("time_min"):
        spot = float(grp["underlying_price"].iloc[0])
        strikes = np.sort(grp["strike"].unique())
        atm = strikes[np.argmin(np.abs(strikes - spot))]

        ce = grp[grp["type"] == "CE"]
        pe = grp[grp["type"] == "PE"]
        if ce.empty or pe.empty:
            continue

        atm_ce = ce[ce["strike"] == atm]
        atm_pe = pe[pe["strike"] == atm]
        if atm_ce.empty or atm_pe.empty:
            continue

        atm_ce_last = float(atm_ce["last_price"].iloc[0])
        atm_pe_last = float(atm_pe["last_price"].iloc[0])
        atm_ce_iv   = float(atm_ce["implied_volatility"].iloc[0])
        atm_pe_iv   = float(atm_pe["implied_volatility"].iloc[0])
        atm_ce_bid  = float(atm_ce["top_bid_price"].iloc[0])
        atm_ce_ask  = float(atm_ce["top_ask_price"].iloc[0])
        atm_pe_bid  = float(atm_pe["top_bid_price"].iloc[0])
        atm_pe_ask  = float(atm_pe["top_ask_price"].iloc[0])

        atm_ce_vwap = float(atm_ce["vwap"].iloc[0]) if atm_ce["vwap"].notna().any() else np.nan
        atm_pe_vwap = float(atm_pe["vwap"].iloc[0]) if atm_pe["vwap"].notna().any() else np.nan

        # Fixed-strike VWAP (for user's observation about ITM straddle behaviour)
        atm_open_ce = ce[ce["strike"] == atm_at_open]
        atm_open_pe = pe[pe["strike"] == atm_at_open]
        atm_open_ce_last = float(atm_open_ce["last_price"].iloc[0]) if not atm_open_ce.empty else np.nan
        atm_open_pe_last = float(atm_open_pe["last_price"].iloc[0]) if not atm_open_pe.empty else np.nan
        atm_open_ce_vwap = float(atm_open_ce["vwap"].iloc[0]) if not atm_open_ce.empty and atm_open_ce["vwap"].notna().any() else np.nan
        atm_open_pe_vwap = float(atm_open_pe["vwap"].iloc[0]) if not atm_open_pe.empty and atm_open_pe["vwap"].notna().any() else np.nan

        total_ce_oi  = float(ce["oi"].sum())
        total_pe_oi  = float(pe["oi"].sum())
        total_ce_vol = float(ce["volume"].sum())
        total_pe_vol = float(pe["volume"].sum())
        ce_oi_chg    = float((ce["oi"] - ce["previous_oi"]).sum())
        pe_oi_chg    = float((pe["oi"] - pe["previous_oi"]).sum())

        net_delta = float((ce["delta"] * ce["oi"]).sum() + (pe["delta"] * pe["oi"]).sum())

        ce_oi_by_strike = ce.groupby("strike")["oi"].sum().reindex(strikes, fill_value=0).values
        pe_oi_by_strike = pe.groupby("strike")["oi"].sum().reindex(strikes, fill_value=0).values
        mp = max_pain(strikes, ce_oi_by_strike, pe_oi_by_strike)

        # 25d skew proxy
        skew_ce = np.nan
        skew_pe = np.nan
        for delta_strike in (100, 50, 150):
            ce_s = ce[ce["strike"] == atm + delta_strike]
            pe_s = pe[pe["strike"] == atm - delta_strike]
            if np.isnan(skew_ce) and not ce_s.empty:
                skew_ce = float(ce_s["implied_volatility"].iloc[0])
            if np.isnan(skew_pe) and not pe_s.empty:
                skew_pe = float(pe_s["implied_volatility"].iloc[0])

        rows.append(dict(
            time_min=tmin,
            spot=spot,
            atm_strike=float(atm),
            atm_at_open=atm_at_open,
            atm_ce_last=atm_ce_last,
            atm_pe_last=atm_pe_last,
            atm_straddle=atm_ce_last + atm_pe_last,
            atm_ce_iv=atm_ce_iv,
            atm_pe_iv=atm_pe_iv,
            atm_ce_bid=atm_ce_bid,
            atm_ce_ask=atm_ce_ask,
            atm_pe_bid=atm_pe_bid,
            atm_pe_ask=atm_pe_ask,
            atm_ce_vwap=atm_ce_vwap,
            atm_pe_vwap=atm_pe_vwap,
            atm_open_ce_last=atm_open_ce_last,
            atm_open_pe_last=atm_open_pe_last,
            atm_open_ce_vwap=atm_open_ce_vwap,
            atm_open_pe_vwap=atm_open_pe_vwap,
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
        ))

    if not rows:
        return None, {"file": basename, "error": "no valid minutes"}

    out = pd.DataFrame(rows).sort_values("time_min").reset_index(drop=True)
    out["date"] = current_date.normalize()
    out["dte"]  = dte
    out["atm_straddle_pct_spot"] = 100.0 * out["atm_straddle"] / out["spot"]
    out["atm_iv_avg"] = (out["atm_ce_iv"] + out["atm_pe_iv"]) / 2.0
    out["pcr_oi"]   = out["total_pe_oi"] / out["total_ce_oi"].replace(0, np.nan)
    out["pcr_vol"]  = out["total_pe_vol"] / out["total_ce_vol"].replace(0, np.nan)
    out["iv_skew"]  = out["skew_pe_iv"] - out["skew_ce_iv"]
    out["ba_spread_ce"] = out["atm_ce_ask"] - out["atm_ce_bid"]
    out["ba_spread_pe"] = out["atm_pe_ask"] - out["atm_pe_bid"]

    # VWAP-relative ratios
    out["atm_ce_vs_vwap"] = out["atm_ce_last"] / out["atm_ce_vwap"]
    out["atm_pe_vs_vwap"] = out["atm_pe_last"] / out["atm_pe_vwap"]
    out["atm_open_ce_vs_vwap"] = out["atm_open_ce_last"] / out["atm_open_ce_vwap"]
    out["atm_open_pe_vs_vwap"] = out["atm_open_pe_last"] / out["atm_open_pe_vwap"]

    out["spot_ret"]    = out["spot"].diff()
    out["spot_rv_30m"] = out["spot_ret"].rolling(30, min_periods=10).std()

    # day summary
    open_px    = out["spot"].iloc[0]
    close_px   = out["spot"].iloc[-1]
    or15       = out[out["time_min"].dt.time.between(pd.Timestamp("09:15").time(), pd.Timestamp("09:30").time())]
    or_high    = float(or15["spot"].max()) if not or15.empty else np.nan
    or_low     = float(or15["spot"].min()) if not or15.empty else np.nan
    day_high   = float(out["spot"].max())
    day_low    = float(out["spot"].min())
    ups        = out["spot"] - open_px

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
        close_ret_pts=close_px - open_px,
        day_range_pts=day_high - day_low,
        max_drawup_pts=float(ups.max()),
        max_drawdown_pts=float(ups.min()),
        open_straddle_pct=float(out["atm_straddle_pct_spot"].iloc[0]),
        close_straddle_pct=float(out["atm_straddle_pct_spot"].iloc[-1]),
        mean_atm_iv=float(out["atm_iv_avg"].mean()),
        mean_pcr_oi=float(out["pcr_oi"].mean()),
    )

    return out, summary


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_nifty_iv_data.csv")))
    print(f"Found {len(files)} CSVs (will skip {len(BROKEN_DATES)} broken)")

    all_min = []
    summaries = []
    errors = []
    skipped_broken = 0

    for i, f in enumerate(files, 1):
        date_str = os.path.basename(f)[:8]
        if date_str in BROKEN_DATES:
            skipped_broken += 1
            continue
        out, summ = process_file(f)
        if out is None:
            if summ is not None:
                errors.append(summ)
            continue
        all_min.append(out)
        summaries.append(summ)
        if i % 10 == 0:
            print(f"  {i}/{len(files)} processed", flush=True)

    minute_all = pd.concat(all_min, ignore_index=True)
    summary_all = pd.DataFrame(summaries).sort_values("date").reset_index(drop=True)

    minute_path  = os.path.join(OUT_DIR, "daily_1min.parquet")
    summary_path = os.path.join(OUT_DIR, "daily_summary.parquet")
    minute_all.to_parquet(minute_path, index=False)
    summary_all.to_parquet(summary_path, index=False)

    print(f"\nWrote {minute_path}: {len(minute_all):,} rows")
    print(f"Wrote {summary_path}: {len(summary_all):,} days")
    print(f"Skipped broken: {skipped_broken}")
    if errors:
        print(f"Errors: {len(errors)}")
        for e in errors[:10]:
            print("  ", e)


if __name__ == "__main__":
    main()
