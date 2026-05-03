"""
Deep dive: V7-silent days with big moves vs silent range days
=============================================================
For each day, computes minute-level features over the full session.
Then compares the distribution of those features between:
  - silent_big: V7 silent but day moved >= 150 pts EOD
  - silent_range: V7 silent and day moved < 150 pts (correctly silent)

Features examined per 10-min window:
  - oi_vel_pe / oi_vel_ce   : rate of OI build (delta OI / OI level) per side
  - atm_iv_vel              : rate of ATM straddle IV change
  - pcr_vel                 : rate of PCR change
  - bid_ask_ratio_ce/pe     : bid-ask spread as fraction of mid (liquidity signal)
  - skew_vel_fast           : 5-min iv_skew velocity (faster than V2's 15-min)
  - ce_av / pe_av           : VWAP divergence at each window
  - otm_oi_delta_pe         : OTM (ATM+2) PE OI change (defensive positioning)

Run:
    source /Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/.venv/bin/activate
    python src/regime_silent_dive.py
"""

from __future__ import annotations

import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
sys.path.insert(0, SRC_DIR)

from regime_engine_v1 import compute_minute_panel, get_open_features, run_session

ENTRY_SIGS = {"ENTRY_SELL_PE", "ENTRY_SELL_CE"}

# The 25 V7-silent big-move dates
SILENT_BIG_DATES = {
    "20250729","20250808","20250811","20250916","20250926",
    "20251001","20251014","20251023","20251205","20251208",
    "20251211","20260108","20260120","20260123","20260201",
    "20260227","20260325","20260327","20260406","20260407",
    "20260408","20260410","20260417","20260421","20260424",
}


def _add_vwap(df):
    if "average_price" in df.columns:
        return df
    df = df.sort_values(["strike", "type", "Timestamp"]).reset_index(drop=True)
    vwap = np.full(len(df), np.nan)
    for (s, t), grp in df.groupby(["strike", "type"], sort=False):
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


def build_minute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a rich per-minute feature panel from raw options chain data.
    Goes beyond V2's panel to include OI velocity, IV velocity, spread signals.
    """
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    for col in ["strike", "last_price", "average_price", "implied_volatility",
                "oi", "underlying_price", "top_bid_price", "top_ask_price", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Timestamp", "strike", "last_price"])
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    trade_date  = df["Timestamp"].dt.normalize().iloc[0]
    future_exps = df[df["expiry_date"] >= trade_date]["expiry_date"].dropna().unique()
    if len(future_exps) == 0:
        return pd.DataFrame()
    nearest_exp = min(future_exps)
    df = df[df["expiry_date"] == nearest_exp].copy()

    rows = []
    for ts, grp in df.groupby(pd.Grouper(key="Timestamp", freq="1min")):
        if grp.empty:
            continue
        spot = grp["underlying_price"].iloc[-1]
        if pd.isna(spot) or spot <= 0:
            continue
        ce = grp[grp["type"] == "CE"]
        pe = grp[grp["type"] == "PE"]
        if ce.empty or pe.empty:
            continue

        atm = round(spot / 50) * 50

        # OI totals
        ce_oi = ce["oi"].sum()
        pe_oi = pe["oi"].sum()
        pcr   = pe_oi / ce_oi if ce_oi > 0 else np.nan

        # IV weighted
        ce_wiv = (ce["implied_volatility"] * ce["oi"]).sum() / ce_oi if ce_oi > 0 else np.nan
        pe_wiv = (pe["implied_volatility"] * pe["oi"]).sum() / pe_oi if pe_oi > 0 else np.nan
        iv_skew = (pe_wiv - ce_wiv) if not (pd.isna(ce_wiv) or pd.isna(pe_wiv)) else np.nan

        # ATM IV and straddle
        ce_atm_rows = ce[ce["strike"] == atm]
        pe_atm_rows = pe[pe["strike"] == atm]
        ce_atm_iv  = ce_atm_rows["implied_volatility"].iloc[-1] if not ce_atm_rows.empty else np.nan
        pe_atm_iv  = pe_atm_rows["implied_volatility"].iloc[-1] if not pe_atm_rows.empty else np.nan
        atm_iv     = (ce_atm_iv + pe_atm_iv) / 2 if not (pd.isna(ce_atm_iv) or pd.isna(pe_atm_iv)) else np.nan
        ce_atm_lp  = ce_atm_rows["last_price"].iloc[-1] if not ce_atm_rows.empty else np.nan
        pe_atm_lp  = pe_atm_rows["last_price"].iloc[-1] if not pe_atm_rows.empty else np.nan
        straddle   = ce_atm_lp + pe_atm_lp if not (pd.isna(ce_atm_lp) or pd.isna(pe_atm_lp)) else np.nan

        # VWAP breadth (ce_av / pe_av)
        ce_v  = ce[ce["average_price"] > 0]
        pe_v  = pe[pe["average_price"] > 0]
        ce_av = (ce_v["last_price"] > ce_v["average_price"]).mean() if len(ce_v) > 2 else np.nan
        pe_av = (pe_v["last_price"] > pe_v["average_price"]).mean() if len(pe_v) > 2 else np.nan

        # Bid-ask spread quality: mean (ask-bid)/mid across all strikes
        has_spread = "top_bid_price" in grp.columns and "top_ask_price" in grp.columns
        ce_spread = pe_spread = np.nan
        if has_spread:
            ce_b = ce["top_bid_price"].replace(0, np.nan)
            ce_a = ce["top_ask_price"].replace(0, np.nan)
            pe_b = pe["top_bid_price"].replace(0, np.nan)
            pe_a = pe["top_ask_price"].replace(0, np.nan)
            ce_mid = (ce_b + ce_a) / 2
            pe_mid = (pe_b + pe_a) / 2
            ce_spread = ((ce_a - ce_b) / ce_mid).replace([np.inf, -np.inf], np.nan).mean()
            pe_spread = ((pe_a - pe_b) / pe_mid).replace([np.inf, -np.inf], np.nan).mean()

        # OTM put OI (ATM+100 and ATM+150 PE — hedging proxy)
        otm_pe_strikes = [atm + 100, atm + 150]
        otm_pe_oi = pe[pe["strike"].isin(otm_pe_strikes)]["oi"].sum()

        # OTM call OI (ATM-100, ATM-150 CE — bull conviction proxy)
        otm_ce_strikes = [atm - 100, atm - 150]
        otm_ce_oi = ce[ce["strike"].isin(otm_ce_strikes)]["oi"].sum()

        # Volume ratio CE/PE (immediate flow)
        ce_vol = ce["volume"].sum() if "volume" in ce.columns else np.nan
        pe_vol = pe["volume"].sum() if "volume" in pe.columns else np.nan
        vol_ratio = ce_vol / pe_vol if not (pd.isna(ce_vol) or pd.isna(pe_vol) or pe_vol == 0) else np.nan

        rows.append({
            "timestamp": ts, "spot": spot, "atm": atm,
            "ce_oi": ce_oi, "pe_oi": pe_oi, "pcr": pcr,
            "ce_wiv": ce_wiv, "pe_wiv": pe_wiv, "iv_skew": iv_skew,
            "atm_iv": atm_iv, "straddle": straddle,
            "ce_av": ce_av, "pe_av": pe_av,
            "ce_spread": ce_spread, "pe_spread": pe_spread,
            "otm_pe_oi": otm_pe_oi, "otm_ce_oi": otm_ce_oi,
            "vol_ratio": vol_ratio,
        })

    if not rows:
        return pd.DataFrame()

    panel = pd.DataFrame(rows).set_index("timestamp")

    # Velocity features (rate of change, not level)
    panel["oi_vel_pe"]     = panel["pe_oi"].pct_change(5)            # 5-min OI growth rate PE
    panel["oi_vel_ce"]     = panel["ce_oi"].pct_change(5)            # 5-min OI growth rate CE
    panel["oi_vel_otm_pe"] = panel["otm_pe_oi"].pct_change(10)       # 10-min OTM put OI growth
    panel["oi_vel_otm_ce"] = panel["otm_ce_oi"].pct_change(10)
    panel["atm_iv_vel_5"]  = panel["atm_iv"].diff(5)                 # 5-min ATM IV change
    panel["atm_iv_vel_10"] = panel["atm_iv"].diff(10)                # 10-min ATM IV change
    panel["skew_vel_5"]    = panel["iv_skew"].diff(5)                # 5-min skew velocity
    panel["skew_vel_15"]   = panel["iv_skew"].diff(15)               # 15-min skew velocity
    panel["pcr_vel_10"]    = panel["pcr"].diff(10)                   # 10-min PCR change
    panel["straddle_vel"]  = panel["straddle"].diff(10)              # 10-min straddle change
    panel["ce_av_10m"]     = panel["ce_av"].rolling(10, min_periods=3).mean()
    panel["pe_av_10m"]     = panel["pe_av"].rolling(10, min_periods=3).mean()
    panel["spread_ratio"]  = panel["pe_spread"] / panel["ce_spread"]  # PE spread > CE spread → hedging
    panel["vol_ratio_5m"]  = panel["vol_ratio"].rolling(5, min_periods=2).mean()
    panel["spot_vel_10"]   = panel["spot"].diff(10)                   # 10-min spot momentum

    return panel


def window_features(panel: pd.DataFrame, window_start: str, window_end: str) -> dict:
    """Extract summary stats for a given time window."""
    t0 = pd.Timestamp(window_start).time()
    t1 = pd.Timestamp(window_end).time()
    sub = panel[[t0 <= ts.time() <= t1 for ts in panel.index]]
    if sub.empty:
        return {}

    def safe_mean(col):
        if col not in sub.columns:
            return np.nan
        return sub[col].dropna().mean()

    def safe_max(col):
        if col not in sub.columns:
            return np.nan
        vals = sub[col].dropna()
        return vals.max() if len(vals) > 0 else np.nan

    def safe_min(col):
        if col not in sub.columns:
            return np.nan
        vals = sub[col].dropna()
        return vals.min() if len(vals) > 0 else np.nan

    return {
        "oi_vel_pe_mean":     safe_mean("oi_vel_pe"),
        "oi_vel_ce_mean":     safe_mean("oi_vel_ce"),
        "oi_vel_otm_pe_mean": safe_mean("oi_vel_otm_pe"),
        "oi_vel_otm_ce_mean": safe_mean("oi_vel_otm_ce"),
        "atm_iv_vel5_mean":   safe_mean("atm_iv_vel_5"),
        "atm_iv_vel10_mean":  safe_mean("atm_iv_vel_10"),
        "atm_iv_vel10_max":   safe_max("atm_iv_vel_10"),
        "atm_iv_vel10_min":   safe_min("atm_iv_vel_10"),
        "skew_vel5_mean":     safe_mean("skew_vel_5"),
        "skew_vel15_mean":    safe_mean("skew_vel_15"),
        "skew_vel15_max":     safe_max("skew_vel_15"),
        "skew_vel15_min":     safe_min("skew_vel_15"),
        "pcr_vel10_mean":     safe_mean("pcr_vel_10"),
        "straddle_vel_mean":  safe_mean("straddle_vel"),
        "straddle_vel_max":   safe_max("straddle_vel"),
        "ce_av_mean":         safe_mean("ce_av_10m"),
        "pe_av_mean":         safe_mean("pe_av_10m"),
        "spread_ratio_mean":  safe_mean("spread_ratio"),
        "vol_ratio_mean":     safe_mean("vol_ratio_5m"),
        "spot_vel10_mean":    safe_mean("spot_vel_10"),
        "spot_vel10_max":     safe_max("spot_vel_10"),
        "spot_vel10_min":     safe_min("spot_vel_10"),
        "iv_skew_mean":       safe_mean("iv_skew"),
        "pcr_mean":           safe_mean("pcr"),
    }


def main():
    csv_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith("_nifty_iv_data.csv"))

    big_rows   = []
    range_rows = []
    n_silent   = 0
    n_signal   = 0
    failed_feats = []

    print(f"Processing {len(csv_files)} days...")

    WINDOWS = [
        ("09:30", "10:00"),
        ("10:00", "10:30"),
        ("10:30", "11:00"),
        ("11:00", "11:30"),
        ("11:30", "12:00"),
        ("09:30", "11:00"),   # full morning window
    ]

    for fname in csv_files:
        date_str = fname[:8]
        date     = pd.to_datetime(date_str, format="%Y%m%d").date()
        path     = os.path.join(DATA_DIR, fname)
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        df = _add_vwap(df)

        # V7 check
        v1_panel = compute_minute_panel(df)
        if v1_panel is None or v1_panel.empty:
            continue
        open_feats = get_open_features(v1_panel)
        events     = run_session(v1_panel, open_feats)
        has_signal = any(e["signal"] in ENTRY_SIGS for e in events)
        if has_signal:
            n_signal += 1
            continue
        n_silent += 1

        # Build rich panel
        panel = build_minute_features(df)
        if panel.empty:
            continue

        # EOD move
        spots     = panel["spot"].dropna()
        open_spot = spots.iloc[0]
        eod_spot  = spots.iloc[-1]
        move      = abs(eod_spot - open_spot)
        direction = "UP" if eod_spot > open_spot else "DOWN"

        is_big = date_str in SILENT_BIG_DATES

        # Compute features for each window
        row = {"date": date, "move": round(move, 1), "direction": direction,
               "open_spot": round(open_spot, 1), "eod_spot": round(eod_spot, 1),
               "is_big": int(is_big)}

        for w_start, w_end in WINDOWS:
            feats = window_features(panel, w_start, w_end)
            label = f"{w_start.replace(':','')}_{w_end.replace(':','')}"
            for k, v in feats.items():
                row[f"{label}_{k}"] = round(v, 4) if not np.isnan(v) else np.nan

        if is_big:
            big_rows.append(row)
        else:
            range_rows.append(row)

    print(f"  V7 signal days: {n_signal}  |  V7 silent: {n_silent}")
    print(f"  Silent big-move days: {len(big_rows)}  |  Silent range days: {len(range_rows)}\n")

    df_big   = pd.DataFrame(big_rows)
    df_range = pd.DataFrame(range_rows)

    # ── Compare key features across groups ───────────────────────────────────
    print("═" * 100)
    print("  FEATURE COMPARISON: V7-silent big-move days (≥150 pts) vs V7-silent range days")
    print("═" * 100)

    # Focus on most diagnostic windows
    key_windows = [
        ("09:30", "10:00"),
        ("10:00", "10:30"),
        ("09:30", "11:00"),
    ]

    key_features = [
        ("oi_vel_pe_mean",     "PE OI growth (5-min pct)"),
        ("oi_vel_ce_mean",     "CE OI growth (5-min pct)"),
        ("oi_vel_otm_pe_mean", "OTM PE OI growth (10-min pct)"),
        ("oi_vel_otm_ce_mean", "OTM CE OI growth (10-min pct)"),
        ("atm_iv_vel5_mean",   "ATM IV velocity (5-min delta)"),
        ("atm_iv_vel10_max",   "ATM IV velocity MAX (10-min)"),
        ("atm_iv_vel10_min",   "ATM IV velocity MIN (10-min)"),
        ("skew_vel5_mean",     "Skew velocity mean (5-min)"),
        ("skew_vel15_mean",    "Skew velocity mean (15-min)"),
        ("skew_vel15_max",     "Skew velocity MAX (15-min)"),
        ("skew_vel15_min",     "Skew velocity MIN (15-min)"),
        ("pcr_vel10_mean",     "PCR velocity (10-min delta)"),
        ("straddle_vel_mean",  "Straddle change mean (10-min)"),
        ("straddle_vel_max",   "Straddle change MAX (10-min)"),
        ("ce_av_mean",         "CE VWAP breadth (10m avg)"),
        ("pe_av_mean",         "PE VWAP breadth (10m avg)"),
        ("spread_ratio_mean",  "PE/CE bid-ask spread ratio"),
        ("vol_ratio_mean",     "CE/PE volume ratio"),
        ("spot_vel10_max",     "Spot momentum MAX (10-min)"),
        ("spot_vel10_min",     "Spot momentum MIN (10-min)"),
        ("iv_skew_mean",       "IV skew level (PE_wiv - CE_wiv)"),
        ("pcr_mean",           "PCR level"),
    ]

    for w_start, w_end in key_windows:
        wlabel = f"{w_start.replace(':','')}_{w_end.replace(':','')}"
        print(f"\n  Window {w_start}–{w_end}")
        print(f"  {'Feature':<45} {'BigMove mean':>13} {'Range mean':>12} {'Diff':>8} {'BigMove std':>12}")
        print(f"  {'─'*45} {'─'*13} {'─'*12} {'─'*8} {'─'*12}")

        for feat_key, feat_label in key_features:
            col = f"{wlabel}_{feat_key}"
            if col not in df_big.columns:
                continue
            big_vals   = df_big[col].dropna()
            range_vals = df_range[col].dropna()
            if big_vals.empty or range_vals.empty:
                continue
            bm   = big_vals.mean()
            rm   = range_vals.mean()
            diff = bm - rm
            bstd = big_vals.std()
            # Only print features with meaningful separation
            if abs(diff) < 0.001 and abs(diff) < 0.05 * abs(rm + 0.001):
                continue
            print(f"  {feat_label:<45} {bm:>13.4f} {rm:>12.4f} {diff:>8.4f} {bstd:>12.4f}")

    # ── Per-day breakdown for the 25 big-move days ─────────────────────────────
    print(f"\n\n{'═' * 100}")
    print("  PER-DAY DETAIL: 25 V7-silent big-move days")
    print("  Focusing on 09:30-11:00 window features most likely to pre-signal")
    print(f"{'─' * 100}")

    focus_cols = [
        "0930_1100_oi_vel_pe_mean",
        "0930_1100_oi_vel_otm_pe_mean",
        "0930_1100_atm_iv_vel10_max",
        "0930_1100_atm_iv_vel10_min",
        "0930_1100_skew_vel15_max",
        "0930_1100_skew_vel15_min",
        "0930_1100_straddle_vel_max",
        "0930_1100_ce_av_mean",
        "0930_1100_pe_av_mean",
        "0930_1100_pcr_mean",
        "0930_1100_iv_skew_mean",
    ]
    avail = [c for c in focus_cols if c in df_big.columns]

    # Print header
    hdr = f"  {'Date':<12} {'Dir':>4} {'Move':>6} | {'OI_PE%':>7} {'OTMPE%':>7} | {'IVv+':>7} {'IVv-':>7} | {'Skv+':>7} {'Skv-':>7} | {'Strd+':>6} | {'CE_av':>6} {'PE_av':>6} | {'PCR':>6} {'Skew':>6}"
    print(hdr)
    print(f"  {'─'*12} {'─'*4} {'─'*6} + {'─'*7} {'─'*7} + {'─'*7} {'─'*7} + {'─'*7} {'─'*7} + {'─'*6} + {'─'*6} {'─'*6} + {'─'*6} {'─'*6}")

    def gv(row, col):
        v = row.get(col, np.nan)
        return np.nan if pd.isna(v) else v

    def fmt(v, w=7):
        return f"{v:{w}.3f}" if not np.isnan(v) else f"{'—':>{w}}"

    for _, r in df_big.sort_values("date").iterrows():
        d   = str(r["date"])[:10]
        dir = r["direction"]
        mv  = f"{r['move']:.0f}"
        oi_pe  = gv(r, "0930_1100_oi_vel_pe_mean")
        otm_pe = gv(r, "0930_1100_oi_vel_otm_pe_mean")
        iv_max = gv(r, "0930_1100_atm_iv_vel10_max")
        iv_min = gv(r, "0930_1100_atm_iv_vel10_min")
        sk_max = gv(r, "0930_1100_skew_vel15_max")
        sk_min = gv(r, "0930_1100_skew_vel15_min")
        st_max = gv(r, "0930_1100_straddle_vel_max")
        ce_av  = gv(r, "0930_1100_ce_av_mean")
        pe_av  = gv(r, "0930_1100_pe_av_mean")
        pcr    = gv(r, "0930_1100_pcr_mean")
        skew   = gv(r, "0930_1100_iv_skew_mean")

        print(f"  {d:<12} {dir:>4} {mv:>6} | {fmt(oi_pe)} {fmt(otm_pe)} | "
              f"{fmt(iv_max)} {fmt(iv_min)} | {fmt(sk_max)} {fmt(sk_min)} | "
              f"{fmt(st_max,6)} | {fmt(ce_av,6)} {fmt(pe_av,6)} | {fmt(pcr,6)} {fmt(skew,6)}")

    # ── Range-day comparison medians ──────────────────────────────────────────
    print(f"\n  Range-day MEDIANS for comparison:")
    rm_dict = {}
    for col in focus_cols:
        if col in df_range.columns:
            rm_dict[col] = df_range[col].dropna().median()

    oi_pe  = rm_dict.get("0930_1100_oi_vel_pe_mean", np.nan)
    otm_pe = rm_dict.get("0930_1100_oi_vel_otm_pe_mean", np.nan)
    iv_max = rm_dict.get("0930_1100_atm_iv_vel10_max", np.nan)
    iv_min = rm_dict.get("0930_1100_atm_iv_vel10_min", np.nan)
    sk_max = rm_dict.get("0930_1100_skew_vel15_max", np.nan)
    sk_min = rm_dict.get("0930_1100_skew_vel15_min", np.nan)
    st_max = rm_dict.get("0930_1100_straddle_vel_max", np.nan)
    ce_av  = rm_dict.get("0930_1100_ce_av_mean", np.nan)
    pe_av  = rm_dict.get("0930_1100_pe_av_mean", np.nan)
    pcr    = rm_dict.get("0930_1100_pcr_mean", np.nan)
    skew   = rm_dict.get("0930_1100_iv_skew_mean", np.nan)
    print(f"  {'(86 range days)':<12} {'':>4} {'':>6} | {fmt(oi_pe)} {fmt(otm_pe)} | "
          f"{fmt(iv_max)} {fmt(iv_min)} | {fmt(sk_max)} {fmt(sk_min)} | "
          f"{fmt(st_max,6)} | {fmt(ce_av,6)} {fmt(pe_av,6)} | {fmt(pcr,6)} {fmt(skew,6)}")

    # ── Per-direction breakdown ────────────────────────────────────────────────
    print(f"\n{'═' * 100}")
    print("  BIG-MOVE BY DIRECTION (medians in 09:30-11:00 window)")
    print(f"{'─' * 100}")
    for dirn in ["UP", "DOWN"]:
        sub = df_big[df_big["direction"] == dirn]
        if sub.empty:
            continue
        print(f"\n  {dirn} days ({len(sub)}):")
        for feat_key, feat_label in key_features:
            col = f"0930_1100_{feat_key}"
            if col not in sub.columns: continue
            bm = sub[col].dropna().median()
            rm2 = df_range[col].dropna().median() if col in df_range.columns else np.nan
            if not np.isnan(bm) and not np.isnan(rm2) and abs(bm - rm2) > 0.005:
                marker = " ◀" if abs(bm - rm2) > 0.02 else ""
                print(f"    {feat_label:<45}  big={bm:>9.4f}   range={rm2:>9.4f}   diff={bm-rm2:>+9.4f}{marker}")

    # ── Save to CSV ────────────────────────────────────────────────────────────
    out_dir = os.path.join(SRC_DIR, "..", "temp_files")
    os.makedirs(out_dir, exist_ok=True)
    df_big.to_csv(os.path.join(out_dir,   "silent_big_features.csv"), index=False)
    df_range.to_csv(os.path.join(out_dir, "silent_range_features.csv"), index=False)
    print(f"\n\nSaved to temp_files/silent_big_features.csv and silent_range_features.csv")


if __name__ == "__main__":
    main()
