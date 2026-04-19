"""
Phase D' — Morning panel v2. Uses all 131 days, ruptures labels,
and new VWAP-derived features.

Features added on top of v1 (05_morning_to_day):
  — straddle_vs_vwap_1030        : ATM straddle / volume-weighted-avg straddle by 10:30
  — vwap_cross_count             : # times ATM straddle crossed its VWAP in morning
  — ce_vs_vwap_1030, pe_vs_vwap_1030 : ratios at 10:30
  — open_ce_vs_vwap_1030, open_pe_vs_vwap_1030 : fixed-open-ATM strike ratios
    (captures user's "ITM straddle never touches VWAP" observation)
  — time_to_first_vwap_touch_min : minutes from open to first time straddle touched its VWAP
  — straddle_vwap_slope          : slope of VWAP line itself (is it rising or falling?)
  — atm_iv_change_1030, spot_rv_1030 (momentum/vol features)

Output: morning_panel.parquet (overwrites old 50-day file)
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT_DIR   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH  = os.path.join(OUT_DIR, "daily_1min.parquet")
LAB_PATH  = os.path.join(OUT_DIR, "regime_labels.parquet")
PANEL_OUT = os.path.join(OUT_DIR, "morning_panel.parquet")


def morning_features(day_min: pd.DataFrame) -> dict | None:
    d = day_min.sort_values("time_min").copy()
    d["time"] = d["time_min"].dt.time
    ses = d[(d["time"] >= pd.Timestamp("09:15").time()) & (d["time"] <= pd.Timestamp("15:15").time())]
    if len(ses) < 60:
        return None
    mo = ses[ses["time"] <= pd.Timestamp("10:30").time()]
    if len(mo) < 30:
        return None
    or15 = ses[ses["time"] <= pd.Timestamp("09:30").time()]
    if or15.empty:
        return None

    # Spot
    open_px  = float(ses["spot"].iloc[0])
    close_px = float(ses["spot"].iloc[-1])
    high     = float(ses["spot"].max())
    low      = float(ses["spot"].min())

    or_hi  = float(or15["spot"].max())
    or_lo  = float(or15["spot"].min())

    spot_1030 = float(mo["spot"].iloc[-1])
    m_range   = float(mo["spot"].max() - mo["spot"].min())
    m_net     = spot_1030 - open_px
    m_eff     = m_net / m_range if m_range > 0 else 0.0

    # Straddle / IV
    str_open  = float(ses["atm_straddle_pct_spot"].iloc[0])
    str_1030  = float(mo["atm_straddle_pct_spot"].iloc[-1])
    m_str_chg_pct = (str_1030 - str_open) / str_open * 100.0 if str_open > 0 else np.nan

    iv_open  = float(ses["atm_iv_avg"].iloc[0])
    iv_1030  = float(mo["atm_iv_avg"].iloc[-1])
    m_iv_chg = iv_1030 - iv_open

    pcr_open = float(ses["pcr_oi"].iloc[0]) if ses["pcr_oi"].notna().any() else np.nan
    pcr_1030 = float(mo["pcr_oi"].iloc[-1]) if mo["pcr_oi"].notna().any() else np.nan
    pcr_chg  = pcr_1030 - pcr_open

    # OI flow
    ce_oi_1030 = float(mo["total_ce_oi"].iloc[-1])
    ce_oi_open = float(ses["total_ce_oi"].iloc[0])
    pe_oi_1030 = float(mo["total_pe_oi"].iloc[-1])
    pe_oi_open = float(ses["total_pe_oi"].iloc[0])
    ce_oi_d = ce_oi_1030 - ce_oi_open
    pe_oi_d = pe_oi_1030 - pe_oi_open
    denom   = abs(ce_oi_d) + abs(pe_oi_d)
    oi_imb  = (pe_oi_d - ce_oi_d) / denom if denom > 0 else 0.0

    # ── NEW: VWAP features on MOVING ATM straddle ─────────────────────────────
    mo_v = mo.copy()
    mo_v["atm_straddle_vwap"] = mo_v["atm_ce_vwap"] + mo_v["atm_pe_vwap"]
    straddle_vwap_1030 = float(mo_v["atm_straddle_vwap"].iloc[-1])
    straddle_now_1030  = float(mo_v["atm_straddle"].iloc[-1])
    straddle_vs_vwap_1030 = straddle_now_1030 / straddle_vwap_1030 if straddle_vwap_1030 > 0 else np.nan

    ce_vs_vwap_1030 = float(mo_v["atm_ce_vs_vwap"].iloc[-1])
    pe_vs_vwap_1030 = float(mo_v["atm_pe_vs_vwap"].iloc[-1])

    # number of times straddle crossed its VWAP (sign flips in diff)
    diff = mo_v["atm_straddle"].values - mo_v["atm_straddle_vwap"].values
    sign = np.sign(diff)
    cross_count = int(((sign[1:] * sign[:-1]) < 0).sum())

    # time until first touch (diff flips sign from first obs)
    first_touch = np.nan
    first_sign = sign[0] if len(sign) > 0 else 0
    for i, s in enumerate(sign):
        if first_sign != 0 and s != 0 and s != first_sign:
            first_touch = i  # minutes from 09:15
            break

    # VWAP slope itself
    vwap_line = mo_v["atm_straddle_vwap"].values
    if len(vwap_line) > 1 and not np.isnan(vwap_line).all():
        xs = np.arange(len(vwap_line))
        mask = ~np.isnan(vwap_line)
        if mask.sum() > 2:
            vwap_slope = float(np.polyfit(xs[mask], vwap_line[mask], 1)[0])
        else:
            vwap_slope = np.nan
    else:
        vwap_slope = np.nan

    # ── NEW: Fixed-open-ATM strike behaviour ─────────────────────────────────
    open_ce_vs_vwap_1030 = float(mo_v["atm_open_ce_vs_vwap"].iloc[-1]) if mo_v["atm_open_ce_vs_vwap"].notna().any() else np.nan
    open_pe_vs_vwap_1030 = float(mo_v["atm_open_pe_vs_vwap"].iloc[-1]) if mo_v["atm_open_pe_vs_vwap"].notna().any() else np.nan

    # The user's signal: if one side of the fixed-open straddle has the current
    # price *well above* its own VWAP while the other is collapsing → directional
    # Use ratio difference:
    open_ce_minus_pe_vs_vwap = open_ce_vs_vwap_1030 - open_pe_vs_vwap_1030

    # ── Spot realised vol and slope in morning ───────────────────────────────
    spot_vals = mo["spot"].values
    if len(spot_vals) > 5:
        xs = np.arange(len(spot_vals))
        spot_slope = float(np.polyfit(xs, spot_vals, 1)[0])
        spot_rv_morn = float(np.diff(spot_vals).std())
    else:
        spot_slope = np.nan
        spot_rv_morn = np.nan

    # IV momentum
    iv_vals = mo["atm_iv_avg"].values
    iv_slope = float(np.polyfit(np.arange(len(iv_vals)), iv_vals, 1)[0]) if len(iv_vals) > 5 else np.nan

    # ── Day outcomes (for training target) ───────────────────────────────────
    day_net    = close_px - open_px
    day_range  = high - low
    day_eff    = day_net / day_range if day_range > 0 else 0.0

    return dict(
        date=day_min["date"].iloc[0],
        dte=int(day_min["dte"].iloc[0]),

        # Morning spot
        open=open_px, close=close_px, spot_1030=spot_1030,
        or_hi=or_hi, or_lo=or_lo,
        m_range=m_range, m_net=m_net, m_eff=m_eff,
        m_or_break_up=int(spot_1030 > or_hi),
        m_or_break_dn=int(spot_1030 < or_lo),

        # Morning straddle / IV
        str_open=str_open, str_1030=str_1030,
        m_str_chg_pct=m_str_chg_pct,
        iv_open=iv_open, iv_1030=iv_1030, m_iv_chg=m_iv_chg,

        # PCR / OI flow
        pcr_open=pcr_open, pcr_1030=pcr_1030, pcr_chg=pcr_chg,
        oi_imb=oi_imb, ce_oi_d=ce_oi_d, pe_oi_d=pe_oi_d,

        # NEW VWAP features (moving ATM)
        straddle_vs_vwap_1030=straddle_vs_vwap_1030,
        ce_vs_vwap_1030=ce_vs_vwap_1030,
        pe_vs_vwap_1030=pe_vs_vwap_1030,
        vwap_cross_count=cross_count,
        time_to_first_vwap_touch=first_touch,
        straddle_vwap_slope=vwap_slope,

        # NEW VWAP features (fixed open-ATM strike)
        open_ce_vs_vwap_1030=open_ce_vs_vwap_1030,
        open_pe_vs_vwap_1030=open_pe_vs_vwap_1030,
        open_ce_minus_pe_vs_vwap=open_ce_minus_pe_vs_vwap,

        # Spot & IV morning slope / vol
        spot_slope_morn=spot_slope,
        spot_rv_morn=spot_rv_morn,
        iv_slope_morn=iv_slope,

        # Day outcomes (target / eval)
        day_net=day_net, day_abs_net=abs(day_net),
        day_range=day_range, day_eff=day_eff,
    )


def main():
    minute = pd.read_parquet(MIN_PATH)
    minute["date"] = pd.to_datetime(minute["date"])
    labels = pd.read_parquet(LAB_PATH)[["date", "label", "family"]]
    labels["date"] = pd.to_datetime(labels["date"])

    rows = []
    for date, g in minute.groupby("date"):
        r = morning_features(g)
        if r:
            rows.append(r)
    df = pd.DataFrame(rows).merge(labels, on="date", how="left")

    df.to_parquet(PANEL_OUT, index=False)
    print(f"Wrote {PANEL_OUT}: {len(df)} rows × {len(df.columns)} cols")
    print(f"Label distribution:\n{df['label'].value_counts()}")


if __name__ == "__main__":
    main()
