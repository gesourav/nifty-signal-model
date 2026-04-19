"""
Layer1 Production Inference Engine — self-contained, zero local-path dependencies.

Single public entry point:
    predict_day(csv_path, date, artifact, tau=0.65)
        -> {pred_class, conf, signal, p_UP, p_DOWN, p_RANGE}  or  None

Inlines all feature-building logic from research scripts 09 / 11 / 16 / 19
and the engineered-feature step from script 24. No parquet files, no DATA_DIR,
no research folder required on the server.

Deploy to PythonAnywhere:
    /home/gesourav/myscripts/layer1_engine.py     (this file)
    /home/gesourav/saved_models/layer1_v1.pkl
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ── Feature list (must match script 24 exactly) ───────────────────────────────
FEATURES = [
    "m_net", "m_range", "m_eff", "abs_m_eff",
    "spot_slope_morn", "spot_rv_morn", "spot_oscillation",
    "m_or_break_up", "m_or_break_dn", "or_inside", "or_break_strength",
    "range_0945", "range_1000", "range_1015",
    "range_grow_45_30", "range_grow_15_30", "range_growth_ratio",
    "net_0945", "net_1000", "net_1015",
    "net_monotonicity", "net_accel",
    "new_high_count", "new_low_count", "hi_lo_imb", "big_bar_count",
    "str_open", "str_1030", "m_str_chg_pct", "straddle_comp",
    "straddle_vs_range", "straddle_vwap_slope", "straddle_vs_vwap_1030",
    "str_monotonicity",
    "vwap_cross_count", "chop_score", "time_to_first_vwap_touch",
    "ce_vs_vwap_1030", "pe_vs_vwap_1030",
    "open_ce_vs_vwap_1030", "open_pe_vs_vwap_1030", "open_ce_minus_pe_vs_vwap",
    "iv_open", "iv_1030", "m_iv_chg", "iv_slope_morn",
    "iv_total_drift", "iv_monotonicity", "iv_spot_div",
    "range_per_iv",
    "oi_imb", "abs_oi_imb", "ce_oi_d", "pe_oi_d",
    "pcr_open", "pcr_1030", "pcr_chg", "pcr_total_drift", "pcr_monotonicity",
    "oi_dir_confirm", "pcr_dir_confirm",
    "trend_conviction",
    "dte",
    "net_delta_open", "net_delta_1030", "net_delta_chg", "net_delta_slope",
    "iv_skew_open", "iv_skew_1030", "iv_skew_chg", "iv_skew_slope",
    "otm_ce_iv_1030", "otm_pe_iv_1030",
    "ce_pe_vol_ratio", "vol_imb", "ce_vol_morn", "pe_vol_morn",
    "max_pain_1030", "max_pain_dist_pct", "max_pain_drift",
    "ba_spread_ce_1030", "ba_spread_pe_1030", "ba_spread_mean_morn",
    "delta_dir_confirm", "skew_dir_confirm", "vol_dir_confirm",
]

LABEL_MAP = {"DOWN": 0, "RANGE": 1, "UP": 2}
INV_MAP   = {v: k for k, v in LABEL_MAP.items()}


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — Build minute panel from raw CSV  (script 09)
# ═════════════════════════════════════════════════════════════════════════════

def _weekly_expiry(expiries: pd.Series, current_date: pd.Timestamp):
    exps   = pd.to_datetime(expiries.unique())
    future = exps[exps >= current_date]
    return future.min() if len(future) > 0 else None


def _max_pain(strikes: np.ndarray, ce_oi: np.ndarray, pe_oi: np.ndarray) -> float:
    if len(strikes) == 0:
        return np.nan
    best, best_s = np.inf, strikes[0]
    for s in strikes:
        pain = (np.sum(np.maximum(0.0, s - strikes) * ce_oi)
                + np.sum(np.maximum(0.0, strikes - s) * pe_oi))
        if pain < best:
            best, best_s = pain, s
    return float(best_s)


def _vwap_proxy(grp: pd.DataFrame) -> np.ndarray:
    price = grp["last_price"].values.astype(float)
    vol   = grp["volume"].values.astype(float)
    dvol  = np.concatenate([[vol[0]], np.diff(vol)])
    dvol  = np.where(dvol < 0, 0.0, dvol)
    num   = np.cumsum(price * dvol)
    den   = np.cumsum(dvol)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, price)


def _add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    has_avg = "average_price" in df.columns
    df = df.sort_values(["strike", "type", "Timestamp"]).reset_index(drop=True)
    if has_avg:
        df["average_price"] = pd.to_numeric(df["average_price"], errors="coerce")
    vwap_all = np.full(len(df), np.nan)
    for (strike, typ), grp in df.groupby(["strike", "type"], sort=False):
        idx = grp.index.values
        if (has_avg
                and grp["average_price"].notna().all()
                and (grp["average_price"] > 0).all()):
            vwap_all[idx] = grp["average_price"].values
        else:
            vwap_all[idx] = _vwap_proxy(grp)
    df["vwap"] = vwap_all
    return df


def build_minute_df(csv_path: str) -> pd.DataFrame | None:
    """
    Read one day's raw CSV and return the per-minute panel (mirrors script 09
    process_file). Returns None if data is unusable.
    """
    import os
    basename    = os.path.basename(csv_path)
    date_str    = basename[:8]
    try:
        current_date = pd.to_datetime(date_str, format="%Y%m%d")
    except Exception:
        return None

    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception:
        return None

    if "Timestamp" not in df.columns or "strike" not in df.columns:
        return None

    df["Timestamp"]   = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    if df["Timestamp"].dt.tz is not None:
        df["Timestamp"] = df["Timestamp"].dt.tz_convert(None)
    df["strike"]      = pd.to_numeric(df["strike"], errors="coerce")
    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    df["time_min"]    = df["Timestamp"].dt.floor("min")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.dropna(subset=["strike", "expiry_date"])

    we = _weekly_expiry(df["expiry_date"], current_date)
    if we is None:
        return None
    dte    = int((we - current_date).days)
    df_w   = df[df["expiry_date"] == we].copy()
    if df_w.empty:
        return None

    df_w = _add_vwap(df_w)
    df_w = df_w.sort_values("Timestamp").drop_duplicates(
        subset=["time_min", "strike", "type"], keep="last")

    first_min   = df_w["time_min"].min()
    open_rows   = df_w[df_w["time_min"] == first_min]
    if open_rows.empty:
        return None
    spot_open       = float(open_rows["underlying_price"].iloc[0])
    strikes_open    = np.sort(open_rows["strike"].unique())
    atm_at_open     = float(strikes_open[np.argmin(np.abs(strikes_open - spot_open))])

    rows = []
    for tmin, grp in df_w.groupby("time_min"):
        spot    = float(grp["underlying_price"].iloc[0])
        strikes = np.sort(grp["strike"].unique())
        atm     = strikes[np.argmin(np.abs(strikes - spot))]

        ce = grp[grp["type"] == "CE"]
        pe = grp[grp["type"] == "PE"]
        if ce.empty or pe.empty:
            continue
        atm_ce = ce[ce["strike"] == atm]
        atm_pe = pe[pe["strike"] == atm]
        if atm_ce.empty or atm_pe.empty:
            continue

        def _f(s, col):
            return float(s[col].iloc[0]) if col in s.columns and not s.empty else np.nan

        atm_ce_last = _f(atm_ce, "last_price")
        atm_pe_last = _f(atm_pe, "last_price")
        atm_ce_iv   = _f(atm_ce, "implied_volatility")
        atm_pe_iv   = _f(atm_pe, "implied_volatility")
        atm_ce_bid  = _f(atm_ce, "top_bid_price")
        atm_ce_ask  = _f(atm_ce, "top_ask_price")
        atm_pe_bid  = _f(atm_pe, "top_bid_price")
        atm_pe_ask  = _f(atm_pe, "top_ask_price")
        atm_ce_vwap = float(atm_ce["vwap"].iloc[0]) if atm_ce["vwap"].notna().any() else np.nan
        atm_pe_vwap = float(atm_pe["vwap"].iloc[0]) if atm_pe["vwap"].notna().any() else np.nan

        atm_open_ce = ce[ce["strike"] == atm_at_open]
        atm_open_pe = pe[pe["strike"] == atm_at_open]
        atm_open_ce_last = _f(atm_open_ce, "last_price")
        atm_open_pe_last = _f(atm_open_pe, "last_price")
        atm_open_ce_vwap = (float(atm_open_ce["vwap"].iloc[0])
                            if not atm_open_ce.empty and atm_open_ce["vwap"].notna().any()
                            else np.nan)
        atm_open_pe_vwap = (float(atm_open_pe["vwap"].iloc[0])
                            if not atm_open_pe.empty and atm_open_pe["vwap"].notna().any()
                            else np.nan)

        total_ce_oi  = float(ce["oi"].sum())
        total_pe_oi  = float(pe["oi"].sum())
        total_ce_vol = float(ce["volume"].sum())
        total_pe_vol = float(pe["volume"].sum())
        ce_oi_chg    = float((ce["oi"] - ce["previous_oi"]).sum())
        pe_oi_chg    = float((pe["oi"] - pe["previous_oi"]).sum())
        net_delta    = float((ce["delta"] * ce["oi"]).sum() + (pe["delta"] * pe["oi"]).sum())

        ce_oi_by_s   = ce.groupby("strike")["oi"].sum().reindex(strikes, fill_value=0).values
        pe_oi_by_s   = pe.groupby("strike")["oi"].sum().reindex(strikes, fill_value=0).values
        mp           = _max_pain(strikes, ce_oi_by_s, pe_oi_by_s)

        skew_ce = skew_pe = np.nan
        for ds in (100, 50, 150):
            ce_s = ce[ce["strike"] == atm + ds]
            pe_s = pe[pe["strike"] == atm - ds]
            if np.isnan(skew_ce) and not ce_s.empty:
                skew_ce = float(ce_s["implied_volatility"].iloc[0])
            if np.isnan(skew_pe) and not pe_s.empty:
                skew_pe = float(pe_s["implied_volatility"].iloc[0])

        rows.append(dict(
            time_min=tmin, spot=spot,
            atm_strike=float(atm), atm_at_open=atm_at_open,
            atm_ce_last=atm_ce_last, atm_pe_last=atm_pe_last,
            atm_straddle=atm_ce_last + atm_pe_last,
            atm_ce_iv=atm_ce_iv, atm_pe_iv=atm_pe_iv,
            atm_ce_bid=atm_ce_bid, atm_ce_ask=atm_ce_ask,
            atm_pe_bid=atm_pe_bid, atm_pe_ask=atm_pe_ask,
            atm_ce_vwap=atm_ce_vwap, atm_pe_vwap=atm_pe_vwap,
            atm_open_ce_last=atm_open_ce_last, atm_open_pe_last=atm_open_pe_last,
            atm_open_ce_vwap=atm_open_ce_vwap, atm_open_pe_vwap=atm_open_pe_vwap,
            total_ce_oi=total_ce_oi, total_pe_oi=total_pe_oi,
            total_ce_vol=total_ce_vol, total_pe_vol=total_pe_vol,
            ce_oi_chg=ce_oi_chg, pe_oi_chg=pe_oi_chg,
            net_delta=net_delta, max_pain=mp,
            skew_ce_iv=skew_ce, skew_pe_iv=skew_pe,
        ))

    if not rows:
        return None

    out = pd.DataFrame(rows).sort_values("time_min").reset_index(drop=True)
    out["date"] = current_date.normalize()
    out["dte"]  = dte
    out["atm_straddle_pct_spot"] = 100.0 * out["atm_straddle"] / out["spot"]
    out["atm_iv_avg"]   = (out["atm_ce_iv"] + out["atm_pe_iv"]) / 2.0
    out["pcr_oi"]       = out["total_pe_oi"] / out["total_ce_oi"].replace(0, np.nan)
    out["pcr_vol"]      = out["total_pe_vol"] / out["total_ce_vol"].replace(0, np.nan)
    out["iv_skew"]      = out["skew_pe_iv"] - out["skew_ce_iv"]
    out["ba_spread_ce"] = out["atm_ce_ask"] - out["atm_ce_bid"]
    out["ba_spread_pe"] = out["atm_pe_ask"] - out["atm_pe_bid"]
    out["atm_ce_vs_vwap"]      = out["atm_ce_last"] / out["atm_ce_vwap"]
    out["atm_pe_vs_vwap"]      = out["atm_pe_last"] / out["atm_pe_vwap"]
    out["atm_open_ce_vs_vwap"] = out["atm_open_ce_last"] / out["atm_open_ce_vwap"]
    out["atm_open_pe_vs_vwap"] = out["atm_open_pe_last"] / out["atm_open_pe_vwap"]
    out["spot_ret"]    = out["spot"].diff()
    out["spot_rv_30m"] = out["spot_ret"].rolling(30, min_periods=10).std()
    return out


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — Morning features  (script 11)
# ═════════════════════════════════════════════════════════════════════════════

def morning_features(day_min: pd.DataFrame) -> dict | None:
    d   = day_min.sort_values("time_min").copy()
    d["time"] = d["time_min"].dt.time
    ses = d[(d["time"] >= pd.Timestamp("09:15").time()) &
            (d["time"] <= pd.Timestamp("15:15").time())]
    if len(ses) < 60:
        return None
    mo = ses[ses["time"] <= pd.Timestamp("10:30").time()]
    if len(mo) < 30:
        return None
    or15 = ses[ses["time"] <= pd.Timestamp("09:30").time()]
    if or15.empty:
        return None

    open_px   = float(ses["spot"].iloc[0])
    close_px  = float(ses["spot"].iloc[-1])
    high      = float(ses["spot"].max())
    low       = float(ses["spot"].min())
    or_hi     = float(or15["spot"].max())
    or_lo     = float(or15["spot"].min())
    spot_1030 = float(mo["spot"].iloc[-1])
    m_range   = float(mo["spot"].max() - mo["spot"].min())
    m_net     = spot_1030 - open_px
    m_eff     = m_net / m_range if m_range > 0 else 0.0

    str_open      = float(ses["atm_straddle_pct_spot"].iloc[0])
    str_1030      = float(mo["atm_straddle_pct_spot"].iloc[-1])
    m_str_chg_pct = (str_1030 - str_open) / str_open * 100.0 if str_open > 0 else np.nan
    iv_open       = float(ses["atm_iv_avg"].iloc[0])
    iv_1030       = float(mo["atm_iv_avg"].iloc[-1])
    m_iv_chg      = iv_1030 - iv_open
    pcr_open = float(ses["pcr_oi"].iloc[0])  if ses["pcr_oi"].notna().any()  else np.nan
    pcr_1030 = float(mo["pcr_oi"].iloc[-1])  if mo["pcr_oi"].notna().any()   else np.nan
    pcr_chg  = pcr_1030 - pcr_open

    ce_oi_1030 = float(mo["total_ce_oi"].iloc[-1])
    ce_oi_open = float(ses["total_ce_oi"].iloc[0])
    pe_oi_1030 = float(mo["total_pe_oi"].iloc[-1])
    pe_oi_open = float(ses["total_pe_oi"].iloc[0])
    ce_oi_d    = ce_oi_1030 - ce_oi_open
    pe_oi_d    = pe_oi_1030 - pe_oi_open
    denom      = abs(ce_oi_d) + abs(pe_oi_d)
    oi_imb     = (pe_oi_d - ce_oi_d) / denom if denom > 0 else 0.0

    mo_v = mo.copy()
    mo_v["atm_straddle_vwap"] = mo_v["atm_ce_vwap"] + mo_v["atm_pe_vwap"]
    straddle_vwap_1030    = float(mo_v["atm_straddle_vwap"].iloc[-1])
    straddle_now_1030     = float(mo_v["atm_straddle"].iloc[-1])
    straddle_vs_vwap_1030 = (straddle_now_1030 / straddle_vwap_1030
                             if straddle_vwap_1030 > 0 else np.nan)
    ce_vs_vwap_1030 = float(mo_v["atm_ce_vs_vwap"].iloc[-1])
    pe_vs_vwap_1030 = float(mo_v["atm_pe_vs_vwap"].iloc[-1])

    diff   = mo_v["atm_straddle"].values - mo_v["atm_straddle_vwap"].values
    sign   = np.sign(diff)
    cross_count = int(((sign[1:] * sign[:-1]) < 0).sum())
    first_touch = np.nan
    first_sign  = sign[0] if len(sign) > 0 else 0
    for i, s in enumerate(sign):
        if first_sign != 0 and s != 0 and s != first_sign:
            first_touch = i
            break

    vwap_line = mo_v["atm_straddle_vwap"].values
    if len(vwap_line) > 1 and not np.isnan(vwap_line).all():
        xs   = np.arange(len(vwap_line))
        mask = ~np.isnan(vwap_line)
        vwap_slope = float(np.polyfit(xs[mask], vwap_line[mask], 1)[0]) if mask.sum() > 2 else np.nan
    else:
        vwap_slope = np.nan

    open_ce_vs_vwap_1030 = (float(mo_v["atm_open_ce_vs_vwap"].iloc[-1])
                            if mo_v["atm_open_ce_vs_vwap"].notna().any() else np.nan)
    open_pe_vs_vwap_1030 = (float(mo_v["atm_open_pe_vs_vwap"].iloc[-1])
                            if mo_v["atm_open_pe_vs_vwap"].notna().any() else np.nan)
    open_ce_minus_pe_vs_vwap = open_ce_vs_vwap_1030 - open_pe_vs_vwap_1030

    spot_vals = mo["spot"].values
    if len(spot_vals) > 5:
        xs          = np.arange(len(spot_vals))
        spot_slope  = float(np.polyfit(xs, spot_vals, 1)[0])
        spot_rv_morn = float(np.diff(spot_vals).std())
    else:
        spot_slope = spot_rv_morn = np.nan

    iv_vals   = mo["atm_iv_avg"].values
    iv_slope  = (float(np.polyfit(np.arange(len(iv_vals)), iv_vals, 1)[0])
                 if len(iv_vals) > 5 else np.nan)

    day_net   = close_px - open_px
    day_range = high - low
    day_eff   = day_net / day_range if day_range > 0 else 0.0

    return dict(
        date=day_min["date"].iloc[0],
        dte=int(day_min["dte"].iloc[0]),
        open=open_px, close=close_px, spot_1030=spot_1030,
        or_hi=or_hi, or_lo=or_lo,
        m_range=m_range, m_net=m_net, m_eff=m_eff,
        m_or_break_up=int(spot_1030 > or_hi),
        m_or_break_dn=int(spot_1030 < or_lo),
        str_open=str_open, str_1030=str_1030, m_str_chg_pct=m_str_chg_pct,
        iv_open=iv_open, iv_1030=iv_1030, m_iv_chg=m_iv_chg,
        pcr_open=pcr_open, pcr_1030=pcr_1030, pcr_chg=pcr_chg,
        oi_imb=oi_imb, ce_oi_d=ce_oi_d, pe_oi_d=pe_oi_d,
        straddle_vs_vwap_1030=straddle_vs_vwap_1030,
        ce_vs_vwap_1030=ce_vs_vwap_1030, pe_vs_vwap_1030=pe_vs_vwap_1030,
        vwap_cross_count=cross_count,
        time_to_first_vwap_touch=first_touch,
        straddle_vwap_slope=vwap_slope,
        open_ce_vs_vwap_1030=open_ce_vs_vwap_1030,
        open_pe_vs_vwap_1030=open_pe_vs_vwap_1030,
        open_ce_minus_pe_vs_vwap=open_ce_minus_pe_vs_vwap,
        spot_slope_morn=spot_slope, spot_rv_morn=spot_rv_morn, iv_slope_morn=iv_slope,
        day_net=day_net, day_abs_net=abs(day_net), day_range=day_range, day_eff=day_eff,
    )


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — Trajectory / snapshot features  (script 16)
# ═════════════════════════════════════════════════════════════════════════════

_WINDOWS = [("0945", "09:45"), ("1000", "10:00"), ("1015", "10:15"), ("1030", "10:30")]


def snapshot_features(day_min: pd.DataFrame) -> dict | None:
    d = day_min.sort_values("time_min").copy()
    d["time"] = d["time_min"].dt.time
    ses = d[(d["time"] >= pd.Timestamp("09:15").time()) &
            (d["time"] <= pd.Timestamp("10:30").time())]
    if len(ses) < 60:
        return None

    open_px = float(ses["spot"].iloc[0])
    out     = {"date": day_min["date"].iloc[0]}
    snaps   = {}

    for tag, ts in _WINDOWS:
        win = ses[ses["time"] <= pd.Timestamp(ts).time()]
        if len(win) < 10:
            return None
        spot_t = float(win["spot"].iloc[-1])
        rng_t  = float(win["spot"].max() - win["spot"].min())
        net_t  = spot_t - open_px
        eff_t  = net_t / rng_t if rng_t > 0 else 0.0
        str_t  = float(win["atm_straddle_pct_spot"].iloc[-1])
        pcr_t  = float(win["pcr_oi"].iloc[-1]) if win["pcr_oi"].notna().any() else np.nan
        iv_t   = float(win["atm_iv_avg"].iloc[-1])
        snaps[tag] = dict(spot=spot_t, rng=rng_t, net=net_t, eff=eff_t,
                          str_=str_t, pcr=pcr_t, iv=iv_t)
        out[f"spot_{tag}"] = spot_t
        out[f"range_{tag}"] = rng_t
        out[f"net_{tag}"]   = net_t
        out[f"eff_{tag}"]   = eff_t
        out[f"str_{tag}"]   = str_t
        out[f"pcr_{tag}"]   = pcr_t
        out[f"iv_{tag}"]    = iv_t

    out["range_grow_45_30"] = snaps["1030"]["rng"] - snaps["0945"]["rng"]
    out["range_grow_00_30"] = snaps["1030"]["rng"] - snaps["1000"]["rng"]
    out["range_grow_15_30"] = snaps["1030"]["rng"] - snaps["1015"]["rng"]

    nets  = np.array([snaps[t]["net"] for t in ("0945", "1000", "1015", "1030")])
    diffs = np.diff(nets)
    if len(diffs) > 0 and diffs.std() > 0:
        final_sign = np.sign(snaps["1030"]["net"]) if snaps["1030"]["net"] != 0 else 1
        out["net_monotonicity"] = int((np.sign(diffs) == final_sign).sum()) / len(diffs)
    else:
        out["net_monotonicity"] = 0.0
    out["net_accel"] = float(diffs[-1] - diffs[0]) if len(diffs) >= 2 else 0.0

    spot_arr = ses["spot"].values
    if len(spot_arr) > 10:
        xs   = np.arange(len(spot_arr))
        sl, ic = np.polyfit(xs, spot_arr, 1)
        res  = float(np.sqrt(np.mean((spot_arr - (sl * xs + ic)) ** 2)))
        mrng = float(spot_arr.max() - spot_arr.min())
        out["spot_oscillation"] = res / mrng if mrng > 0 else 0.0
    else:
        out["spot_oscillation"] = 0.0

    pcrs = np.array([snaps[t]["pcr"] for t in ("0945", "1000", "1015", "1030")])
    if not np.isnan(pcrs).any():
        pcr_diffs = np.diff(pcrs)
        if pcr_diffs.std() > 0:
            fs = np.sign(pcrs[-1] - pcrs[0]) if pcrs[-1] != pcrs[0] else 1
            out["pcr_monotonicity"] = int((np.sign(pcr_diffs) == fs).sum()) / len(pcr_diffs)
        else:
            out["pcr_monotonicity"] = 0.0
        out["pcr_total_drift"] = float(pcrs[-1] - pcrs[0])
    else:
        out["pcr_monotonicity"] = 0.0
        out["pcr_total_drift"]  = 0.0

    strs = np.array([snaps[t]["str_"] for t in ("0945", "1000", "1015", "1030")])
    if not np.isnan(strs).any():
        str_diffs = np.diff(strs)
        if str_diffs.std() > 0:
            fs = np.sign(strs[-1] - strs[0]) if strs[-1] != strs[0] else 1
            out["str_monotonicity"] = int((np.sign(str_diffs) == fs).sum()) / len(str_diffs)
        else:
            out["str_monotonicity"] = 0.0
    else:
        out["str_monotonicity"] = 0.0

    ivs = np.array([snaps[t]["iv"] for t in ("0945", "1000", "1015", "1030")])
    if not np.isnan(ivs).any():
        out["iv_total_drift"] = float(ivs[-1] - ivs[0])
        iv_diffs = np.diff(ivs)
        if iv_diffs.std() > 0:
            fs = np.sign(ivs[-1] - ivs[0]) if ivs[-1] != ivs[0] else 1
            out["iv_monotonicity"] = int((np.sign(iv_diffs) == fs).sum()) / len(iv_diffs)
        else:
            out["iv_monotonicity"] = 0.0
    else:
        out["iv_total_drift"] = 0.0
        out["iv_monotonicity"] = 0.0

    if snaps["1000"]["rng"] > 1 and snaps["1015"]["rng"] > 1:
        out["range_growth_ratio"] = ((snaps["1030"]["rng"] - snaps["1015"]["rng"])
                                     / max(snaps["1015"]["rng"] - snaps["1000"]["rng"], 1.0))
    else:
        out["range_growth_ratio"] = 0.0

    spot_vals = ses["spot"].values
    new_highs = new_lows = 0
    cur_hi = cur_lo = spot_vals[0]
    for v in spot_vals[1:]:
        if v > cur_hi:
            new_highs += 1; cur_hi = v
        elif v < cur_lo:
            new_lows  += 1; cur_lo = v
    out["new_high_count"] = new_highs
    out["new_low_count"]  = new_lows
    out["hi_lo_imb"]      = (new_highs - new_lows) / max(new_highs + new_lows, 1)

    if len(spot_vals) > 1:
        threshold = open_px * 0.001
        out["big_bar_count"] = int((np.abs(np.diff(spot_vals)) > threshold).sum())
    else:
        out["big_bar_count"] = 0

    return out


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — Greek / skew / volume / max-pain features  (script 19)
# ═════════════════════════════════════════════════════════════════════════════

def greek_features(day_min: pd.DataFrame) -> dict | None:
    d  = day_min.sort_values("time_min").copy()
    d["time"] = d["time_min"].dt.time
    mo = d[(d["time"] >= pd.Timestamp("09:15").time()) &
           (d["time"] <= pd.Timestamp("10:30").time())]
    if len(mo) < 60:
        return None

    out      = {"date": day_min["date"].iloc[0]}
    open_row = mo.iloc[0]
    last_row = mo.iloc[-1]
    spot_open = float(open_row["spot"])
    spot_1030 = float(last_row["spot"])

    out["net_delta_open"] = float(open_row["net_delta"]) / 1e6
    out["net_delta_1030"] = float(last_row["net_delta"]) / 1e6
    out["net_delta_chg"]  = out["net_delta_1030"] - out["net_delta_open"]

    nd_vals = mo["net_delta"].values / 1e6
    if len(nd_vals) > 5 and not np.isnan(nd_vals).all():
        xs   = np.arange(len(nd_vals))
        mask = ~np.isnan(nd_vals)
        out["net_delta_slope"] = (float(np.polyfit(xs[mask], nd_vals[mask], 1)[0])
                                  if mask.sum() > 2 else 0.0)
    else:
        out["net_delta_slope"] = 0.0

    out["iv_skew_open"] = float(open_row["iv_skew"]) if not np.isnan(open_row["iv_skew"]) else 0.0
    out["iv_skew_1030"] = float(last_row["iv_skew"]) if not np.isnan(last_row["iv_skew"]) else 0.0
    out["iv_skew_chg"]  = out["iv_skew_1030"] - out["iv_skew_open"]

    sk_vals = mo["iv_skew"].ffill().values
    if len(sk_vals) > 5:
        xs   = np.arange(len(sk_vals))
        mask = ~np.isnan(sk_vals)
        out["iv_skew_slope"] = (float(np.polyfit(xs[mask], sk_vals[mask], 1)[0])
                                if mask.sum() > 2 else 0.0)
    else:
        out["iv_skew_slope"] = 0.0

    out["otm_ce_iv_1030"] = float(last_row["skew_ce_iv"]) if not np.isnan(last_row["skew_ce_iv"]) else 0.0
    out["otm_pe_iv_1030"] = float(last_row["skew_pe_iv"]) if not np.isnan(last_row["skew_pe_iv"]) else 0.0

    ce_vol_morn = float(last_row["total_ce_vol"] - open_row["total_ce_vol"])
    pe_vol_morn = float(last_row["total_pe_vol"] - open_row["total_pe_vol"])
    total_vol   = ce_vol_morn + pe_vol_morn
    out["ce_pe_vol_ratio"] = ce_vol_morn / pe_vol_morn if pe_vol_morn > 0 else 1.0
    out["vol_imb"]   = (ce_vol_morn - pe_vol_morn) / total_vol if total_vol > 0 else 0.0
    out["ce_vol_morn"] = ce_vol_morn / 1e6
    out["pe_vol_morn"] = pe_vol_morn / 1e6

    mp_1030 = float(last_row["max_pain"])
    mp_open = float(open_row["max_pain"])
    out["max_pain_1030"]     = mp_1030
    out["max_pain_dist_pct"] = (spot_1030 - mp_1030) / spot_1030 * 100.0
    out["max_pain_drift"]    = mp_1030 - mp_open

    out["ba_spread_ce_1030"]   = float(last_row["ba_spread_ce"])
    out["ba_spread_pe_1030"]   = float(last_row["ba_spread_pe"])
    out["ba_spread_mean_morn"] = float((mo["ba_spread_ce"] + mo["ba_spread_pe"]).mean() / 2.0)

    m_net = spot_1030 - spot_open
    out["delta_dir_confirm"] = float(np.sign(out["net_delta_chg"]) * np.sign(m_net))
    out["skew_dir_confirm"]  = float(-out["iv_skew_chg"] * np.sign(m_net))
    out["vol_dir_confirm"]   = float(out["vol_imb"] * np.sign(m_net))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# STEP 5 — Engineered features  (script 24)
# ═════════════════════════════════════════════════════════════════════════════

def _add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["time_to_first_vwap_touch"] = d["time_to_first_vwap_touch"].fillna(75)
    d["abs_m_eff"]      = d["m_eff"].abs()
    d["straddle_comp"]  = np.where(
        d["str_open"] > 0, (d["str_open"] - d["str_1030"]) / d["str_open"], 0.0)
    d["iv_spot_div"]    = -(d["iv_slope_morn"].fillna(0)) * d["m_eff"]
    d["oi_dir_confirm"] = d["oi_imb"] * d["m_eff"]
    d["pcr_dir_confirm"]= -(d["pcr_chg"].fillna(0)) * d["m_eff"]
    or_width = (d["or_hi"] - d["or_lo"]).clip(lower=1.0)
    d["or_break_strength"] = np.where(
        d["m_or_break_up"] == 1, (d["spot_1030"] - d["or_hi"]) / or_width,
        np.where(d["m_or_break_dn"] == 1, (d["or_lo"] - d["spot_1030"]) / or_width, 0.0))
    d["chop_score"]         = d["vwap_cross_count"] / (d["abs_m_eff"] + 0.1)
    d["straddle_vs_range"]  = d["str_1030"] / d["m_range"].clip(lower=1.0)
    d["trend_conviction"]   = d["abs_m_eff"] * d["oi_imb"].abs()
    d["range_per_iv"]       = d["m_range"] / d["iv_open"].clip(lower=0.01)
    d["abs_oi_imb"]         = d["oi_imb"].abs()
    d["or_inside"]          = ((d["m_or_break_up"] == 0) & (d["m_or_break_dn"] == 0)).astype(int)
    return d


# ═════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═════════════════════════════════════════════════════════════════════════════

def predict_day(csv_path: str, date, artifact: dict, tau: float = 0.65) -> dict | None:
    """
    Build features for one day and return prediction.

    Parameters
    ----------
    csv_path : full path to YYYYMMDD_nifty_iv_data.csv
    date     : pd.Timestamp or YYYYMMDD string
    artifact : dict loaded from layer1_v1.pkl
    tau      : confidence threshold; below this signal = "SKIP"

    Returns
    -------
    dict with keys: pred_class, conf, signal, p_UP, p_DOWN, p_RANGE
    or None if features could not be built.
    """
    date = pd.to_datetime(date)

    minute_df = build_minute_df(csv_path)
    if minute_df is None:
        return None

    row_v2 = morning_features(minute_df)
    if row_v2 is None:
        return None
    row_v3 = snapshot_features(minute_df)
    if row_v3 is None:
        return None
    row_v4 = greek_features(minute_df)
    if row_v4 is None:
        return None

    merged = {**row_v2, **row_v3, **row_v4}
    merged["date"] = date.normalize()

    row_df = _add_engineered(pd.DataFrame([merged]))
    X      = row_df[artifact["features"]].fillna(0).to_numpy()

    proba      = artifact["model"].predict_proba(X)[0]
    cls_idx    = int(np.argmax(proba))
    pred_class = artifact["inv_map"][cls_idx]
    conf       = float(proba.max())

    return {
        "pred_class": pred_class,
        "conf":       conf,
        "signal":     pred_class if conf >= tau else "SKIP",
        "p_DOWN":     float(proba[0]),
        "p_RANGE":    float(proba[1]),
        "p_UP":       float(proba[2]),
    }
