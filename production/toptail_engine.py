"""
Toptail Engine — Self-Contained Inference Engine
=================================================
Detects s60 stochastic crosses, extracts features, and applies the
hardcoded DTree-d4 filter to decide whether to fire a sell signal.

Signal logic:
  UP cross   (s60 crosses 20 from below) → potential bottom → sell OTM PE
  DOWN cross (s60 crosses 80 from above) → potential top    → sell OTM CE

OTM strike = ATM ± 50  (ATM = round(spot/50)*50)
Stop loss   = max(0.30 × initial_premium, 30rs) increase
EOD exit    = 15:25 IST

Public API:
  process_day(date_str, data_dir) → list of signal dicts
  get_option_premium(raw, ts, opt_type, strike) → float or None
  compute_sl(initial_prem) → (sl_increase, sl_level)
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────
STRIKE_STEP  = 50
SL_PCT       = 0.30
SL_MIN_PTS   = 30
EOD_EXIT_H   = 15
EOD_EXIT_M   = 25

DTE_STRADDLE_STATS = {
    0: (0.439, 0.229), 1: (0.661, 0.484), 2: (0.773, 0.360),
    3: (0.954, 0.487), 4: (0.897, 0.436), 5: (1.025, 0.608),
    6: (1.055, 0.440),
}
SKEW_STEEP_THRESH = 2.0
PANIC_VOL_Z       = 2.5
OTM_PUT_LO        = 50
OTM_PUT_HI        = 300


# ── Stochastic helpers ────────────────────────────────────────────────────────

def _stoch(s: pd.Series, pk: int, sk: int, pd_: int) -> pd.Series:
    lo  = s.rolling(pk, min_periods=pk).min()
    hi  = s.rolling(pk, min_periods=pk).max()
    rng = hi - lo
    raw = np.where(rng > 0, 100.0 * (s - lo) / rng, 50.0)
    k   = pd.Series(raw, index=s.index).rolling(sk, min_periods=1).mean()
    return k.rolling(pd_, min_periods=1).mean()


def compute_stochs(spot: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        's9':  _stoch(spot,  9, 1,  3),
        's14': _stoch(spot, 14, 1,  3),
        's40': _stoch(spot, 40, 1,  4),
        's60': _stoch(spot, 60, 1, 10),
    })


def resample2(spot: pd.Series) -> pd.Series:
    return spot.resample('2min', origin='start').last().dropna()


# ── Data loading ──────────────────────────────────────────────────────────────

def _is_utc(date_str: str, data_dir: str) -> bool:
    path = os.path.join(data_dir, f"{date_str}_nifty_iv_data.csv")
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path, usecols=["Timestamp"], nrows=10)
    return pd.to_datetime(df["Timestamp"].iloc[0]).hour < 6


def load_spot(date_str: str, data_dir: str) -> pd.Series | None:
    path = os.path.join(data_dir, f"{date_str}_nifty_iv_data.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, usecols=["Timestamp", "underlying_price"], low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if _is_utc(date_str, data_dir):
        df["Timestamp"] += pd.Timedelta(hours=5, minutes=30)
    df["Timestamp"] = df["Timestamp"].dt.floor("1min")
    spot = df.groupby("Timestamp")["underlying_price"].first().sort_index()
    spot = spot.between_time("09:15", "15:29")
    return spot if len(spot) >= 60 else None


def load_raw(date_str: str, data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, f"{date_str}_nifty_iv_data.csv")
    df = pd.read_csv(path, low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if _is_utc(date_str, data_dir):
        df["Timestamp"] += pd.Timedelta(hours=5, minutes=30)
    df["Timestamp"] = df["Timestamp"].dt.floor("1min")
    df = df.set_index("Timestamp").sort_index()
    return df.between_time("09:15", "15:30")


# ── Strike helpers ────────────────────────────────────────────────────────────

def atm_strike(spot: float) -> int:
    return int(round(spot / STRIKE_STEP) * STRIKE_STEP)


def otm_strike(spot: float, direction: str) -> int:
    atm = atm_strike(spot)
    return atm - STRIKE_STEP if direction == "UP" else atm + STRIKE_STEP


def compute_sl(initial_prem: float) -> tuple[float, float]:
    sl_inc   = max(SL_PCT * initial_prem, SL_MIN_PTS)
    sl_level = initial_prem + sl_inc
    return sl_inc, sl_level


# ── Options premium lookup ────────────────────────────────────────────────────

def get_option_premium(raw: pd.DataFrame, ts: pd.Timestamp,
                       opt_type: str, strike: int) -> float | None:
    mask = (raw["type"] == opt_type) & (raw["strike"] == strike)
    s = raw[mask]["last_price"]
    if s.empty:
        return None
    series = s.groupby(level=0).first()
    if ts in series.index:
        val = float(series.loc[ts])
    else:
        idx = series.index.searchsorted(ts)
        if idx >= len(series):
            return None
        val = float(series.iloc[idx])
    return val if val > 0 else None


# ── Options feature builder (per day) ────────────────────────────────────────

def build_opts_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    spot_ts = df_raw.groupby(level=0)["underlying_price"].mean()
    ce_rv: dict = {}; ce_rp: dict = {}
    pe_rv: dict = {}; pe_rp: dict = {}
    rows: dict = {}

    for ts in sorted(df_raw.index.unique()):
        grp = df_raw.loc[ts]
        if isinstance(grp, pd.Series):
            grp = grp.to_frame().T
        sp = spot_ts.get(ts, np.nan)
        if np.isnan(sp):
            continue
        ce = grp[grp["type"] == "CE"]
        pe = grp[grp["type"] == "PE"]
        if len(ce) == 0 or len(pe) == 0:
            continue

        r: dict = {"spot": sp}

        # DTE
        dte = np.nan
        if "expiry_date" in grp.columns:
            try:
                exp = pd.to_datetime(grp["expiry_date"].iloc[0])
                dte = (exp - ts.normalize()).days
            except Exception:
                pass
        r["dte"] = dte

        # OI-weighted IV + PCR
        ce_oi = ce["oi"].sum(); pe_oi = pe["oi"].sum()
        iv_skew = pcr_oi = np.nan
        if ce_oi > 0 and pe_oi > 0:
            ce_iv = (ce["implied_volatility"] * ce["oi"]).sum() / ce_oi
            pe_iv = (pe["implied_volatility"] * pe["oi"]).sum() / pe_oi
            iv_skew = pe_iv - ce_iv
            pcr_oi  = pe_oi / ce_oi
        r["iv_skew"] = iv_skew; r["pcr_oi"] = pcr_oi

        # GEX
        gex = 0.0
        if "gamma" in ce.columns:
            gex += (ce["gamma"] * ce["oi"] * 100).sum()
            gex -= (pe["gamma"] * pe["oi"] * 100).sum()
        r["gex"] = gex

        # Quadrant
        gex_pos    = gex > 0
        skew_steep = (not np.isnan(iv_skew)) and iv_skew > SKEW_STEEP_THRESH
        if gex_pos and not skew_steep:      quad = 0   # A: range
        elif gex_pos and skew_steep:        quad = 1   # B: TRAP
        elif not gex_pos and skew_steep:    quad = 2   # C: CRASH
        else:                               quad = 3   # D: stealth
        r["quadrant"] = quad
        r["is_quad_A"] = int(quad == 0)
        r["is_quad_C"] = int(quad == 2)
        r["gex_pos"]   = int(gex_pos)

        # ATM straddle + z-score
        straddle = np.nan
        try:
            ci = (ce["strike"] - sp).abs().values.argmin()
            pi = (pe["strike"] - sp).abs().values.argmin()
            straddle = float(ce.iloc[ci]["last_price"]) + float(pe.iloc[pi]["last_price"])
        except Exception:
            pass
        straddle_pct = (straddle / sp * 100) if (not np.isnan(straddle) and sp > 0) else np.nan
        strad_z = np.nan
        if not np.isnan(straddle_pct) and not np.isnan(dte):
            mu, sigma = DTE_STRADDLE_STATS.get(int(min(dte, 6)), (1.0, 0.5))
            strad_z = (straddle_pct - mu) / sigma
        r["straddle"] = straddle; r["straddle_pct"] = straddle_pct
        r["straddle_z"] = strad_z
        r["panic_vol"]  = int((not np.isnan(strad_z)) and strad_z > PANIC_VOL_Z)

        # Session VWAP ce_av / pe_av
        ca = 0
        for _, row in ce.iterrows():
            s = row["strike"]; v = float(row.get("volume", 0) or 0); p = float(row["last_price"])
            ce_rv[s] = ce_rv.get(s, 0) + v; ce_rp[s] = ce_rp.get(s, 0) + p * v
            if ce_rv[s] > 0 and p > ce_rp[s] / ce_rv[s]:
                ca += 1
        pa = 0
        for _, row in pe.iterrows():
            s = row["strike"]; v = float(row.get("volume", 0) or 0); p = float(row["last_price"])
            pe_rv[s] = pe_rv.get(s, 0) + v; pe_rp[s] = pe_rp.get(s, 0) + p * v
            if pe_rv[s] > 0 and p > pe_rp[s] / pe_rv[s]:
                pa += 1
        r["ce_av"] = ca / max(len(ce), 1)
        r["pe_av"] = pa / max(len(pe), 1)

        # spread_vd (only when average_price column exists)
        spread_vd = ce_deep_otm_vd = np.nan
        if "average_price" in ce.columns and "average_price" in pe.columns:
            try:
                ce2 = ce[ce["average_price"] > 0].copy()
                pe2 = pe[pe["average_price"] > 0].copy()
                if len(ce2) > 0 and len(pe2) > 0:
                    ce2["vd"] = (ce2["last_price"] - ce2["average_price"]) / ce2["average_price"]
                    pe2["vd"] = (pe2["last_price"] - pe2["average_price"]) / pe2["average_price"]
                    spread_vd = float((ce2["vd"] * ce2["oi"]).sum() / ce2["oi"].sum()
                                      - (pe2["vd"] * pe2["oi"]).sum() / pe2["oi"].sum())
                    ce_otm = ce2[ce2["strike"] - sp > 100]
                    if len(ce_otm) > 0:
                        ce_deep_otm_vd = float(ce_otm["vd"].mean())
            except Exception:
                pass
        r["spread_vd"] = spread_vd; r["ce_deep_otm_vd"] = ce_deep_otm_vd

        # OTM PE OI
        pe_otm = pe[(sp - pe["strike"]).between(OTM_PUT_LO, OTM_PUT_HI)]
        r["otm_pe_oi"] = float(pe_otm["oi"].sum())

        rows[ts] = r

    if not rows:
        return pd.DataFrame()

    feat = pd.DataFrame(rows).T
    feat.index = pd.to_datetime(feat.index)

    feat["iv_skew_slope_5m"]   = feat["iv_skew"].diff(5)
    feat["iv_skew_slope_15m"]  = feat["iv_skew"].diff(15)
    feat["straddle_slope_5m"]  = feat["straddle"].diff(5)
    feat["otm_pe_oi_delta_5m"] = feat["otm_pe_oi"].diff(5)
    feat["ce_av_3m"] = feat["ce_av"].rolling(3, min_periods=1).mean()
    feat["pe_av_3m"] = feat["pe_av"].rolling(3, min_periods=1).mean()
    feat["spread_vd_slope"] = feat["spread_vd"].rolling(5, min_periods=2).mean().diff(5)

    def _flip30(s: np.ndarray) -> float:
        if len(s) < 2:
            return 0.0
        return float(int((pd.Series(s > 0.5).astype(int).diff().abs()).sum()))

    feat["flip_count_30m"] = feat["ce_av"].rolling(30, min_periods=5).apply(_flip30, raw=False)
    feat["spot_range_30m"] = feat["spot"].rolling(30, min_periods=5).apply(
        lambda x: float(x.max() - x.min()), raw=True)
    feat["rangebound"] = ((feat["flip_count_30m"] >= 4) & (feat["spot_range_30m"] < 100)).astype(int)

    feat["ema9"]  = feat["spot"].ewm(span=9,  adjust=False).mean()
    feat["ema20"] = feat["spot"].ewm(span=20, adjust=False).mean()
    feat["ema50"] = feat["spot"].ewm(span=50, adjust=False).mean()
    feat["ema9_dist"]      = (feat["spot"] - feat["ema9"])  / feat["spot"] * 100
    feat["ema20_dist"]     = (feat["spot"] - feat["ema20"]) / feat["spot"] * 100
    feat["ema50_dist"]     = (feat["spot"] - feat["ema50"]) / feat["spot"] * 100
    feat["ema20_slope"]    = feat["ema20"].diff(5) / feat["ema20"] * 100
    feat["above_ema20"]    = (feat["spot"] > feat["ema20"]).astype(int)
    feat["above_ema50"]    = (feat["spot"] > feat["ema50"]).astype(int)
    feat["ema9_20_spread"] = (feat["ema9"] - feat["ema20"]) / feat["spot"] * 100

    return feat


def lookup_opts(feat_df: pd.DataFrame, ts: pd.Timestamp) -> dict:
    if feat_df is None or feat_df.empty:
        return {}
    if ts in feat_df.index:
        row = feat_df.loc[ts]
    else:
        idx = min(feat_df.index.searchsorted(ts), len(feat_df) - 1)
        row = feat_df.iloc[idx]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return row.to_dict()


# ── Direction adjustment ──────────────────────────────────────────────────────

def direction_adjust(row: dict, direction: str) -> dict:
    """Apply direction-adjustment to all options features. UP = bull, DOWN = bear."""
    is_down = direction == "DOWN"
    sgn = -1 if is_down else 1

    def da(x):   return (100.0 - x) if is_down else x
    def flip(x): return (1 - x)     if is_down else x

    d = dict(row)
    iv5  = d.get("iv_skew_slope_5m",  np.nan)
    iv15 = d.get("iv_skew_slope_15m", np.nan)
    ivsk = d.get("iv_skew",           np.nan)
    pe3  = d.get("pe_av_3m",          np.nan)
    ce3  = d.get("ce_av_3m",          np.nan)
    svd  = d.get("spread_vd",         np.nan)
    svds = d.get("spread_vd_slope",   np.nan)
    cdvd = d.get("ce_deep_otm_vd",    np.nan)
    oidd = d.get("otm_pe_oi_delta_5m",np.nan)
    sslp = d.get("straddle_slope_5m", np.nan)
    gex  = d.get("gex",               np.nan)
    e9d  = d.get("ema9_dist",         np.nan)
    e20d = d.get("ema20_dist",        np.nan)
    e50d = d.get("ema50_dist",        np.nan)
    e20s = d.get("ema20_slope",       np.nan)
    a20  = d.get("above_ema20",       np.nan)
    a50  = d.get("above_ema50",       np.nan)
    e920 = d.get("ema9_20_spread",    np.nan)

    d["iv_sl_5m_dir"]        = sgn * iv5  if not np.isnan(iv5)  else np.nan
    d["iv_sl_15m_dir"]       = sgn * iv15 if not np.isnan(iv15) else np.nan
    d["iv_sk_dir"]           = sgn * ivsk if not np.isnan(ivsk) else np.nan
    d["pe_av_3m_dir"]        = (pe3 if is_down else 1 - pe3) if not np.isnan(pe3) else np.nan
    d["ce_av_3m_dir"]        = (1 - ce3 if is_down else ce3)  if not np.isnan(ce3) else np.nan
    d["spread_vd_dir"]       = sgn * svd  if not np.isnan(svd)  else np.nan
    d["spread_vd_slope_dir"] = sgn * svds if not np.isnan(svds) else np.nan
    d["ce_deep_otm_vd_dir"]  = sgn * cdvd if not np.isnan(cdvd) else np.nan
    d["otm_pe_oi_delta_dir"] = (oidd if is_down else -oidd) if not np.isnan(oidd) else np.nan
    d["strad_slope_dir"]     = -abs(sslp) if not np.isnan(sslp) else np.nan
    d["gex_neg_m"]           = (-gex / 1e6) if not np.isnan(gex) else np.nan
    d["ema9_dist_dir"]       = sgn * e9d  if not np.isnan(e9d)  else np.nan
    d["ema20_dist_dir"]      = sgn * e20d if not np.isnan(e20d) else np.nan
    d["ema50_dist_dir"]      = sgn * e50d if not np.isnan(e50d) else np.nan
    d["ema20_slope_dir"]     = sgn * e20s if not np.isnan(e20s) else np.nan
    d["above_ema20_dir"]     = (1 - a20 if is_down else a20)   if not np.isnan(a20) else np.nan
    d["above_ema50_dir"]     = (1 - a50 if is_down else a50)   if not np.isnan(a50) else np.nan
    d["ema9_20_spread_dir"]  = sgn * e920 if not np.isnan(e920) else np.nan

    return d


# ── DTree-d4 hardcoded model ──────────────────────────────────────────────────
# Trained on 1018 s60 crosses (Aug 2025 – Apr 2026), day-randomised 5-fold CV.
# CV result: 88.7% ± 2.8% success rate vs 84.6% baseline (+4.2% lift).
# Only 7 features needed — no sklearn dependency in production.

def model_fires(hour: float, spot_range_30m: float, iv_sl_5m_dir: float,
                s40_dir: float, iv_sl_15m_dir: float,
                spread_vd_slope_dir: float, pe_av_3m_dir: float) -> bool:
    if hour > 14.5:
        return True
    if spot_range_30m <= 27.75:
        if iv_sl_5m_dir > 1.00:
            return False
        return s40_dir <= 93.30
    else:
        if iv_sl_15m_dir <= 0.09:
            return spread_vd_slope_dir > -0.04
        else:
            return pe_av_3m_dir <= 0.02


def _nan(val, default: float = 50.0) -> float:
    return default if (val is None or np.isnan(val)) else float(val)


def should_fire(cross: dict) -> tuple[bool, str]:
    """
    Evaluate model for a cross dict that already has direction-adjusted features.
    Returns (fires: bool, reason: str).
    """
    hour             = float(cross.get("hour", 0))
    spot_range_30m   = _nan(cross.get("spot_range_30m"),    50.0)
    iv_sl_5m_dir     = _nan(cross.get("iv_sl_5m_dir"),       0.0)
    s40_dir          = _nan(cross.get("s40_dir"),            50.0)
    iv_sl_15m_dir    = _nan(cross.get("iv_sl_15m_dir"),      0.0)
    spread_vd_slope_dir = _nan(cross.get("spread_vd_slope_dir"), 0.0)
    pe_av_3m_dir     = _nan(cross.get("pe_av_3m_dir"),       0.5)

    fire = model_fires(hour, spot_range_30m, iv_sl_5m_dir, s40_dir,
                       iv_sl_15m_dir, spread_vd_slope_dir, pe_av_3m_dir)

    if fire:
        if hour > 14.5:
            reason = "after-14h free zone"
        elif spot_range_30m <= 27.75:
            reason = f"quiet mkt (range={spot_range_30m:.1f}) + s40={s40_dir:.0f}≤93"
        elif iv_sl_15m_dir <= 0.09:
            reason = f"volatile mkt + spread_slope={spread_vd_slope_dir:.3f}>-0.04"
        else:
            reason = f"volatile mkt + pe_av3m={pe_av_3m_dir:.2f}≤0.02"
    else:
        if hour > 14.5:
            reason = "n/a"
        elif spot_range_30m <= 27.75:
            reason = f"quiet mkt but iv_5m={iv_sl_5m_dir:.2f}>1.00 (skew accelerating)"
        elif iv_sl_15m_dir <= 0.09:
            reason = f"volatile mkt + spread_slope={spread_vd_slope_dir:.3f}≤-0.04 (conviction fading)"
        else:
            reason = f"volatile mkt + pe_av3m={pe_av_3m_dir:.2f}>0.02 (puts still bid)"

    return fire, reason


# ── Main day processor ────────────────────────────────────────────────────────

def process_day(date_str: str, data_dir: str,
                prior_spot: pd.Series | None = None) -> list[dict]:
    """
    Process a single trading day. Returns a list of signal dicts, one per
    cross where model_fires() == True.

    Each dict includes:
      ts, direction, cross_type, spot, opt_type, strike,
      initial_prem, sl_increase, sl_level, fire_reason,
      + all stoch and options features
    """
    spot_curr = load_spot(date_str, data_dir)
    if spot_curr is None:
        return []

    # stochastic needs prior-day context for smoother seeding
    if prior_spot is not None:
        combined = pd.concat([prior_spot, spot_curr]).sort_index()
    else:
        combined = spot_curr.copy()

    combined_2m = resample2(combined)
    stochs_full = compute_stochs(combined_2m)
    curr_2m     = resample2(spot_curr)
    stochs_2m   = stochs_full.loc[curr_2m.index[0]:]

    # prior EOD s60 for prior_s60_dir feature
    if prior_spot is not None:
        prior_2m     = resample2(prior_spot)
        prior_st     = compute_stochs(prior_2m)
        prior_eod_s60 = float(prior_st["s60"].iloc[-1])
    else:
        prior_eod_s60 = 50.0

    s60_arr  = stochs_2m["s60"].values
    s9_arr   = stochs_2m["s9"].values
    s14_arr  = stochs_2m["s14"].values
    s40_arr  = stochs_2m["s40"].values
    ts_list  = stochs_2m.index.tolist()

    # options features (may fail gracefully)
    try:
        raw  = load_raw(date_str, data_dir)
        feat = build_opts_features(raw)
    except Exception:
        raw  = None
        feat = pd.DataFrame()

    signals = []
    eod_cutoff = pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} "
                               f"{EOD_EXIT_H:02d}:{EOD_EXIT_M:02d}:00")

    for i in range(3, len(s60_arr)):
        p, c = s60_arr[i-1], s60_arr[i]
        ts   = ts_list[i]

        if   p <  20 and c >= 20: direction, level = "UP",   20
        elif p >= 20 and c <  20: direction, level = "DOWN", 20
        elif p <  80 and c >= 80: direction, level = "UP",   80
        elif p >= 80 and c <  80: direction, level = "DOWN", 80
        else:
            continue

        if ts >= eod_cutoff:
            continue

        is_bull = direction == "UP"

        def da(x):  return x if is_bull else (100.0 - x)
        def dd(dx): return dx if is_bull else -dx

        s9n, s9p1, s9p3   = s9_arr[i],  s9_arr[i-1],  s9_arr[i-3]
        s14n,s14p1,s14p3  = s14_arr[i], s14_arr[i-1], s14_arr[i-3]
        s40n,s40p1,s40p3  = s40_arr[i], s40_arr[i-1], s40_arr[i-3]

        cross: dict = {
            "ts":         ts,
            "date":       date_str,
            "time":       ts.strftime("%H:%M"),
            "direction":  direction,
            "level":      level,
            "cross_type": ("↑" if is_bull else "↓") + str(level),
            "hour":       ts.hour + ts.minute / 60.0,
            "s9":  round(s9n, 1),  "s14": round(s14n, 1), "s40": round(s40n, 1),
            "s9_dir":   round(da(s9n),  1),
            "s14_dir":  round(da(s14n), 1),
            "s40_dir":  round(da(s40n), 1),
            "s9_d3_dir":  round(dd(s9n  - s9p3),  1),
            "s14_d3_dir": round(dd(s14n - s14p3), 1),
            "s40_d3_dir": round(dd(s40n - s40p3), 1),
            "s9_d1_dir":  round(dd(s9n  - s9p1),  1),
            "s14_d1_dir": round(dd(s14n - s14p1), 1),
            "s9_bouncing":  int(dd(s9n  - s9p1) < 0),
            "s14_bouncing": int(dd(s14n - s14p1) < 0),
            "cascade_70": int(da(s9n) > 70) + int(da(s14n) > 70) + int(da(s40n) > 70),
            "cascade_50": int(da(s9n) > 50) + int(da(s14n) > 50) + int(da(s40n) > 50),
            "level_code": level,
            "prior_s60_dir": round(da(prior_eod_s60), 1),
        }

        # spot at cross time
        if ts in spot_curr.index:
            spot_val = float(spot_curr.loc[ts])
        else:
            idx_ = spot_curr.index.searchsorted(ts)
            spot_val = float(spot_curr.iloc[min(idx_, len(spot_curr)-1)])
        cross["spot"] = spot_val

        # options features + direction adjustment
        opts = lookup_opts(feat, ts)
        cross.update(opts)
        cross = direction_adjust(cross, direction)

        fire, reason = should_fire(cross)
        cross["model_fires"] = fire
        cross["fire_reason"] = reason

        if fire:
            opt_type = "PE" if direction == "UP" else "CE"
            strike   = otm_strike(spot_val, direction)
            prem     = get_option_premium(raw, ts, opt_type, strike) if raw is not None else None

            cross["opt_type"]    = opt_type
            cross["strike"]      = strike
            cross["initial_prem"] = prem

            if prem is not None:
                sl_inc, sl_level = compute_sl(prem)
                cross["sl_increase"] = round(sl_inc, 2)
                cross["sl_level"]    = round(sl_level, 2)
            else:
                cross["sl_increase"] = None
                cross["sl_level"]    = None

            signals.append(cross)

    return signals
