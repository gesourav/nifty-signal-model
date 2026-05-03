"""
Build Extended Dataset — Jul 2025 to Apr 2026
==============================================
Processes all clean trading days across 2025 (Aug-Dec) and 2026 (Jan-Apr),
computes stochastic features + 180-min forward move labels + options features,
and saves a single combined CSV: research/outputs/stoch_opts_extended.csv

2025 Jul dates are excluded (UTC timestamp format).
2025 partial/truncated days are excluded automatically (< full trading session).
"""

import os, sys, importlib.util
import numpy as np
import pandas as pd

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUT_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"
OUT_CSV  = os.path.join(OUT_DIR, "stoch_opts_extended.csv")

FWD_MINS   = 180
MOVE_THRESH = 150

DTE_STRADDLE_STATS = {
    0: (0.439, 0.229), 1: (0.661, 0.484), 2: (0.773, 0.360),
    3: (0.954, 0.487), 4: (0.897, 0.436), 5: (1.025, 0.608),
    6: (1.055, 0.440),
}
SKEW_STEEP_THRESH = 2.0
PANIC_VOL_Z       = 2.5
OTM_PUT_LO, OTM_PUT_HI = 50, 300

# ── Stochastic helpers (from stoch_ml_rules.py) ───────────────────────────────

def _stoch(s, pk, sk, pd_):
    lo  = s.rolling(pk, min_periods=pk).min()
    hi  = s.rolling(pk, min_periods=pk).max()
    rng = hi - lo
    raw = np.where(rng > 0, 100.0 * (s - lo) / rng, 50.0)
    k   = pd.Series(raw, index=s.index).rolling(sk, min_periods=1).mean()
    return k.rolling(pd_, min_periods=1).mean()


def compute_stochs(spot):
    return pd.DataFrame({
        's9':  _stoch(spot,  9, 1,  3),
        's14': _stoch(spot, 14, 1,  3),
        's40': _stoch(spot, 40, 1,  4),
        's60': _stoch(spot, 60, 1, 10),
    })


def resample2(spot):
    return spot.resample('2min', origin='start').last().dropna()


# ── Data loading ──────────────────────────────────────────────────────────────

def _is_utc(date_str):
    """Returns True if the file has UTC timestamps (Jul 2025 batch)."""
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path, usecols=["Timestamp"], nrows=10)
    ts = pd.to_datetime(df["Timestamp"].iloc[0])
    return ts.hour < 6


def load_spot(date_str):
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, usecols=["Timestamp", "underlying_price"], low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if _is_utc(date_str):
        df["Timestamp"] += pd.Timedelta(hours=5, minutes=30)
    df["Timestamp"] = df["Timestamp"].dt.floor("1min")
    spot = df.groupby("Timestamp")["underlying_price"].first().sort_index()
    spot = spot.between_time("09:15", "15:29")
    return spot if len(spot) >= 60 else None


def load_raw_full(date_str):
    """Load full options chain for feature extraction."""
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    df = pd.read_csv(path, low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if _is_utc(date_str):
        df["Timestamp"] += pd.Timedelta(hours=5, minutes=30)
    df["Timestamp"] = df["Timestamp"].dt.floor("1min")
    df = df.set_index("Timestamp").sort_index()
    return df.between_time("09:15", "15:30")


# ── Determine usable dates ────────────────────────────────────────────────────

def get_usable_dates():
    all_files = sorted([
        f[:8] for f in os.listdir(DATA_DIR)
        if f.endswith("_nifty_iv_data.csv") and len(f) == 26
        and f[:4] in ("2025", "2026")
    ])

    usable = []
    for date_str in all_files:
        path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
        df = pd.read_csv(path, usecols=["Timestamp"], low_memory=False, nrows=500)
        df["ts"] = pd.to_datetime(df["Timestamp"])
        hr_min = df["ts"].dt.hour.min()
        # UTC timestamps: convert to IST, then check full day coverage
        if hr_min < 6:
            df["ts"] += pd.Timedelta(hours=5, minutes=30)
        hr_max_adj = df["ts"].dt.hour.max()
        # Load more rows to check end of day
        df2 = pd.read_csv(path, usecols=["Timestamp"], low_memory=False)
        df2["ts"] = pd.to_datetime(df2["Timestamp"])
        if hr_min < 6:
            df2["ts"] += pd.Timedelta(hours=5, minutes=30)
        hr_max_full = df2["ts"].dt.hour.max()
        n_rows = len(df2)
        if hr_max_full >= 15 and n_rows > 20000:
            usable.append(date_str)

    return all_files, usable


# ── Stochastic cross extraction ───────────────────────────────────────────────

def extract_crosses(stochs2m, spot1m, prior_eod_s60):
    s60  = stochs2m["s60"].values
    s9v  = stochs2m["s9"].values
    s14v = stochs2m["s14"].values
    s40v = stochs2m["s40"].values
    ts_list = stochs2m.index.tolist()
    records = []

    for i in range(3, len(s60)):
        p, c = s60[i-1], s60[i]
        ts   = ts_list[i]
        if   p <  20 and c >= 20: direction, level = "UP",   20
        elif p >= 20 and c <  20: direction, level = "DOWN", 20
        elif p <  80 and c >= 80: direction, level = "UP",   80
        elif p >= 80 and c <  80: direction, level = "DOWN", 80
        else: continue

        is_bull = (direction == "UP")
        sgn     = 1 if is_bull else -1

        def da(x):    return x       if is_bull else (100.0 - x)
        def dd(dx):   return dx * sgn

        s9n,  s9p1,  s9p3  = s9v[i],  s9v[i-1],  s9v[i-3]
        s14n, s14p1, s14p3 = s14v[i], s14v[i-1], s14v[i-3]
        s40n, s40p1, s40p3 = s40v[i], s40v[i-1], s40v[i-3]

        s9d  = da(s9n);  s14d = da(s14n);  s40d = da(s40n)
        casc70 = int(s9d>70) + int(s14d>70) + int(s40d>70)
        casc50 = int(s9d>50) + int(s14d>50) + int(s40d>50)

        # forward max directional move (180 min)
        fwd_val = np.nan
        if ts in spot1m.index:
            entry   = float(spot1m.loc[ts])
            cutoff  = ts + pd.Timedelta(minutes=FWD_MINS)
            future  = spot1m[(spot1m.index > ts) & (spot1m.index <= cutoff)]
            if not future.empty:
                fwd_val = float(future.max() - entry) if is_bull else float(entry - future.min())

        records.append({
            "ts":         ts, "date": ts.strftime("%Y%m%d"),
            "time":       ts.strftime("%H:%M"),
            "direction":  direction, "level": level,
            "cross_type": ("↑" if is_bull else "↓") + str(level),
            "s9": round(s9n,1), "s14": round(s14n,1),
            "s40": round(s40n,1),
            "s9_dir":    round(s9d,  1), "s14_dir":   round(s14d, 1),
            "s40_dir":   round(s40d, 1),
            "s9_d3_dir":  round(dd(s9n  - s9p3),  1),
            "s14_d3_dir": round(dd(s14n - s14p3), 1),
            "s40_d3_dir": round(dd(s40n - s40p3), 1),
            "s9_d1_dir":  round(dd(s9n  - s9p1),  1),
            "s14_d1_dir": round(dd(s14n - s14p1), 1),
            "s9_bouncing":  bool(dd(s9n  - s9p1)  < 0),
            "s14_bouncing": bool(dd(s14n - s14p1) < 0),
            "cascade_70": casc70, "cascade_50": casc50,
            "level_code": level, "hour": ts.hour,
            "prior_s60_dir": round(da(prior_eod_s60), 1),
            "dir_fwd180": fwd_val,
            "is_bigmove150": (fwd_val >= MOVE_THRESH) if not np.isnan(fwd_val) else False,
        })
    return records


# ── Options features ──────────────────────────────────────────────────────────

def build_opts_features(df_raw):
    spot_ts = df_raw.groupby(level=0)["underlying_price"].mean()
    ce_rv, ce_rp, pe_rv, pe_rp = {}, {}, {}, {}
    rows = {}

    for ts in sorted(df_raw.index.unique()):
        grp = df_raw.loc[ts]
        if isinstance(grp, pd.Series):
            grp = grp.to_frame().T
        sp = spot_ts.get(ts, np.nan)
        if np.isnan(sp): continue
        ce = grp[grp["type"] == "CE"]
        pe = grp[grp["type"] == "PE"]
        if len(ce) == 0 or len(pe) == 0: continue

        r = {"spot": sp}

        # DTE
        dte = np.nan
        if "expiry_date" in grp.columns:
            try:
                exp = pd.to_datetime(grp["expiry_date"].iloc[0])
                dte = (exp - ts.normalize()).days
            except: pass
        r["dte"] = dte

        # iv_skew, PCR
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
        quad = 0 if (gex_pos and not skew_steep) else \
               1 if (gex_pos and skew_steep)     else \
               2 if skew_steep                   else 3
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
        except: pass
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
            if ce_rv[s] > 0 and p > ce_rp[s] / ce_rv[s]: ca += 1
        pa = 0
        for _, row in pe.iterrows():
            s = row["strike"]; v = float(row.get("volume", 0) or 0); p = float(row["last_price"])
            pe_rv[s] = pe_rv.get(s, 0) + v; pe_rp[s] = pe_rp.get(s, 0) + p * v
            if pe_rv[s] > 0 and p > pe_rp[s] / pe_rv[s]: pa += 1
        r["ce_av"] = ca / max(len(ce), 1)
        r["pe_av"] = pa / max(len(pe), 1)

        # spread_vd (only if average_price exists)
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
            except: pass
        r["spread_vd"] = spread_vd; r["ce_deep_otm_vd"] = ce_deep_otm_vd

        # OTM PE OI
        pe_otm = pe[(sp - pe["strike"]).between(OTM_PUT_LO, OTM_PUT_HI)]
        r["otm_pe_oi"] = float(pe_otm["oi"].sum())

        rows[ts] = r

    feat = pd.DataFrame(rows).T
    feat.index = pd.to_datetime(feat.index)

    feat["iv_skew_slope_5m"]   = feat["iv_skew"].diff(5)
    feat["iv_skew_slope_15m"]  = feat["iv_skew"].diff(15)
    feat["straddle_slope_5m"]  = feat["straddle"].diff(5)
    feat["otm_pe_oi_delta_5m"] = feat["otm_pe_oi"].diff(5)
    feat["ce_av_3m"] = feat["ce_av"].rolling(3, min_periods=1).mean()
    feat["pe_av_3m"] = feat["pe_av"].rolling(3, min_periods=1).mean()
    feat["spread_vd_slope"] = feat["spread_vd"].rolling(5, min_periods=2).mean().diff(5)

    def flip_count_30(s):
        if len(s) < 2: return 0
        return int((pd.Series(s > 0.5).astype(int).diff().abs()).sum())
    feat["flip_count_30m"] = feat["ce_av"].rolling(30, min_periods=5).apply(flip_count_30, raw=False)
    feat["spot_range_30m"]  = feat["spot"].rolling(30, min_periods=5).apply(lambda x: x.max()-x.min(), raw=True)
    feat["rangebound"] = ((feat["flip_count_30m"] >= 4) & (feat["spot_range_30m"] < 100)).astype(int)

    # EMA features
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


def lookup_opts(feat_df, ts):
    if feat_df is None or feat_df.empty: return {}
    if ts in feat_df.index:
        row = feat_df.loc[ts]
    else:
        idx = min(feat_df.index.searchsorted(ts), len(feat_df)-1)
        row = feat_df.iloc[idx]
    if isinstance(row, pd.DataFrame): row = row.iloc[0]
    return row.to_dict()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Scanning available dates …")
    all_dates, usable = get_usable_dates()
    print(f"  All dates in DATA_DIR: {len(all_dates)}")
    print(f"  Usable (full day, IST): {len(usable)}")
    print(f"  Range: {usable[0]} → {usable[-1]}")

    all_records = []
    skipped = 0

    for i, date_str in enumerate(usable):
        spot_curr = load_spot(date_str)
        if spot_curr is None:
            skipped += 1
            continue

        # prior day s60 for stochastic seeding
        idx = all_dates.index(date_str)
        spot_prior = None
        for j in range(idx-1, max(idx-5, -1), -1):
            spot_prior = load_spot(all_dates[j])
            if spot_prior is not None:
                break

        prior_eod_s60 = 50.0
        if spot_prior is not None:
            prior_2m = resample2(spot_prior)
            prior_st = compute_stochs(prior_2m)
            prior_eod_s60 = float(prior_st["s60"].iloc[-1])

        combined = pd.concat([spot_prior, spot_curr]).sort_index() if spot_prior is not None else spot_curr.copy()
        combined_2m  = resample2(combined)
        stochs_full  = compute_stochs(combined_2m)
        curr_2m      = resample2(spot_curr)
        stochs_2m    = stochs_full.loc[curr_2m.index[0]:]

        crosses = extract_crosses(stochs_2m, spot_curr, prior_eod_s60)

        # options features for this day
        try:
            raw  = load_raw_full(date_str)
            feat = build_opts_features(raw)
        except Exception as e:
            feat = None

        for r in crosses:
            opts = lookup_opts(feat, r["ts"])
            all_records.append({**r, **opts})

        n_big = sum(1 for r in crosses if r.get("is_bigmove150"))
        if (i+1) % 10 == 0 or (i+1) == len(usable):
            print(f"  [{i+1:3d}/{len(usable)}] {date_str}  crosses={len(crosses)}  big={n_big}")

    print(f"\nDone. {len(usable)-skipped} days | {len(all_records)} crosses | {skipped} skipped")

    df = pd.DataFrame(all_records)
    y  = df["is_bigmove150"].astype(int)
    print(f"Big moves (≥{MOVE_THRESH}pts): {y.sum()} ({100*y.mean():.1f}% of all crosses)")

    # ── Direction-adjust options + EMA features ───────────────────────────────
    is_down = (df["direction"] == "DOWN")

    df["iv_sl_5m_dir"]    = np.where(is_down,  df["iv_skew_slope_5m"],  -df["iv_skew_slope_5m"])
    df["iv_sl_15m_dir"]   = np.where(is_down,  df["iv_skew_slope_15m"], -df["iv_skew_slope_15m"])
    df["iv_sk_dir"]       = np.where(is_down,  df["iv_skew"],           -df["iv_skew"])
    df["pe_av_dir"]       = np.where(is_down,  df["pe_av"],    1 - df["pe_av"])
    df["pe_av_3m_dir"]    = np.where(is_down,  df["pe_av_3m"], 1 - df["pe_av_3m"])
    df["ce_av_dir"]       = np.where(is_down,  1 - df["ce_av"],    df["ce_av"])
    df["ce_av_3m_dir"]    = np.where(is_down,  1 - df["ce_av_3m"], df["ce_av_3m"])
    df["spread_vd_dir"]       = np.where(is_down, -df["spread_vd"],       df["spread_vd"])
    df["spread_vd_slope_dir"] = np.where(is_down, -df["spread_vd_slope"], df["spread_vd_slope"])
    df["ce_deep_otm_vd_dir"]  = np.where(is_down, -df["ce_deep_otm_vd"],  df["ce_deep_otm_vd"])
    df["otm_pe_oi_delta_dir"] = np.where(is_down,  df["otm_pe_oi_delta_5m"], -df["otm_pe_oi_delta_5m"])
    df["strad_slope_dir"]     = -df["straddle_slope_5m"].abs()
    df["gex_neg_m"]           = -df["gex"] / 1e6
    for c in ["is_quad_A", "is_quad_C", "gex_pos", "panic_vol", "rangebound",
              "s9_bouncing", "s14_bouncing"]:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(int)

    df["ema9_dist_dir"]      = np.where(is_down, -df["ema9_dist"],      df["ema9_dist"])
    df["ema20_dist_dir"]     = np.where(is_down, -df["ema20_dist"],     df["ema20_dist"])
    df["ema50_dist_dir"]     = np.where(is_down, -df["ema50_dist"],     df["ema50_dist"])
    df["ema20_slope_dir"]    = np.where(is_down, -df["ema20_slope"],    df["ema20_slope"])
    df["above_ema20_dir"]    = np.where(is_down, 1 - df["above_ema20"], df["above_ema20"])
    df["above_ema50_dir"]    = np.where(is_down, 1 - df["above_ema50"], df["above_ema50"])
    df["ema9_20_spread_dir"] = np.where(is_down, -df["ema9_20_spread"], df["ema9_20_spread"])

    # Year tag for diagnostics
    df["year"] = df["ts"].astype(str).str[:4]

    print("\nBig moves by year:")
    for yr, grp in df.groupby("year"):
        n_big = int(grp["is_bigmove150"].sum())
        print(f"  {yr}: {len(grp)} crosses | {n_big} big moves ({100*n_big/len(grp):.1f}%)")

    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved: {OUT_CSV}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
