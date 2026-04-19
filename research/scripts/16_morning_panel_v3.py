"""
Script 16: morning_panel_v3 — multi-window trajectory features.

Adds snapshots at 09:45, 10:00, 10:15, 10:30 for spot and key option metrics.
Idea: TREND days have monotonically growing range / monotone PCR drift; CHOPPY
days oscillate; FLAT days stay still. A single 10:30 snapshot can't tell these
apart. Trajectory deltas between windows can.

All features computed strictly from t ≤ 10:30 — verified live-safe.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH   = os.path.join(OUT_DIR, "daily_1min.parquet")
PANEL_IN   = os.path.join(OUT_DIR, "morning_panel.parquet")
PANEL_OUT  = os.path.join(OUT_DIR, "morning_panel_v3.parquet")


WINDOWS = [
    ("0945", "09:45"),
    ("1000", "10:00"),
    ("1015", "10:15"),
    ("1030", "10:30"),
]


def snapshot_features(day_min: pd.DataFrame) -> dict | None:
    d = day_min.sort_values("time_min").copy()
    d["time"] = d["time_min"].dt.time
    ses = d[(d["time"] >= pd.Timestamp("09:15").time()) & (d["time"] <= pd.Timestamp("10:30").time())]
    if len(ses) < 60:
        return None

    open_px = float(ses["spot"].iloc[0])
    out = {"date": day_min["date"].iloc[0]}

    snaps = {}  # tag -> spot/range/etc at that window-end
    for tag, ts in WINDOWS:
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
        snaps[tag] = dict(spot=spot_t, rng=rng_t, net=net_t, eff=eff_t, str_=str_t, pcr=pcr_t, iv=iv_t)
        out[f"spot_{tag}"] = spot_t
        out[f"range_{tag}"] = rng_t
        out[f"net_{tag}"]   = net_t
        out[f"eff_{tag}"]   = eff_t
        out[f"str_{tag}"]   = str_t
        out[f"pcr_{tag}"]   = pcr_t
        out[f"iv_{tag}"]    = iv_t

    # ── Trajectory features ────────────────────────────────────────────────────
    # Range expansion: each window's range minus prior window's range.
    # TREND day: range grows steadily. CHOPPY/FLAT: small/erratic growth.
    out["range_grow_45_30"]   = snaps["1030"]["rng"] - snaps["0945"]["rng"]
    out["range_grow_00_30"]   = snaps["1030"]["rng"] - snaps["1000"]["rng"]
    out["range_grow_15_30"]   = snaps["1030"]["rng"] - snaps["1015"]["rng"]

    # Net move monotonicity: did net keep moving in same direction?
    nets = np.array([snaps["0945"]["net"], snaps["1000"]["net"], snaps["1015"]["net"], snaps["1030"]["net"]])
    diffs = np.diff(nets)
    if len(diffs) > 0 and diffs.std() > 0:
        # Fraction of consecutive moves in same direction as final net
        final_sign = np.sign(snaps["1030"]["net"]) if snaps["1030"]["net"] != 0 else 1
        agreeing = int((np.sign(diffs) == final_sign).sum())
        out["net_monotonicity"] = agreeing / len(diffs)
    else:
        out["net_monotonicity"] = 0.0

    # Net acceleration: is the move accelerating or decelerating?
    out["net_accel"] = float(diffs[-1] - diffs[0]) if len(diffs) >= 2 else 0.0

    # Spot oscillation: how much do we deviate from the linear best-fit line over morning?
    spot_arr = ses["spot"].values
    if len(spot_arr) > 10:
        xs = np.arange(len(spot_arr))
        slope, intercept = np.polyfit(xs, spot_arr, 1)
        fit = slope * xs + intercept
        residual_rms = float(np.sqrt(np.mean((spot_arr - fit) ** 2)))
        # Normalised by morning range
        morn_range = float(spot_arr.max() - spot_arr.min())
        out["spot_oscillation"] = residual_rms / morn_range if morn_range > 0 else 0.0
    else:
        out["spot_oscillation"] = 0.0

    # PCR trajectory: monotone drift or oscillating?
    pcrs = np.array([snaps["0945"]["pcr"], snaps["1000"]["pcr"], snaps["1015"]["pcr"], snaps["1030"]["pcr"]])
    if not np.isnan(pcrs).any():
        pcr_diffs = np.diff(pcrs)
        if pcr_diffs.std() > 0:
            final_pcr_sign = np.sign(pcrs[-1] - pcrs[0]) if pcrs[-1] != pcrs[0] else 1
            agreeing = int((np.sign(pcr_diffs) == final_pcr_sign).sum())
            out["pcr_monotonicity"] = agreeing / len(pcr_diffs)
        else:
            out["pcr_monotonicity"] = 0.0
        out["pcr_total_drift"] = float(pcrs[-1] - pcrs[0])
    else:
        out["pcr_monotonicity"] = 0.0
        out["pcr_total_drift"] = 0.0

    # Straddle trajectory: monotone compression or oscillation?
    strs = np.array([snaps["0945"]["str_"], snaps["1000"]["str_"], snaps["1015"]["str_"], snaps["1030"]["str_"]])
    if not np.isnan(strs).any():
        str_diffs = np.diff(strs)
        if str_diffs.std() > 0:
            final_str_sign = np.sign(strs[-1] - strs[0]) if strs[-1] != strs[0] else 1
            agreeing = int((np.sign(str_diffs) == final_str_sign).sum())
            out["str_monotonicity"] = agreeing / len(str_diffs)
        else:
            out["str_monotonicity"] = 0.0
    else:
        out["str_monotonicity"] = 0.0

    # IV trajectory
    ivs = np.array([snaps["0945"]["iv"], snaps["1000"]["iv"], snaps["1015"]["iv"], snaps["1030"]["iv"]])
    if not np.isnan(ivs).any():
        out["iv_total_drift"] = float(ivs[-1] - ivs[0])
        iv_diffs = np.diff(ivs)
        if iv_diffs.std() > 0:
            final_iv_sign = np.sign(ivs[-1] - ivs[0]) if ivs[-1] != ivs[0] else 1
            agreeing = int((np.sign(iv_diffs) == final_iv_sign).sum())
            out["iv_monotonicity"] = agreeing / len(iv_diffs)
        else:
            out["iv_monotonicity"] = 0.0
    else:
        out["iv_total_drift"] = 0.0
        out["iv_monotonicity"] = 0.0

    # Range expansion ratio: did range grow proportionally between windows?
    # Steady growth ratio ~ smooth trend.
    if snaps["1000"]["rng"] > 1 and snaps["1015"]["rng"] > 1:
        out["range_growth_ratio"] = (snaps["1030"]["rng"] - snaps["1015"]["rng"]) / max(snaps["1015"]["rng"] - snaps["1000"]["rng"], 1.0)
    else:
        out["range_growth_ratio"] = 0.0

    # New high/low frequency: how often did we make new highs vs new lows?
    spot_vals = ses["spot"].values
    new_highs = 0; new_lows = 0
    cur_hi = spot_vals[0]; cur_lo = spot_vals[0]
    for v in spot_vals[1:]:
        if v > cur_hi:
            new_highs += 1; cur_hi = v
        elif v < cur_lo:
            new_lows += 1; cur_lo = v
    out["new_high_count"] = new_highs
    out["new_low_count"]  = new_lows
    out["hi_lo_imb"]      = (new_highs - new_lows) / max(new_highs + new_lows, 1)

    # Big bar count: bars that moved > 0.1% of spot in 1 minute
    if len(spot_vals) > 1:
        bar_moves = np.abs(np.diff(spot_vals))
        threshold = open_px * 0.001
        out["big_bar_count"] = int((bar_moves > threshold).sum())
    else:
        out["big_bar_count"] = 0

    return out


def main():
    minute = pd.read_parquet(MIN_PATH)
    minute["date"] = pd.to_datetime(minute["date"])
    panel = pd.read_parquet(PANEL_IN)
    panel["date"] = pd.to_datetime(panel["date"])

    rows = []
    for date, g in minute.groupby("date"):
        r = snapshot_features(g)
        if r:
            rows.append(r)
    extra = pd.DataFrame(rows)
    extra["date"] = pd.to_datetime(extra["date"])

    merged = panel.merge(extra, on="date", how="inner", suffixes=("", "_v3"))
    merged.to_parquet(PANEL_OUT, index=False)
    print(f"Wrote {PANEL_OUT}: {len(merged)} rows × {len(merged.columns)} cols")
    print(f"New columns added: {len(extra.columns)-1}")
    print(f"Sample of new cols: {[c for c in extra.columns if c != 'date'][:10]} …")


if __name__ == "__main__":
    main()
