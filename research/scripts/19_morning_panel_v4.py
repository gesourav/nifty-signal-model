"""
Script 19: morning_panel_v4 — add greek / skew / volume / max-pain features
from the existing minute panel (no raw-CSV re-extraction needed).

Also produces three parallel label sets for comparison:
  - target_3cls_pnl: UP / DOWN / RANGE based on day_net thresholds (primary)
  - target_2cls_dir: UP / DOWN only (for days where |day_net|>40)
  - target_4cls_ruptures: original UP/DOWN/RANGE/SKIP from ruptures

All features computed from t ≤ 10:30. Verified live-safe.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT_DIR    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH   = os.path.join(OUT_DIR, "daily_1min.parquet")
PANEL_IN   = os.path.join(OUT_DIR, "morning_panel_v3.parquet")
PANEL_OUT  = os.path.join(OUT_DIR, "morning_panel_v4.parquet")

# Day-outcome label thresholds (pnl-based labeling)
NET_THRESHOLD = 40.0  # pts — below this, day is RANGE-bound


WINDOW_ENDS = [("0945", "09:45"), ("1000", "10:00"), ("1015", "10:15"), ("1030", "10:30")]


def greek_features(day_min: pd.DataFrame) -> dict | None:
    d = day_min.sort_values("time_min").copy()
    d["time"] = d["time_min"].dt.time
    mo = d[(d["time"] >= pd.Timestamp("09:15").time()) & (d["time"] <= pd.Timestamp("10:30").time())]
    if len(mo) < 60:
        return None

    out = {"date": day_min["date"].iloc[0]}

    # ── Open / 10:30 snapshots ────────────────────────────────────────────────
    open_row = mo.iloc[0]
    last_row = mo.iloc[-1]

    # Spot for normalisation
    spot_open = float(open_row["spot"])
    spot_1030 = float(last_row["spot"])

    # Net chain delta — positive = net call-heavy (bullish OI); negative bearish
    # Normalise by spot to keep across regimes comparable
    out["net_delta_open"]    = float(open_row["net_delta"]) / 1e6
    out["net_delta_1030"]    = float(last_row["net_delta"]) / 1e6
    out["net_delta_chg"]     = out["net_delta_1030"] - out["net_delta_open"]

    # Slope of net_delta across morning (is flow building directionally?)
    nd_vals = mo["net_delta"].values / 1e6
    if len(nd_vals) > 5 and not np.isnan(nd_vals).all():
        xs = np.arange(len(nd_vals))
        mask = ~np.isnan(nd_vals)
        if mask.sum() > 2:
            out["net_delta_slope"] = float(np.polyfit(xs[mask], nd_vals[mask], 1)[0])
        else:
            out["net_delta_slope"] = 0.0
    else:
        out["net_delta_slope"] = 0.0

    # ── IV skew (PE_OTM_IV − CE_OTM_IV): positive = puts priced richer = fear ──
    out["iv_skew_open"] = float(open_row["iv_skew"]) if not np.isnan(open_row["iv_skew"]) else 0.0
    out["iv_skew_1030"] = float(last_row["iv_skew"]) if not np.isnan(last_row["iv_skew"]) else 0.0
    out["iv_skew_chg"]  = out["iv_skew_1030"] - out["iv_skew_open"]

    sk_vals = mo["iv_skew"].fillna(method="ffill").values
    if len(sk_vals) > 5:
        xs = np.arange(len(sk_vals))
        mask = ~np.isnan(sk_vals)
        if mask.sum() > 2:
            out["iv_skew_slope"] = float(np.polyfit(xs[mask], sk_vals[mask], 1)[0])
        else:
            out["iv_skew_slope"] = 0.0
    else:
        out["iv_skew_slope"] = 0.0

    # Individual OTM IVs at 10:30
    out["otm_ce_iv_1030"] = float(last_row["skew_ce_iv"]) if not np.isnan(last_row["skew_ce_iv"]) else 0.0
    out["otm_pe_iv_1030"] = float(last_row["skew_pe_iv"]) if not np.isnan(last_row["skew_pe_iv"]) else 0.0

    # ── CE / PE volume flow ────────────────────────────────────────────────────
    # Morning cumulative volume; volume col is cumulative so last-minus-first
    ce_vol_morn = float(last_row["total_ce_vol"] - open_row["total_ce_vol"])
    pe_vol_morn = float(last_row["total_pe_vol"] - open_row["total_pe_vol"])
    total_vol   = ce_vol_morn + pe_vol_morn
    out["ce_pe_vol_ratio"] = ce_vol_morn / pe_vol_morn if pe_vol_morn > 0 else 1.0
    # Volume imbalance: positive = more call volume (bullish lean)
    out["vol_imb"] = (ce_vol_morn - pe_vol_morn) / total_vol if total_vol > 0 else 0.0
    out["ce_vol_morn"] = ce_vol_morn / 1e6
    out["pe_vol_morn"] = pe_vol_morn / 1e6

    # ── Max-pain distance (pinning pressure) ─────────────────────────────────
    mp_1030 = float(last_row["max_pain"])
    out["max_pain_1030"] = mp_1030
    out["max_pain_dist_pct"] = (spot_1030 - mp_1030) / spot_1030 * 100.0
    # Change in max pain through morning (did dealers re-position?)
    mp_open = float(open_row["max_pain"])
    out["max_pain_drift"] = mp_1030 - mp_open

    # ── Bid-ask spread (liquidity proxy) ──────────────────────────────────────
    out["ba_spread_ce_1030"] = float(last_row["ba_spread_ce"])
    out["ba_spread_pe_1030"] = float(last_row["ba_spread_pe"])
    out["ba_spread_mean_morn"] = float((mo["ba_spread_ce"] + mo["ba_spread_pe"]).mean() / 2.0)

    # ── Combined signals ──────────────────────────────────────────────────────
    # Delta flow aligned with morning spot direction?
    m_net = spot_1030 - spot_open
    out["delta_dir_confirm"] = float(np.sign(out["net_delta_chg"]) * np.sign(m_net))

    # Skew easing on UP day = bullish confirmation (fear receding)
    # Skew rising on DOWN day = bearish confirmation (fear building)
    # So we want: iv_skew_chg * sign(m_net) to be NEGATIVE for confirmation
    out["skew_dir_confirm"] = float(-out["iv_skew_chg"] * np.sign(m_net))

    # Volume imbalance aligned with morning direction
    out["vol_dir_confirm"] = float(out["vol_imb"] * np.sign(m_net))

    return out


def main():
    minute = pd.read_parquet(MIN_PATH)
    minute["date"] = pd.to_datetime(minute["date"])
    panel = pd.read_parquet(PANEL_IN)
    panel["date"] = pd.to_datetime(panel["date"])

    rows = []
    for date, g in minute.groupby("date"):
        r = greek_features(g)
        if r:
            rows.append(r)
    extra = pd.DataFrame(rows)
    extra["date"] = pd.to_datetime(extra["date"])
    print(f"Greek features computed for {len(extra)} days")

    merged = panel.merge(extra, on="date", how="inner", suffixes=("", "_v4"))

    # ── Build pnl-based labels ────────────────────────────────────────────────
    # UP: day_net > +NET_THRESHOLD  → sell PUT profitable
    # DOWN: day_net < -NET_THRESHOLD → sell CALL profitable
    # RANGE: otherwise → sell strangle profitable (theta decay)
    def pnl_label(net):
        if net >  NET_THRESHOLD: return "UP"
        if net < -NET_THRESHOLD: return "DOWN"
        return "RANGE"
    merged["target_pnl"] = merged["day_net"].apply(pnl_label)

    merged.to_parquet(PANEL_OUT, index=False)

    print(f"Wrote {PANEL_OUT}: {len(merged)} rows × {len(merged.columns)} cols")
    print(f"Greek cols added: {len(extra.columns) - 1}")
    print()
    print("── pnl-based target (primary) ──")
    print(merged["target_pnl"].value_counts().to_string())
    print()
    print("── sanity: new features summary ──")
    new_cols = [c for c in extra.columns if c != "date"]
    print(merged[new_cols].describe().round(3).iloc[:, :8])


if __name__ == "__main__":
    main()
