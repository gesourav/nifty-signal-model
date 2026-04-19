"""
Phase C — Auto-regime labeling. For each day classify into one of:

    TREND_UP, TREND_DOWN, FLAT, CHOPPY, REVERSAL_UP, REVERSAL_DOWN, GAP_AND_GO

Rules (on 1-min spot series within regular session 09:15–15:15):
  net_pts       = close - open
  range_pts     = day_high - day_low
  net_pct       = |net_pts| / open * 100
  efficiency    = net_pts / range_pts          (signed, in [-1, 1])
  max_drawup    = max(spot - open)
  max_drawdown  = min(spot - open)
  morning_ret   = spot(11:30) - open
  afternoon_ret = close - spot(13:00)

Thresholds (NIFTY spot; 0.25% = ~60pt significant move):
  TRIVIAL band: |net_pts| < 40 AND range_pts < 70   → FLAT
  TREND         : |net_pts| >= 60 AND efficiency >= 0.55
  GAP_AND_GO    : first-15-min range >= 40 pts AND same-sign net_pts >= 60 AND range extends
  REVERSAL      : morning and afternoon signs differ AND both legs >= 40 pts
  CHOPPY        : everything else

Compare against user's 33 manual labels (Mar 2 – Apr 16).
"""

from __future__ import annotations

import os
from io import StringIO

import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH = os.path.join(OUT_DIR, "daily_1min.parquet")
SUM_PATH = os.path.join(OUT_DIR, "daily_summary.parquet")

MANUAL_LABELS_RAW = """
date,manual_label
2026-03-02,FLAT
2026-03-03,MISSING
2026-03-04,TREND_UP
2026-03-05,MISSING
2026-03-06,CHOPPY
2026-03-09,CHOPPY
2026-03-10,FLAT
2026-03-11,TREND_DOWN
2026-03-12,CHOPPY
2026-03-13,REVERSAL_UP
2026-03-16,TREND_UP
2026-03-17,FLAT
2026-03-18,MISSING
2026-03-19,TREND_UP
2026-03-20,FLAT
2026-03-23,CHOPPY
2026-03-24,TREND_UP
2026-03-25,TREND_UP
2026-03-26,MISSING
2026-03-27,FLAT
2026-03-30,MISSING
2026-03-31,FLAT
2026-04-01,MISSING
2026-04-02,TREND_UP
2026-04-06,TREND_UP
2026-04-07,FLAT
2026-04-08,FLAT
2026-04-09,CHOPPY
2026-04-10,FLAT
2026-04-13,TREND_UP
2026-04-15,REVERSAL_UP
2026-04-16,REVERSAL_DOWN
"""


def load_manual() -> pd.DataFrame:
    m = pd.read_csv(StringIO(MANUAL_LABELS_RAW.strip()))
    m["date"] = pd.to_datetime(m["date"])
    m = m[m["manual_label"] != "MISSING"].reset_index(drop=True)
    return m


def label_day(day_min: pd.DataFrame) -> dict:
    d = day_min.copy()
    # Session-only: 09:15 to 15:15
    d["time"] = d["time_min"].dt.time
    d = d[(d["time"] >= pd.Timestamp("09:15").time()) & (d["time"] <= pd.Timestamp("15:15").time())]
    if d.empty:
        return dict(label="UNKNOWN")
    open_px = float(d["spot"].iloc[0])
    close_px = float(d["spot"].iloc[-1])
    high = float(d["spot"].max())
    low = float(d["spot"].min())
    net = close_px - open_px
    rng = high - low
    net_pct = abs(net) / open_px * 100

    # Time anchors
    t_930 = pd.Timestamp("09:30").time()
    t_1130 = pd.Timestamp("11:30").time()
    t_1300 = pd.Timestamp("13:00").time()
    t_1400 = pd.Timestamp("14:00").time()

    first15 = d[d["time"] < t_930]
    first15_range = (first15["spot"].max() - first15["spot"].min()) if not first15.empty else 0.0

    m1130 = d[d["time"] <= t_1130]
    spot_1130 = float(m1130["spot"].iloc[-1]) if not m1130.empty else open_px
    morning_ret = spot_1130 - open_px

    m1300 = d[d["time"] <= t_1300]
    spot_1300 = float(m1300["spot"].iloc[-1]) if not m1300.empty else open_px
    afternoon_ret = close_px - spot_1300

    m1400 = d[d["time"] >= t_1400]
    pm_high = float(m1400["spot"].max()) if not m1400.empty else open_px
    pm_low = float(m1400["spot"].min()) if not m1400.empty else open_px
    pm_range = pm_high - pm_low

    efficiency = net / rng if rng > 0 else 0.0

    # Drawup / drawdown from open
    drawup = float(d["spot"].max() - open_px)
    drawdown = float(d["spot"].min() - open_px)

    # ---- label ----
    abs_net = abs(net)
    label = None

    # FLAT: both net and range are small
    if abs_net < 40 and rng < 70:
        label = "FLAT"
    # TREND: strong net move & path-efficient
    elif abs_net >= 60 and efficiency >= 0.55:
        label = "TREND_UP" if net > 0 else "TREND_DOWN"
    # GAP_AND_GO (subtype of trend): big first-15-min range same direction as net
    # REVERSAL: morning and afternoon point opposite ways, both >= 35 pts
    elif morning_ret * afternoon_ret < 0 and abs(morning_ret) >= 35 and abs(afternoon_ret) >= 35:
        label = "REVERSAL_UP" if afternoon_ret > 0 else "REVERSAL_DOWN"
    # Range expansion but not efficient → CHOPPY
    elif rng >= 70 and abs(efficiency) < 0.55:
        label = "CHOPPY"
    # Small net but some range, not choppy enough → FLAT
    elif abs_net < 50:
        label = "FLAT"
    else:
        # moderate net, moderate efficiency → weak trend
        label = "TREND_UP" if net > 0 else "TREND_DOWN"

    return dict(
        label=label,
        open=open_px, close=close_px, high=high, low=low,
        net_pts=net, range_pts=rng, net_pct=net_pct, efficiency=efficiency,
        morning_ret=morning_ret, afternoon_ret=afternoon_ret,
        first15_range=first15_range, pm_range=pm_range,
        drawup=drawup, drawdown=drawdown,
    )


def main():
    minute = pd.read_parquet(MIN_PATH)
    summary = pd.read_parquet(SUM_PATH)
    minute["date"] = pd.to_datetime(minute["date"])

    labels = []
    for date, grp in minute.groupby("date"):
        row = label_day(grp)
        row["date"] = date
        labels.append(row)
    lab_df = pd.DataFrame(labels).sort_values("date").reset_index(drop=True)

    # save
    lab_df.to_parquet(os.path.join(OUT_DIR, "regime_labels.parquet"), index=False)

    # Compare to manual
    manual = load_manual()
    cmp = lab_df.merge(manual, on="date", how="inner")

    # Map "family" — reversal vs trend families for softer comparison
    def family(x: str) -> str:
        if x.startswith("TREND"):
            return "TREND"
        if x.startswith("REVERSAL"):
            return "REVERSAL"
        return x

    cmp["manual_family"] = cmp["manual_label"].apply(family)
    cmp["auto_family"] = cmp["label"].apply(family)

    exact = (cmp["label"] == cmp["manual_label"]).mean() * 100
    fam = (cmp["auto_family"] == cmp["manual_family"]).mean() * 100

    report = []
    report.append("# Auto-Regime Labeling\n")
    report.append(f"- Days labeled: **{len(lab_df)}**")
    report.append(f"- Manual overlap days: **{len(cmp)}**")
    report.append(f"- Exact-label agreement: **{exact:.1f}%**")
    report.append(f"- Family-level agreement (TREND vs REVERSAL vs FLAT vs CHOPPY): **{fam:.1f}%**\n")

    report.append("## Auto-label distribution\n")
    report.append(lab_df["label"].value_counts().to_frame("n").to_markdown() + "\n")

    report.append("## Day-by-day comparison (manual overlap)\n")
    cmp_out = cmp[[
        "date", "manual_label", "label", "net_pts", "range_pts",
        "efficiency", "morning_ret", "afternoon_ret",
    ]].copy()
    cmp_out["date"] = cmp_out["date"].dt.strftime("%Y-%m-%d")
    for c in ("net_pts", "range_pts", "efficiency", "morning_ret", "afternoon_ret"):
        cmp_out[c] = cmp_out[c].round(2)
    report.append(cmp_out.to_markdown(index=False) + "\n")

    disagreements = cmp[cmp["auto_family"] != cmp["manual_family"]]
    if len(disagreements):
        report.append("\n## Family-level disagreements\n")
        dd = disagreements[[
            "date", "manual_label", "label", "net_pts", "range_pts",
            "efficiency", "morning_ret", "afternoon_ret",
        ]].copy()
        dd["date"] = dd["date"].dt.strftime("%Y-%m-%d")
        for c in ("net_pts", "range_pts", "efficiency", "morning_ret", "afternoon_ret"):
            dd[c] = dd[c].round(2)
        report.append(dd.to_markdown(index=False) + "\n")

    # Day-level stats per auto-label
    report.append("\n## Day stats by auto-label\n")
    stats = (
        lab_df.groupby("label")
        .agg(
            n=("label", "size"),
            med_net=("net_pts", "median"),
            med_range=("range_pts", "median"),
            med_eff=("efficiency", "median"),
            med_drawup=("drawup", "median"),
            med_drawdown=("drawdown", "median"),
        )
        .round(2)
    )
    report.append(stats.to_markdown() + "\n")

    out_path = os.path.join(OUT_DIR, "02_regime_labels.md")
    with open(out_path, "w") as f:
        f.write("\n".join(report))
    print(f"Wrote {out_path}")
    print(f"Exact agreement: {exact:.1f}%, family agreement: {fam:.1f}%")


if __name__ == "__main__":
    main()
