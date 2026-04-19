"""
Phase A tail + Phase B — data audit report and OLAP conditional-normal baselines.

Audit covers: date coverage, cadence, expiry coverage, VIX availability, strike
sanity. Then builds baselines (p10/p25/p50/p75/p90) by
(DTE_bucket, time_bucket, VIX_quintile) for the core state variables.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH = os.path.join(OUT_DIR, "daily_1min.parquet")
SUM_PATH = os.path.join(OUT_DIR, "daily_summary.parquet")


def time_bucket(t: pd.Timestamp) -> str:
    h, m = t.hour, t.minute
    hm = h * 60 + m
    if hm < 9 * 60 + 30:
        return "open_15"       # 09:15–09:29
    if hm < 10 * 60:
        return "morn_45"       # 09:30–09:59
    if hm < 11 * 60:
        return "morn_mid"      # 10:00–10:59
    if hm < 12 * 60:
        return "late_morn"     # 11:00–11:59
    if hm < 13 * 60:
        return "noon"          # 12:00–12:59
    if hm < 14 * 60:
        return "early_aft"     # 13:00–13:59
    if hm < 14 * 60 + 45:
        return "aft_core"      # 14:00–14:44
    if hm < 15 * 60 + 15:
        return "late_aft"      # 14:45–15:14
    return "close"             # 15:15–15:29


def dte_bucket(dte: int) -> str:
    if dte == 0:
        return "0_expiry"
    if dte == 1:
        return "1_day"
    if dte in (2, 3):
        return "2-3_days"
    if dte in (4, 5, 6):
        return "4-6_days"
    return "7+_days"


def audit(summary: pd.DataFrame, minute: pd.DataFrame) -> str:
    lines = []
    lines.append("# Data Audit\n")
    lines.append(f"- Days available: **{len(summary)}**")
    lines.append(
        f"- Date range: **{summary['date'].min().date()} → {summary['date'].max().date()}**"
    )
    lines.append(f"- Total minutes: **{len(minute):,}**")
    lines.append(
        f"- Mean minutes/day: **{summary['n_minutes'].mean():.0f}** "
        f"(min {summary['n_minutes'].min()}, max {summary['n_minutes'].max()})"
    )
    # Gaps in calendar dates (excluding weekends)
    all_dates = summary["date"].sort_values().tolist()
    full_range = pd.bdate_range(all_dates[0], all_dates[-1])
    missing = [d for d in full_range if d not in set(all_dates)]
    lines.append(f"- Missing business days in range: **{len(missing)}**")
    if missing:
        lines.append(
            "  - sample: " + ", ".join(str(d.date()) for d in missing[:10])
        )

    # VIX coverage
    vix_cov = minute["vix"].notna().mean() * 100
    lines.append(f"- VIX coverage on minute rows: **{vix_cov:.1f}%**")
    vix_by_date = minute.groupby(minute["date"])["vix"].apply(lambda s: s.notna().mean())
    days_with_vix = (vix_by_date > 0.5).sum()
    lines.append(f"- Days with majority VIX coverage: **{days_with_vix}/{len(summary)}**")

    # DTE distribution
    lines.append("\n## DTE distribution (weekly expiry)")
    dte_counts = summary["dte"].value_counts().sort_index()
    for d, c in dte_counts.items():
        lines.append(f"- DTE={d}: {c} days")

    # Day-of-week
    lines.append("\n## Day-of-week counts")
    dow = summary["date"].dt.day_name().value_counts()
    for k, v in dow.items():
        lines.append(f"- {k}: {v}")

    # Cadence sanity
    mins_per_day = summary["n_minutes"]
    lines.append(
        f"\n## Cadence sanity: days with <300 minutes: **{(mins_per_day < 300).sum()}**, "
        f"<350: **{(mins_per_day < 350).sum()}**"
    )

    return "\n".join(lines)


def baselines(minute: pd.DataFrame) -> pd.DataFrame:
    df = minute.copy()
    df["time_bucket"] = df["time_min"].apply(time_bucket)
    df["dte_bucket"] = df["dte"].apply(dte_bucket)

    # VIX quintile: compute within minute-level population, per minute row
    vix_q = df["vix"].dropna().quantile([0.2, 0.4, 0.6, 0.8]).values

    def vix_bin(v):
        if pd.isna(v):
            return "unknown"
        if v <= vix_q[0]:
            return "Q1_low"
        if v <= vix_q[1]:
            return "Q2"
        if v <= vix_q[2]:
            return "Q3"
        if v <= vix_q[3]:
            return "Q4"
        return "Q5_high"

    df["vix_bin"] = df["vix"].apply(vix_bin)

    metrics = [
        "atm_straddle_pct_spot",
        "atm_iv_avg",
        "spot_rv_30m",
        "pcr_oi",
        "pcr_vol",
        "iv_skew",
        "total_ce_oi",
        "total_pe_oi",
        "ce_oi_chg",
        "pe_oi_chg",
        "ba_spread_ce",
        "ba_spread_pe",
    ]
    out = []
    for (dteb, tb, vb), g in df.groupby(["dte_bucket", "time_bucket", "vix_bin"]):
        if len(g) < 20:
            continue
        row = dict(dte_bucket=dteb, time_bucket=tb, vix_bin=vb, n=len(g))
        for m in metrics:
            s = g[m].dropna()
            if len(s) < 20:
                for q in ("p10", "p25", "p50", "p75", "p90"):
                    row[f"{m}_{q}"] = np.nan
                continue
            qs = s.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).values
            for q, v in zip(("p10", "p25", "p50", "p75", "p90"), qs):
                row[f"{m}_{q}"] = v
        out.append(row)
    return pd.DataFrame(out)


def main():
    minute = pd.read_parquet(MIN_PATH)
    summary = pd.read_parquet(SUM_PATH)
    minute["date"] = pd.to_datetime(minute["date"])

    report = audit(summary, minute)

    base_df = baselines(minute)
    base_path = os.path.join(OUT_DIR, "baselines_olap.parquet")
    base_df.to_parquet(base_path, index=False)
    report += f"\n\n## OLAP baselines\n- Cells: **{len(base_df)}**\n- Saved: `{base_path}`\n"

    # Simpler marginal baselines for narrative
    report += "\n## Straddle % of spot by DTE × time_bucket (p50)\n\n"
    m = minute.copy()
    m["time_bucket"] = m["time_min"].apply(time_bucket)
    m["dte_bucket"] = m["dte"].apply(dte_bucket)
    pivot = (
        m.groupby(["dte_bucket", "time_bucket"])["atm_straddle_pct_spot"]
        .median()
        .unstack("time_bucket")
        .round(3)
    )
    report += pivot.to_markdown() + "\n"

    report += "\n## Spot 30-min realized vol (pts) by DTE × time_bucket (p50)\n\n"
    pivot2 = (
        m.groupby(["dte_bucket", "time_bucket"])["spot_rv_30m"]
        .median()
        .unstack("time_bucket")
        .round(2)
    )
    report += pivot2.to_markdown() + "\n"

    report += "\n## Straddle p90/p50 ratio by DTE × time_bucket (tail thickness)\n\n"
    piv50 = m.groupby(["dte_bucket", "time_bucket"])["atm_straddle_pct_spot"].median()
    piv90 = m.groupby(["dte_bucket", "time_bucket"])["atm_straddle_pct_spot"].quantile(0.9)
    ratio = (piv90 / piv50).unstack("time_bucket").round(2)
    report += ratio.to_markdown() + "\n"

    out_path = os.path.join(OUT_DIR, "01_audit_and_baselines.md")
    with open(out_path, "w") as f:
        f.write(report)
    print(f"Wrote {out_path}")
    print(f"Wrote {base_path}: {len(base_df)} cells")


if __name__ == "__main__":
    main()
