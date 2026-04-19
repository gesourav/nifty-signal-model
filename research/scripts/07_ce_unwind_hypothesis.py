"""
Specific hypothesis: "Sudden 10% drop in CE OI with significant PE-writer build
→ wild UP move incoming."

We test multiple versions of the setup at rolling windows W ∈ {15, 30, 60} min:

  ce_drop_pct_W = (total_ce_oi(t) - total_ce_oi(t-W)) / total_ce_oi(t-W)
  pe_build_pct_W = (total_pe_oi(t) - total_pe_oi(t-W)) / total_pe_oi(t-W)

  "sudden CE unwind"   : ce_drop_pct_W <= -0.10  (10% drop)
  "mild CE unwind"     : ce_drop_pct_W <= -0.03  (3% drop)
  "PE build strong"    : pe_build_pct_W >= +0.05 (5% rise)
  "PE build mild"      : pe_build_pct_W >= +0.02

Combined setups tested:
  (A) ce_drop ≤ -10% AND pe_build ≥ +5%
  (B) ce_drop ≤ -10%   (alone)
  (C) pe_build ≥ +5%   (alone)
  (D) ce_drop ≤ -3% AND pe_build ≥ +2%   (milder)

Outcome metrics:
  - P(fwd_ret_30 > 0)   — direction hit
  - median fwd_ret_30   — size
  - P(|fwd_ret_30| ≥ 40) — "wild move" rate
  - P(fwd_ret_30 ≥ 40)  — "wild UP move" rate
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH = os.path.join(OUT_DIR, "daily_1min.parquet")

WINDOWS = [15, 30, 60]
HORIZONS = [15, 30, 60]


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for date, g in df.groupby("date"):
        g = g.sort_values("time_min").reset_index(drop=True).copy()
        for W in WINDOWS:
            ce_prev = g["total_ce_oi"].shift(W)
            pe_prev = g["total_pe_oi"].shift(W)
            g[f"ce_drop_pct_{W}"] = (g["total_ce_oi"] - ce_prev) / ce_prev
            g[f"pe_build_pct_{W}"] = (g["total_pe_oi"] - pe_prev) / pe_prev
        for h in HORIZONS:
            g[f"fwd_ret_{h}"] = g["spot"].shift(-h) - g["spot"]
        out.append(g)
    return pd.concat(out, ignore_index=True)


def cohort(df: pd.DataFrame, mask: pd.Series, label: str, horizon: int) -> dict:
    sub = df[mask][[f"fwd_ret_{horizon}"]].dropna()
    if len(sub) < 20:
        return dict(cohort=label, n=len(sub), note="too few")
    fwd = sub[f"fwd_ret_{horizon}"]
    return dict(
        cohort=label,
        n=len(sub),
        med_fwd_ret=round(float(fwd.median()), 1),
        mean_fwd_ret=round(float(fwd.mean()), 1),
        p_up=round(float((fwd > 0).mean()) * 100, 1),
        p_wild=round(float((fwd.abs() >= 40).mean()) * 100, 1),
        p_wild_up=round(float((fwd >= 40).mean()) * 100, 1),
        p_wild_dn=round(float((fwd <= -40).mean()) * 100, 1),
        p_sharp_up=round(float((fwd >= 60).mean()) * 100, 1),
    )


def main():
    minute = pd.read_parquet(MIN_PATH)
    minute["date"] = pd.to_datetime(minute["date"])
    df = build(minute)

    # restrict to 09:45–14:45
    t = df["time_min"].dt.time
    d = df[(t >= pd.Timestamp("09:45").time()) & (t <= pd.Timestamp("14:45").time())].copy()

    rep = ["# Hypothesis: Sudden CE OI drop + PE writer build-up → wild UP move\n"]
    rep.append(f"- Jan 22 – Apr 16, 2026 dataset: {d['date'].nunique()} days, {len(d):,} rows (09:45–14:45)\n")

    # Baseline
    base = cohort(d, pd.Series(True, index=d.index), "BASELINE (all rows)", 30)
    rep.append("## Reference: baseline (all rows)\n")
    rep.append(pd.DataFrame([base]).to_markdown(index=False) + "\n")

    for W in WINDOWS:
        rep.append(f"\n## Window = {W} min\n")
        ce_col = f"ce_drop_pct_{W}"
        pe_col = f"pe_build_pct_{W}"

        # Frequency of the extreme setup
        freq_10pct_drop = (d[ce_col] <= -0.10).sum()
        freq_5pct_build = (d[pe_col] >= 0.05).sum()
        freq_combo = ((d[ce_col] <= -0.10) & (d[pe_col] >= 0.05)).sum()
        rep.append(f"- Freq(CE drop ≥10%): **{freq_10pct_drop}**")
        rep.append(f"- Freq(PE build ≥5%): **{freq_5pct_build}**")
        rep.append(f"- Freq(BOTH combined): **{freq_combo}**\n")

        rows = []
        # (A) strict combo
        m = (d[ce_col] <= -0.10) & (d[pe_col] >= 0.05)
        rows.append(cohort(d, m, f"A: ce_drop≤-10% & pe_build≥+5%", 30))
        # (B) CE drop alone
        m = d[ce_col] <= -0.10
        rows.append(cohort(d, m, f"B: ce_drop≤-10% (alone)", 30))
        # (C) PE build alone
        m = d[pe_col] >= 0.05
        rows.append(cohort(d, m, f"C: pe_build≥+5% (alone)", 30))
        # (D) milder combo
        m = (d[ce_col] <= -0.03) & (d[pe_col] >= 0.02)
        rows.append(cohort(d, m, f"D: ce_drop≤-3% & pe_build≥+2%", 30))
        # (E) extreme: ce_drop & pe_build_strong (top 5%)
        pe_thr = d[pe_col].quantile(0.95)
        m = (d[ce_col] <= -0.10) & (d[pe_col] >= pe_thr)
        rows.append(cohort(d, m, f"E: ce_drop≤-10% & pe_build top-5% (≥{pe_thr*100:.1f}%)", 30))
        # Contra (for completeness)
        m = (d[ce_col] >= 0.10) & (d[pe_col] <= -0.05)
        rows.append(cohort(d, m, f"CONTRA: ce_build≥+10% & pe_drop≤-5%", 30))

        rep.append(pd.DataFrame(rows).to_markdown(index=False) + "\n")

        # More horizons for the strict combo
        rep.append(f"\n### Strict combo (A) across horizons, window={W}\n")
        horizon_rows = []
        for h in HORIZONS:
            mm = (d[ce_col] <= -0.10) & (d[pe_col] >= 0.05)
            horizon_rows.append(cohort(d, mm, f"h={h}", h))
        rep.append(pd.DataFrame(horizon_rows).to_markdown(index=False) + "\n")

    # Quantile-view: what DOES CE_drop look like empirically?
    rep.append("\n## Empirical distribution of rolling CE OI change (%)\n")
    qrows = []
    for W in WINDOWS:
        s = d[f"ce_drop_pct_{W}"].dropna() * 100
        qrows.append(
            dict(
                window=W,
                p01=round(s.quantile(0.01), 2),
                p05=round(s.quantile(0.05), 2),
                p25=round(s.quantile(0.25), 2),
                p50=round(s.quantile(0.5), 2),
                p75=round(s.quantile(0.75), 2),
                p95=round(s.quantile(0.95), 2),
                p99=round(s.quantile(0.99), 2),
                max_drop=round(s.min(), 2),
            )
        )
    rep.append(pd.DataFrame(qrows).to_markdown(index=False) + "\n")
    rep.append(
        "\n**Interpretation:** a 10% CE-OI drop in a 15-min rolling window is itself a "
        "rare event — likely beyond the 99th percentile of the empirical distribution. "
        "A more realistic 'sudden unwind' threshold is the p05 row shown above.\n"
    )

    # Also show the same for PE build
    rep.append("\n## Empirical distribution of rolling PE OI change (%)\n")
    qrows = []
    for W in WINDOWS:
        s = d[f"pe_build_pct_{W}"].dropna() * 100
        qrows.append(
            dict(
                window=W,
                p01=round(s.quantile(0.01), 2),
                p05=round(s.quantile(0.05), 2),
                p50=round(s.quantile(0.5), 2),
                p95=round(s.quantile(0.95), 2),
                p99=round(s.quantile(0.99), 2),
                max_build=round(s.max(), 2),
            )
        )
    rep.append(pd.DataFrame(qrows).to_markdown(index=False) + "\n")

    # Realistic tail-driven combo: ce_drop in bottom 5% + pe_build in top 5%
    rep.append("\n## Tail-driven realistic setup — combo of percentile thresholds\n")
    trows = []
    for W in WINDOWS:
        ce_col = f"ce_drop_pct_{W}"
        pe_col = f"pe_build_pct_{W}"
        ce_thr = d[ce_col].quantile(0.05)
        pe_thr = d[pe_col].quantile(0.95)
        m = (d[ce_col] <= ce_thr) & (d[pe_col] >= pe_thr)
        lab = f"W={W}: ce≤p05 ({ce_thr*100:.2f}%) AND pe≥p95 ({pe_thr*100:.2f}%)"
        trows.append(cohort(d, m, lab, 30))
    rep.append(pd.DataFrame(trows).to_markdown(index=False) + "\n")

    out = os.path.join(OUT_DIR, "06_ce_unwind_hypothesis.md")
    with open(out, "w") as f:
        f.write("\n".join(rep))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
