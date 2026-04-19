"""
Phase D+ — OI Compass analysis.

Replicates the OI-Compass logic: rolling ΔOI over a window, split CE vs PE,
with "share of day's ΔOI" to flag fresh/concentrated pressure.

Features (computed per minute):

  Absolute rolling build (weekly expiry only, totals across strikes):
    dCE_W   = total_ce_oi(t) - total_ce_oi(t - W)
    dPE_W   = total_pe_oi(t) - total_pe_oi(t - W)

  Net imbalance (signed; positive = PE-heavy = bullish):
    net_W   = dPE_W - dCE_W

  Writer-side label (matches the Compass "Strong Bullish/Bearish" banners):
    fresh_ce_write  = dCE_W > 0 AND dCE_W > |dPE_W| * 1.5   (bearish)
    fresh_pe_write  = dPE_W > 0 AND dPE_W > |dCE_W| * 1.5   (bullish)
    fresh_ce_unwind = dCE_W < 0 AND dPE_W > 0               (bullish: shorts covering + puts writing)
    fresh_pe_unwind = dPE_W < 0 AND dCE_W > 0               (bearish)

  Day-share (how much of today's build happened in this window?):
    cum_dCE = total_ce_oi(t) - total_ce_oi(t_open)
    cum_dPE = total_pe_oi(t) - total_pe_oi(t_open)
    share_CE_W = dCE_W / cum_dCE     (1.0 = all of today's CE build was in last W min)
    share_PE_W = dPE_W / cum_dPE

  ATM-local build (vs full-chain): concentrated near-money pressure is more
  directional than wings build (wing build is usually delta-hedging flow).
    Within [ATM-200, ATM+200]:  dCE_near_W, dPE_near_W.

We measure forward returns at 15/30/60 min for each signal, plus size cohort
(dCE_W or dPE_W top decile).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH = os.path.join(OUT_DIR, "daily_1min.parquet")

HORIZONS = [15, 30, 60]
WINDOWS = [15, 30, 60]


def build_oi_features(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for date, g in df.groupby("date"):
        g = g.sort_values("time_min").reset_index(drop=True).copy()
        # cumulative from open
        ce_open = g["total_ce_oi"].iloc[0]
        pe_open = g["total_pe_oi"].iloc[0]
        g["cum_dCE"] = g["total_ce_oi"] - ce_open
        g["cum_dPE"] = g["total_pe_oi"] - pe_open

        for W in WINDOWS:
            g[f"dCE_{W}"] = g["total_ce_oi"] - g["total_ce_oi"].shift(W)
            g[f"dPE_{W}"] = g["total_pe_oi"] - g["total_pe_oi"].shift(W)
            g[f"net_{W}"] = g[f"dPE_{W}"] - g[f"dCE_{W}"]
            # share of day-to-date build (guard small denom)
            g[f"share_CE_{W}"] = g[f"dCE_{W}"] / g["cum_dCE"].where(
                g["cum_dCE"].abs() > 1e5, np.nan
            )
            g[f"share_PE_{W}"] = g[f"dPE_{W}"] / g["cum_dPE"].where(
                g["cum_dPE"].abs() > 1e5, np.nan
            )
            # signal flags
            g[f"fresh_ce_write_{W}"] = (
                (g[f"dCE_{W}"] > 0) & (g[f"dCE_{W}"] > 1.5 * g[f"dPE_{W}"].abs())
            ).astype(int)
            g[f"fresh_pe_write_{W}"] = (
                (g[f"dPE_{W}"] > 0) & (g[f"dPE_{W}"] > 1.5 * g[f"dCE_{W}"].abs())
            ).astype(int)
            g[f"fresh_ce_unwind_{W}"] = (
                (g[f"dCE_{W}"] < 0) & (g[f"dPE_{W}"] > 0)
            ).astype(int)
            g[f"fresh_pe_unwind_{W}"] = (
                (g[f"dPE_{W}"] < 0) & (g[f"dCE_{W}"] > 0)
            ).astype(int)

        # forward outcomes
        for h in HORIZONS:
            g[f"fwd_ret_{h}"] = g["spot"].shift(-h) - g["spot"]
            g[f"fwd_abs_{h}"] = g[f"fwd_ret_{h}"].abs()

        out.append(g)
    return pd.concat(out, ignore_index=True)


def evaluate(df: pd.DataFrame) -> str:
    t = df["time_min"].dt.time
    mask = (t >= pd.Timestamp("09:45").time()) & (t <= pd.Timestamp("14:45").time())
    d = df[mask].copy()

    rep = ["# OI Compass analysis\n"]
    rep.append(f"- Minute rows: {len(d):,}  (09:45–14:45 only)\n")

    # 1) Baseline forward-return stats for calibration
    p_up = (d["fwd_ret_30"] > 0).mean()
    abs50 = d["fwd_abs_30"].median()
    rep.append(
        f"## Baseline (all rows): P(fwd_ret_30 > 0) = **{p_up*100:.1f}%**, "
        f"median |fwd_ret_30| = **{abs50:.1f} pts**\n"
    )

    # 2) Rolling-window signal: sign-match rate of net_W vs fwd_ret
    rep.append("## Rolling net-flow (dPE − dCE) → forward direction\n")
    rows = []
    for W in WINDOWS:
        for h in HORIZONS:
            s = d[[f"net_{W}", f"fwd_ret_{h}"]].dropna()
            if len(s) < 500:
                continue
            # restrict to rows where net_W has meaningful size (top 30% |net|)
            thr = s[f"net_{W}"].abs().quantile(0.7)
            sig = s[s[f"net_{W}"].abs() >= thr]
            match = (np.sign(sig[f"net_{W}"]) == np.sign(sig[f"fwd_ret_{h}"])).mean()
            rows.append(
                dict(
                    window=W, horizon=h, n_signif=len(sig),
                    median_abs_net=float(sig[f"net_{W}"].abs().median()),
                    hit_rate=round(match * 100, 1),
                    med_fwd_abs=float(sig[f"fwd_ret_{h}"].abs().median()),
                )
            )
    rep.append(pd.DataFrame(rows).to_markdown(index=False) + "\n")

    # 3) Compass-style flags — forward returns conditional on each
    rep.append("\n## Compass flags → forward 30-min return\n")
    flag_rows = []
    for W in WINDOWS:
        for flag, expected in [
            (f"fresh_pe_write_{W}", "up"),
            (f"fresh_ce_write_{W}", "down"),
            (f"fresh_pe_unwind_{W}", "down"),
            (f"fresh_ce_unwind_{W}", "up"),
        ]:
            sub = d[d[flag] == 1][["fwd_ret_30", "fwd_abs_30"]].dropna()
            if len(sub) < 200:
                continue
            p_dir = (
                (sub["fwd_ret_30"] > 0).mean()
                if expected == "up"
                else (sub["fwd_ret_30"] < 0).mean()
            )
            flag_rows.append(
                dict(
                    flag=flag, expected=expected, n=len(sub),
                    med_fwd_ret=round(sub["fwd_ret_30"].median(), 1),
                    med_fwd_abs=round(sub["fwd_abs_30"].median(), 1),
                    p_expected_dir=round(p_dir * 100, 1),
                )
            )
    rep.append(pd.DataFrame(flag_rows).to_markdown(index=False) + "\n")

    # 4) High-conviction: flag + size in top decile
    rep.append("\n## High-conviction Compass flags (flag=1 AND |net_W| in top decile of day)\n")
    hc_rows = []
    for W in WINDOWS:
        for flag_name, side_col, expected in [
            (f"fresh_pe_write_{W}", f"dPE_{W}", "up"),
            (f"fresh_ce_write_{W}", f"dCE_{W}", "down"),
        ]:
            # compute per-day top-decile threshold of the side build
            d_sorted = d.copy()
            d_sorted["thr"] = d_sorted.groupby("date")[side_col].transform(
                lambda s: s.quantile(0.9)
            )
            sub = d_sorted[
                (d_sorted[flag_name] == 1) & (d_sorted[side_col] >= d_sorted["thr"])
            ][["fwd_ret_30", "fwd_abs_30"]].dropna()
            if len(sub) < 80:
                continue
            p_dir = (
                (sub["fwd_ret_30"] > 0).mean()
                if expected == "up"
                else (sub["fwd_ret_30"] < 0).mean()
            )
            hc_rows.append(
                dict(
                    flag=flag_name, expected=expected, n=len(sub),
                    med_fwd_ret=round(sub["fwd_ret_30"].median(), 1),
                    med_fwd_abs=round(sub["fwd_ret_30"].abs().median(), 1),
                    p_expected_dir=round(p_dir * 100, 1),
                )
            )
    rep.append(pd.DataFrame(hc_rows).to_markdown(index=False) + "\n")

    # 5) Share-of-day concentration
    rep.append("\n## 'Concentrated late writing' — share of day's build in last 15 min ≥ 50%\n")
    conc_rows = []
    for side, sign, col_share, col_flag in [
        ("PE", "up", "share_PE_15", "fresh_pe_write_15"),
        ("CE", "down", "share_CE_15", "fresh_ce_write_15"),
    ]:
        sub = d[(d[col_flag] == 1) & (d[col_share] >= 0.5)][["fwd_ret_30", "fwd_abs_30"]].dropna()
        if len(sub) < 50:
            continue
        p_dir = (
            (sub["fwd_ret_30"] > 0).mean()
            if sign == "up"
            else (sub["fwd_ret_30"] < 0).mean()
        )
        conc_rows.append(
            dict(
                side=side, expected=sign, n=len(sub),
                med_fwd_ret=round(sub["fwd_ret_30"].median(), 1),
                p_expected_dir=round(p_dir * 100, 1),
            )
        )
    rep.append(pd.DataFrame(conc_rows).to_markdown(index=False) + "\n")

    # 6) Cohort interaction — flag + OR break (combines Compass with price-action context)
    rep.append("\n## Combined: Compass flag + Opening-Range break (context)\n")
    # compute OR per day once
    d["time_t"] = d["time_min"].dt.time
    ors = (
        df[(df["time_min"].dt.time < pd.Timestamp("09:30").time())]
        .groupby("date")["spot"]
        .agg(["min", "max"])
        .reset_index()
        .rename(columns={"min": "or_lo", "max": "or_hi"})
    )
    d = d.merge(ors, on="date", how="left")
    d["above_or"] = (d["spot"] > d["or_hi"]).astype(int)
    d["below_or"] = (d["spot"] < d["or_lo"]).astype(int)

    combo_rows = []
    for W in WINDOWS:
        # PE write + above OR → strong bullish
        sub = d[(d[f"fresh_pe_write_{W}"] == 1) & (d["above_or"] == 1)][
            ["fwd_ret_30", "fwd_abs_30"]
        ].dropna()
        if len(sub) >= 150:
            combo_rows.append(
                dict(
                    setup=f"fresh_PE_write_{W} + above_OR", expected="up", n=len(sub),
                    med_fwd_ret=round(sub["fwd_ret_30"].median(), 1),
                    p_expected_dir=round((sub["fwd_ret_30"] > 0).mean() * 100, 1),
                )
            )
        sub = d[(d[f"fresh_ce_write_{W}"] == 1) & (d["below_or"] == 1)][
            ["fwd_ret_30", "fwd_abs_30"]
        ].dropna()
        if len(sub) >= 150:
            combo_rows.append(
                dict(
                    setup=f"fresh_CE_write_{W} + below_OR", expected="down", n=len(sub),
                    med_fwd_ret=round(sub["fwd_ret_30"].median(), 1),
                    p_expected_dir=round((sub["fwd_ret_30"] < 0).mean() * 100, 1),
                )
            )
        # Contra: PE write + below OR (conflicting) = noise
        sub = d[(d[f"fresh_pe_write_{W}"] == 1) & (d["below_or"] == 1)][
            ["fwd_ret_30", "fwd_abs_30"]
        ].dropna()
        if len(sub) >= 150:
            combo_rows.append(
                dict(
                    setup=f"fresh_PE_write_{W} + below_OR (conflict)", expected="up",
                    n=len(sub),
                    med_fwd_ret=round(sub["fwd_ret_30"].median(), 1),
                    p_expected_dir=round((sub["fwd_ret_30"] > 0).mean() * 100, 1),
                )
            )
    rep.append(pd.DataFrame(combo_rows).to_markdown(index=False) + "\n")

    # 7) Per-day, which day-types (from regime labels) have strongest Compass signal?
    try:
        labs = pd.read_parquet(os.path.join(OUT_DIR, "regime_labels.parquet"))[
            ["date", "label"]
        ]
        labs["date"] = pd.to_datetime(labs["date"])
        d2 = d.merge(labs, on="date", how="left")
        rep.append("\n## Compass signal quality by day regime (auto-label)\n")
        sig_rows = []
        for lab, grp in d2.groupby("label"):
            sub = grp[grp["fresh_pe_write_30"] == 1][["fwd_ret_30"]].dropna()
            sub2 = grp[grp["fresh_ce_write_30"] == 1][["fwd_ret_30"]].dropna()
            sig_rows.append(
                dict(
                    regime=lab,
                    n_days=grp["date"].nunique(),
                    pe_write_n=len(sub),
                    pe_write_p_up=round((sub["fwd_ret_30"] > 0).mean() * 100, 1)
                    if len(sub) > 20
                    else None,
                    ce_write_n=len(sub2),
                    ce_write_p_dn=round((sub2["fwd_ret_30"] < 0).mean() * 100, 1)
                    if len(sub2) > 20
                    else None,
                )
            )
        rep.append(pd.DataFrame(sig_rows).to_markdown(index=False) + "\n")
    except Exception as e:
        rep.append(f"- (regime join skipped: {e})\n")

    return "\n".join(rep)


def main():
    minute = pd.read_parquet(MIN_PATH)
    minute["date"] = pd.to_datetime(minute["date"])
    print(f"Building OI-Compass features on {len(minute):,} rows...", flush=True)
    df = build_oi_features(minute)
    rep = evaluate(df)
    out = os.path.join(OUT_DIR, "05_oi_compass.md")
    with open(out, "w") as f:
        f.write(rep)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
