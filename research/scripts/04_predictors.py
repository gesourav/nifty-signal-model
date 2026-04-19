"""
Phase D — Predictor discovery.

For each minute, compute candidate features and the forward outcome at
horizons {15, 30, 60} minutes:

  forward_ret_pts   = spot(t+h) - spot(t)
  forward_range_pts = max spot over (t, t+h] - min spot over (t, t+h]
  forward_abs_ret   = |forward_ret|

Candidate features (with variants of the rolling window where sensible):

  Momentum / path:
    spot_mom_W           = spot(t) - spot(t - W)      for W in {5, 10, 15, 30, 60}
    spot_rv_W            = std(spot_ret) last W mins  for W in {10, 15, 30}
    or_high_dist         = spot(t) - morning-OR high   (breakout strength)
    or_low_dist          = spot(t) - morning-OR low

  Options / IV / premium:
    straddle_mom_W       = atm_straddle(t) - atm_straddle(t - W)
    straddle_pct_level   = atm_straddle_pct_spot(t)
    straddle_vs_base     = straddle_pct_level / baseline_p50(DTE, time_bucket)  (rich/cheap)
    iv_mom_W             = atm_iv_avg(t) - atm_iv_avg(t - W)
    iv_skew_level        = skew_pe_iv - skew_ce_iv
    iv_skew_mom_W        = iv_skew(t) - iv_skew(t - W)

  OI flow:
    ce_oi_chg_W          = total_ce_oi(t) - total_ce_oi(t - W)
    pe_oi_chg_W          = total_pe_oi(t) - total_pe_oi(t - W)
    oi_flow_imbalance_W  = (pe_oi_chg_W - ce_oi_chg_W) / (pe_oi_chg_W + ce_oi_chg_W)
    pcr_oi_level
    pcr_oi_mom_W
    net_delta_level
    net_delta_mom_W

  Spot-vs-premium confirm:
    spot_up_iv_up        = sign(spot_mom_W) * sign(iv_mom_W)   (both up = strong trend)
    straddle_accel       = straddle_mom_15 - straddle_mom_30   (IV expansion accelerating)

We compute Pearson/Spearman correlations between each feature and each forward
horizon outcome, and also compute a directional "hit rate" for the largest
|forward_ret|: what's the probability that feature>0 predicts forward_ret>0?

We focus on rows where time ∈ [09:30, 14:45] and DTE ≥ 0.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH = os.path.join(OUT_DIR, "daily_1min.parquet")

HORIZONS = [15, 30, 60]
WINDOWS = [5, 10, 15, 30, 60]


def time_bucket(t: pd.Timestamp) -> str:
    h, m = t.hour, t.minute
    hm = h * 60 + m
    if hm < 9 * 60 + 30:
        return "open_15"
    if hm < 10 * 60:
        return "morn_45"
    if hm < 11 * 60:
        return "morn_mid"
    if hm < 12 * 60:
        return "late_morn"
    if hm < 13 * 60:
        return "noon"
    if hm < 14 * 60:
        return "early_aft"
    if hm < 14 * 60 + 45:
        return "aft_core"
    return "late_aft"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-day: compute momentum-style features and forward outcomes."""
    out = []
    for date, g in df.groupby("date"):
        g = g.sort_values("time_min").reset_index(drop=True).copy()
        g["spot_ret"] = g["spot"].diff()
        # Momentum windows
        for W in WINDOWS:
            g[f"spot_mom_{W}"] = g["spot"] - g["spot"].shift(W)
            g[f"straddle_mom_{W}"] = g["atm_straddle"] - g["atm_straddle"].shift(W)
            g[f"iv_mom_{W}"] = g["atm_iv_avg"] - g["atm_iv_avg"].shift(W)
            g[f"iv_skew_mom_{W}"] = g["iv_skew"] - g["iv_skew"].shift(W)
            g[f"pcr_oi_mom_{W}"] = g["pcr_oi"] - g["pcr_oi"].shift(W)
            g[f"net_delta_mom_{W}"] = g["net_delta"] - g["net_delta"].shift(W)
            g[f"ce_oi_chg_{W}"] = g["total_ce_oi"] - g["total_ce_oi"].shift(W)
            g[f"pe_oi_chg_{W}"] = g["total_pe_oi"] - g["total_pe_oi"].shift(W)
            denom = (g[f"pe_oi_chg_{W}"] + g[f"ce_oi_chg_{W}"]).replace(0, np.nan)
            g[f"oi_flow_imb_{W}"] = (g[f"pe_oi_chg_{W}"] - g[f"ce_oi_chg_{W}"]) / denom.abs()

        for W in (10, 15, 30):
            g[f"spot_rv_{W}"] = g["spot_ret"].rolling(W, min_periods=max(5, W // 2)).std()

        # Opening range
        or15 = g[g["time_min"].dt.time < pd.Timestamp("09:30").time()]
        if not or15.empty:
            or_hi = or15["spot"].max()
            or_lo = or15["spot"].min()
            g["or_high_dist"] = g["spot"] - or_hi
            g["or_low_dist"] = g["spot"] - or_lo
        else:
            g["or_high_dist"] = np.nan
            g["or_low_dist"] = np.nan

        # Levels
        g["pcr_oi_level"] = g["pcr_oi"]
        g["iv_skew_level"] = g["iv_skew"]
        g["straddle_pct_level"] = g["atm_straddle_pct_spot"]
        g["net_delta_level"] = g["net_delta"]

        # Forward outcomes
        for h in HORIZONS:
            g[f"fwd_ret_{h}"] = g["spot"].shift(-h) - g["spot"]
            g[f"fwd_abs_{h}"] = g[f"fwd_ret_{h}"].abs()
            fut_high = g["spot"].rolling(h + 1, min_periods=1).max().shift(-h)
            fut_low = g["spot"].rolling(h + 1, min_periods=1).min().shift(-h)
            g[f"fwd_range_{h}"] = fut_high - fut_low
            g[f"fwd_up_{h}"] = (g[f"fwd_ret_{h}"] > 0).astype(int)

        out.append(g)
    return pd.concat(out, ignore_index=True)


def feature_list() -> list[str]:
    feats = []
    for W in WINDOWS:
        feats += [
            f"spot_mom_{W}",
            f"straddle_mom_{W}",
            f"iv_mom_{W}",
            f"iv_skew_mom_{W}",
            f"pcr_oi_mom_{W}",
            f"net_delta_mom_{W}",
            f"oi_flow_imb_{W}",
        ]
    feats += [
        "spot_rv_10",
        "spot_rv_15",
        "spot_rv_30",
        "or_high_dist",
        "or_low_dist",
        "pcr_oi_level",
        "iv_skew_level",
        "straddle_pct_level",
        "net_delta_level",
    ]
    return feats


def evaluate(df: pd.DataFrame) -> pd.DataFrame:
    # restrict to in-session after 09:30 and before 14:45
    t = df["time_min"].dt.time
    mask = (t >= pd.Timestamp("09:30").time()) & (t <= pd.Timestamp("14:45").time())
    d = df[mask].copy()

    rows = []
    feats = feature_list()
    for feat in feats:
        for h in HORIZONS:
            sub = d[[feat, f"fwd_ret_{h}", f"fwd_abs_{h}", f"fwd_up_{h}"]].dropna()
            if len(sub) < 500:
                continue
            # Spearman rank corr with signed return
            rho_signed, _ = spearmanr(sub[feat], sub[f"fwd_ret_{h}"])
            rho_abs, _ = spearmanr(sub[feat].abs(), sub[f"fwd_abs_{h}"])
            # Directional hit rate (for signed features)
            sign_feat = np.sign(sub[feat])
            same = (sign_feat == np.sign(sub[f"fwd_ret_{h}"]))
            hit_rate = float(same[sign_feat != 0].mean())
            # Top decile event: when |feat| is top 10%, |fwd_ret| median
            q = sub[feat].abs().quantile(0.9)
            top_mask = sub[feat].abs() >= q
            top_abs = float(sub.loc[top_mask, f"fwd_abs_{h}"].median())
            base_abs = float(sub[f"fwd_abs_{h}"].median())
            rows.append(
                dict(
                    feature=feat,
                    horizon_min=h,
                    n=len(sub),
                    rho_signed=rho_signed,
                    rho_abs=rho_abs,
                    hit_rate=hit_rate,
                    top10_fwd_abs=top_abs,
                    base_fwd_abs=base_abs,
                    top_vs_base=top_abs / base_abs if base_abs > 0 else np.nan,
                )
            )
    return pd.DataFrame(rows)


def directional_tests(df: pd.DataFrame) -> str:
    """Specific hypothesis tests: straddle up → directional? OI imbalance? etc."""
    t = df["time_min"].dt.time
    mask = (t >= pd.Timestamp("09:30").time()) & (t <= pd.Timestamp("14:45").time())
    d = df[mask].copy()
    lines = ["## Targeted hypothesis tests\n"]

    # H1: When 30-min straddle is expanding (top 25% of mom_30), forward 30-min range > baseline?
    q = d["straddle_mom_30"].quantile(0.75)
    exp = d[d["straddle_mom_30"] >= q]
    rest = d[d["straddle_mom_30"] < q]
    lines.append(
        "### H1: Straddle expanding → bigger forward move?\n"
        f"- Top-25% straddle_mom_30: median fwd_range_30 = **{exp['fwd_range_30'].median():.1f} pts**, "
        f"median fwd_abs_30 = **{exp['fwd_abs_30'].median():.1f} pts**\n"
        f"- Rest: median fwd_range_30 = **{rest['fwd_range_30'].median():.1f} pts**, "
        f"median fwd_abs_30 = **{rest['fwd_abs_30'].median():.1f} pts**\n"
    )

    # H2: Straddle contracting (bottom 25% mom_30) → smaller forward move?
    q = d["straddle_mom_30"].quantile(0.25)
    con = d[d["straddle_mom_30"] <= q]
    lines.append(
        "### H2: Straddle contracting → smaller forward move?\n"
        f"- Bot-25% straddle_mom_30: median fwd_range_30 = **{con['fwd_range_30'].median():.1f} pts**, "
        f"median fwd_abs_30 = **{con['fwd_abs_30'].median():.1f} pts**\n"
    )

    # H3: Spot+Straddle+IV all same direction (agreement signal)
    d = d.copy()
    d["agree_up"] = (
        (d["spot_mom_15"] > 0) & (d["straddle_mom_15"] > 0) & (d["iv_mom_15"] > 0)
    ).astype(int)
    d["agree_dn"] = (
        (d["spot_mom_15"] < 0) & (d["straddle_mom_15"] > 0) & (d["iv_mom_15"] > 0)
    ).astype(int)
    up = d[d["agree_up"] == 1]
    dn = d[d["agree_dn"] == 1]
    lines.append(
        "### H3: Agreement signal (spot↑ + straddle↑ + IV↑ → trend UP)\n"
        f"- Agree UP rows (n={len(up)}): median fwd_ret_30 = **{up['fwd_ret_30'].median():.1f}**, "
        f"mean fwd_ret_30 = **{up['fwd_ret_30'].mean():.1f}**, "
        f"P(fwd_ret_30>0) = **{(up['fwd_ret_30']>0).mean()*100:.1f}%**\n"
        f"- Agree DOWN rows (spot↓ + straddle↑ + IV↑) (n={len(dn)}): median fwd_ret_30 = **{dn['fwd_ret_30'].median():.1f}**, "
        f"P(fwd_ret_30<0) = **{(dn['fwd_ret_30']<0).mean()*100:.1f}%**\n"
    )

    # H4: OI imbalance regime — large PE build without spot fall → bullish continuation?
    d["pe_build_ce_not"] = (d["pe_oi_chg_30"] > d["pe_oi_chg_30"].quantile(0.75)) & (
        d["ce_oi_chg_30"] < d["ce_oi_chg_30"].quantile(0.5)
    )
    d["ce_build_pe_not"] = (d["ce_oi_chg_30"] > d["ce_oi_chg_30"].quantile(0.75)) & (
        d["pe_oi_chg_30"] < d["pe_oi_chg_30"].quantile(0.5)
    )
    pe_b = d[d["pe_build_ce_not"]]
    ce_b = d[d["ce_build_pe_not"]]
    lines.append(
        "### H4: OI asymmetry → directional?\n"
        f"- PE build + CE quiet (n={len(pe_b)}): median fwd_ret_30 = **{pe_b['fwd_ret_30'].median():.1f}**, "
        f"P(fwd_ret_30>0) = **{(pe_b['fwd_ret_30']>0).mean()*100:.1f}%**\n"
        f"- CE build + PE quiet (n={len(ce_b)}): median fwd_ret_30 = **{ce_b['fwd_ret_30'].median():.1f}**, "
        f"P(fwd_ret_30<0) = **{(ce_b['fwd_ret_30']<0).mean()*100:.1f}%**\n"
    )

    # H5: Time of day — is P(big move) higher after 2 PM?
    d["tb"] = d["time_min"].apply(time_bucket)
    big = d["fwd_abs_30"] >= 40
    lines.append("### H5: Time of day — probability of big move (|fwd_ret_30| ≥ 40 pts)\n")
    tb_stats = d.groupby("tb")["fwd_abs_30"].agg(["median", "mean", lambda s: (s >= 40).mean()]).rename(
        columns={"<lambda_0>": "p_big"}
    )
    lines.append(tb_stats.round(3).to_markdown() + "\n")

    # H6: Opening range breakout persistence
    up_brk = d[d["or_high_dist"] > 20]
    dn_brk = d[d["or_low_dist"] < -20]
    lines.append(
        "### H6: Opening-range breakout persistence (> 20 pts beyond OR)\n"
        f"- Above-OR breakout (n={len(up_brk)}): median fwd_ret_30 = **{up_brk['fwd_ret_30'].median():.1f}**, "
        f"P(fwd_ret_30>0) = **{(up_brk['fwd_ret_30']>0).mean()*100:.1f}%**\n"
        f"- Below-OR breakdown (n={len(dn_brk)}): median fwd_ret_30 = **{dn_brk['fwd_ret_30'].median():.1f}**, "
        f"P(fwd_ret_30<0) = **{(dn_brk['fwd_ret_30']<0).mean()*100:.1f}%**\n"
    )

    return "\n".join(lines)


def main():
    minute = pd.read_parquet(MIN_PATH)
    minute["date"] = pd.to_datetime(minute["date"])
    print(f"Building features on {len(minute):,} minute rows...", flush=True)
    feats = build_features(minute)

    res = evaluate(feats)
    res.sort_values("rho_signed", key=lambda s: s.abs(), ascending=False).to_csv(
        os.path.join(OUT_DIR, "predictor_scan.csv"), index=False
    )

    report = ["# Predictor discovery\n"]
    report.append(f"- Rows evaluated (per-horizon after dropna): see `n` column")
    report.append(f"- Horizons: {HORIZONS} min\n")

    report.append("## Top 20 features by |rho_signed| (each horizon)\n")
    for h in HORIZONS:
        sub = res[res["horizon_min"] == h].copy()
        sub["abs_rho"] = sub["rho_signed"].abs()
        sub = sub.sort_values("abs_rho", ascending=False).head(20)
        report.append(f"\n### Horizon = {h} min\n")
        cols = ["feature", "n", "rho_signed", "rho_abs", "hit_rate", "top_vs_base"]
        view = sub[cols].copy()
        for c in ("rho_signed", "rho_abs", "hit_rate", "top_vs_base"):
            view[c] = view[c].round(3)
        report.append(view.to_markdown(index=False) + "\n")

    report.append("\n## Top 10 features by |rho_abs| (volatility prediction, horizon=30)\n")
    sub = res[res["horizon_min"] == 30].copy()
    sub["abs_rho_abs"] = sub["rho_abs"].abs()
    sub = sub.sort_values("abs_rho_abs", ascending=False).head(10)
    view = sub[["feature", "n", "rho_abs", "rho_signed", "top_vs_base"]].round(3)
    report.append(view.to_markdown(index=False) + "\n")

    report.append(directional_tests(feats))

    with open(os.path.join(OUT_DIR, "03_predictors.md"), "w") as f:
        f.write("\n".join(report))
    print("wrote 03_predictors.md, predictor_scan.csv")


if __name__ == "__main__":
    main()
