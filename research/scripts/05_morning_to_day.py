"""
Phase D tail — Morning → full-day forecasting.

The goal: by ~10:30 AM, can we predict whether the full day will be TREND, FLAT,
CHOPPY, or REVERSAL, so we can pick short-strangle vs debit-spread vs straddle?

For each day, compute morning features as of 10:30 AM:
  m_range      : 09:15–10:30 range
  m_net        : spot(10:30) - spot(09:15)
  m_eff        : m_net / m_range
  m_atr_straddle_pct   : atm straddle % of spot at 10:30
  m_atr_straddle_pct_open : at 09:15
  m_straddle_chg_pct   : pct change in straddle 09:15→10:30
  m_iv_open, m_iv_1030 : iv levels
  m_iv_chg     : iv change
  m_pcr_oi_1030, m_pcr_oi_open, m_pcr_chg
  m_oi_imb_1030 : (PE_oi_chg - CE_oi_chg) from open
  m_or_break_up: spot(10:30) > open-range-high?
  m_or_break_dn: spot(10:30) < open-range-low?

And day outcomes:
  day_abs_net  : |close - open|
  day_range
  day_eff
  regime_label : from Phase C

Then compute conditional P(TREND) given morning-feature bins.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH = os.path.join(OUT_DIR, "daily_1min.parquet")
LAB_PATH = os.path.join(OUT_DIR, "regime_labels.parquet")


def morning_features(day_min: pd.DataFrame) -> dict | None:
    d = day_min.sort_values("time_min").copy()
    d["time"] = d["time_min"].dt.time
    ses = d[(d["time"] >= pd.Timestamp("09:15").time()) & (d["time"] <= pd.Timestamp("15:15").time())]
    if ses.empty:
        return None
    mo = ses[ses["time"] <= pd.Timestamp("10:30").time()]
    if len(mo) < 30:
        return None
    or15 = ses[ses["time"] <= pd.Timestamp("09:30").time()]
    if or15.empty:
        return None

    open_px = float(ses["spot"].iloc[0])
    close_px = float(ses["spot"].iloc[-1])
    high = float(ses["spot"].max())
    low = float(ses["spot"].min())

    or_hi = float(or15["spot"].max())
    or_lo = float(or15["spot"].min())

    spot_1030 = float(mo["spot"].iloc[-1])
    m_range = float(mo["spot"].max() - mo["spot"].min())
    m_net = spot_1030 - open_px
    m_eff = m_net / m_range if m_range > 0 else 0.0

    # Straddle / IV
    str_open = float(ses["atm_straddle_pct_spot"].iloc[0])
    str_1030 = float(mo["atm_straddle_pct_spot"].iloc[-1])
    m_str_chg_pct = (str_1030 - str_open) / str_open * 100.0 if str_open > 0 else np.nan

    iv_open = float(ses["atm_iv_avg"].iloc[0])
    iv_1030 = float(mo["atm_iv_avg"].iloc[-1])
    m_iv_chg = iv_1030 - iv_open

    pcr_open = float(ses["pcr_oi"].iloc[0]) if ses["pcr_oi"].notna().any() else np.nan
    pcr_1030 = float(mo["pcr_oi"].iloc[-1]) if mo["pcr_oi"].notna().any() else np.nan
    pcr_chg = pcr_1030 - pcr_open

    # OI flow from open to 10:30
    ce_oi_1030 = float(mo["total_ce_oi"].iloc[-1])
    ce_oi_open = float(ses["total_ce_oi"].iloc[0])
    pe_oi_1030 = float(mo["total_pe_oi"].iloc[-1])
    pe_oi_open = float(ses["total_pe_oi"].iloc[0])
    ce_oi_d = ce_oi_1030 - ce_oi_open
    pe_oi_d = pe_oi_1030 - pe_oi_open
    denom = abs(ce_oi_d) + abs(pe_oi_d)
    oi_imb = (pe_oi_d - ce_oi_d) / denom if denom > 0 else 0.0

    day_net = close_px - open_px
    day_range = high - low
    day_eff = day_net / day_range if day_range > 0 else 0.0

    return dict(
        date=day_min["date"].iloc[0],
        dte=int(day_min["dte"].iloc[0]),
        open=open_px,
        close=close_px,
        spot_1030=spot_1030,
        or_hi=or_hi,
        or_lo=or_lo,
        m_range=m_range,
        m_net=m_net,
        m_eff=m_eff,
        m_or_break_up=int(spot_1030 > or_hi),
        m_or_break_dn=int(spot_1030 < or_lo),
        str_open=str_open,
        str_1030=str_1030,
        m_str_chg_pct=m_str_chg_pct,
        iv_open=iv_open,
        iv_1030=iv_1030,
        m_iv_chg=m_iv_chg,
        pcr_open=pcr_open,
        pcr_1030=pcr_1030,
        pcr_chg=pcr_chg,
        oi_imb=oi_imb,
        day_net=day_net,
        day_abs_net=abs(day_net),
        day_range=day_range,
        day_eff=day_eff,
        ce_oi_d=ce_oi_d,
        pe_oi_d=pe_oi_d,
    )


def main():
    minute = pd.read_parquet(MIN_PATH)
    minute["date"] = pd.to_datetime(minute["date"])
    labels = pd.read_parquet(LAB_PATH)[["date", "label"]]
    labels["date"] = pd.to_datetime(labels["date"])

    rows = []
    for date, g in minute.groupby("date"):
        r = morning_features(g)
        if r:
            rows.append(r)
    df = pd.DataFrame(rows).merge(labels, on="date", how="left")

    df.to_parquet(os.path.join(OUT_DIR, "morning_panel.parquet"), index=False)

    rep = ["# Morning → Full-Day Forecast\n"]
    rep.append(f"- Days: **{len(df)}**\n")

    # Regime distribution
    rep.append("## Regime distribution (from Phase C auto-labels)\n")
    rep.append(df["label"].value_counts().to_frame("n").to_markdown() + "\n")

    # Question 1: Does morning range predict day range?
    rep.append("\n## Q1: Does morning range (09:15–10:30) predict day range?\n")
    rep.append(f"- Pearson(m_range, day_range) = **{df['m_range'].corr(df['day_range']):.2f}**")
    rep.append(f"- Pearson(m_range, day_abs_net) = **{df['m_range'].corr(df['day_abs_net']):.2f}**\n")
    # By quintile
    df["m_range_q"] = pd.qcut(df["m_range"], 5, labels=[f"Q{i+1}" for i in range(5)])
    by_q = df.groupby("m_range_q", observed=True).agg(
        n=("date", "size"),
        med_day_range=("day_range", "median"),
        med_day_abs_net=("day_abs_net", "median"),
        p_trend=("label", lambda s: s.str.startswith("TREND").mean()),
        p_flat=("label", lambda s: (s == "FLAT").mean()),
        p_choppy=("label", lambda s: (s == "CHOPPY").mean()),
        p_reversal=("label", lambda s: s.str.startswith("REVERSAL").mean()),
    ).round(2)
    rep.append(by_q.to_markdown() + "\n")

    # Q2: Does morning net predict day net direction?
    rep.append("\n## Q2: Does morning net (at 10:30) predict day close direction?\n")
    df["m_sign"] = np.sign(df["m_net"])
    df["day_sign"] = np.sign(df["day_net"])
    match = (df["m_sign"] == df["day_sign"]).mean()
    rep.append(f"- Same-sign prob: **{match*100:.1f}%** (n={len(df)})\n")
    # Strong morning move
    strong = df[df["m_net"].abs() >= 40]
    strong_match = (strong["m_sign"] == strong["day_sign"]).mean()
    rep.append(f"- When |m_net| ≥ 40 pts (n={len(strong)}): same-sign prob = **{strong_match*100:.1f}%**")
    strong2 = df[df["m_net"].abs() >= 80]
    rep.append(
        f"- When |m_net| ≥ 80 pts (n={len(strong2)}): same-sign prob = **"
        f"{(strong2['m_sign'] == strong2['day_sign']).mean()*100:.1f}%**\n"
    )

    # Q3: OR break at 10:30
    rep.append("\n## Q3: Opening-range break-out by 10:30 → day-end?\n")
    up_brk = df[df["m_or_break_up"] == 1]
    dn_brk = df[df["m_or_break_dn"] == 1]
    rep.append(
        f"- Broken above OR at 10:30 (n={len(up_brk)}): "
        f"median day_net = **{up_brk['day_net'].median():.1f}**, "
        f"P(day_net>0) = **{(up_brk['day_net']>0).mean()*100:.1f}%**"
    )
    rep.append(
        f"- Broken below OR at 10:30 (n={len(dn_brk)}): "
        f"median day_net = **{dn_brk['day_net'].median():.1f}**, "
        f"P(day_net<0) = **{(dn_brk['day_net']<0).mean()*100:.1f}%**"
    )
    inside = df[(df["m_or_break_up"] == 0) & (df["m_or_break_dn"] == 0)]
    rep.append(
        f"- Still inside OR (n={len(inside)}): median |day_net| = **{inside['day_abs_net'].median():.1f}**, "
        f"P(FLAT) = **{(inside['label']=='FLAT').mean()*100:.1f}%**, "
        f"P(CHOPPY) = **{(inside['label']=='CHOPPY').mean()*100:.1f}%**\n"
    )

    # Q4: Straddle trajectory predicting day regime
    rep.append("\n## Q4: Straddle % change 09:15→10:30 → day regime\n")
    df["str_chg_bin"] = pd.qcut(df["m_str_chg_pct"], 4, labels=["Contract+","Contract-","Expand-","Expand+"])
    reg = df.groupby("str_chg_bin", observed=True).agg(
        n=("date", "size"),
        med_day_range=("day_range", "median"),
        med_day_abs_net=("day_abs_net", "median"),
        p_trend=("label", lambda s: s.str.startswith("TREND").mean()),
        p_flat=("label", lambda s: (s == "FLAT").mean()),
        p_choppy=("label", lambda s: (s == "CHOPPY").mean()),
    ).round(2)
    rep.append(reg.to_markdown() + "\n")

    # Q5: By DTE
    rep.append("\n## Q5: Day range by DTE\n")
    by_dte = df.groupby("dte").agg(
        n=("date", "size"),
        med_day_range=("day_range", "median"),
        med_open_straddle_pct=("str_open", "median"),
        med_abs_net=("day_abs_net", "median"),
        p_trend=("label", lambda s: s.str.startswith("TREND").mean()),
        p_flat=("label", lambda s: (s == "FLAT").mean()),
    ).round(2)
    rep.append(by_dte.to_markdown() + "\n")

    # Q6: High-vol morning predicts reversal?
    rep.append("\n## Q6: Big morning move — does the afternoon reverse or extend?\n")
    big_up = df[df["m_net"] >= 80]
    big_dn = df[df["m_net"] <= -80]
    if len(big_up):
        aft_ret = big_up["day_net"] - big_up["m_net"]  # close - spot_1030
        rep.append(
            f"- Morning UP ≥80pts (n={len(big_up)}): "
            f"median afternoon ret = **{aft_ret.median():.1f}**, "
            f"P(aft_ret<0) = **{(aft_ret<0).mean()*100:.1f}%**"
        )
    if len(big_dn):
        aft_ret = big_dn["day_net"] - big_dn["m_net"]
        rep.append(
            f"- Morning DOWN ≤−80pts (n={len(big_dn)}): "
            f"median afternoon ret = **{aft_ret.median():.1f}**, "
            f"P(aft_ret>0) = **{(aft_ret>0).mean()*100:.1f}%**"
        )

    # Q7: OI imbalance at 10:30
    rep.append("\n\n## Q7: OI imbalance at 10:30 → day direction\n")
    df["oi_bin"] = pd.qcut(df["oi_imb"], 4, labels=["CE_heavy", "CE_tilt", "PE_tilt", "PE_heavy"])
    oi_tbl = df.groupby("oi_bin", observed=True).agg(
        n=("date", "size"),
        med_day_net=("day_net", "median"),
        p_up=("day_net", lambda s: (s > 0).mean()),
        p_trend=("label", lambda s: s.str.startswith("TREND").mean()),
    ).round(2)
    rep.append(oi_tbl.to_markdown() + "\n")

    # Q8: Combined signal — morning trend + OR break
    rep.append("\n## Q8: Combined — morning trend (m_eff) + OR break direction\n")
    strong_up = df[(df["m_or_break_up"] == 1) & (df["m_eff"] >= 0.5)]
    strong_dn = df[(df["m_or_break_dn"] == 1) & (df["m_eff"] <= -0.5)]
    inside_flat = df[(df["m_or_break_up"] == 0) & (df["m_or_break_dn"] == 0) & (df["m_range"] < df["m_range"].quantile(0.4))]
    rep.append(
        f"- Strong UP setup (OR break UP + m_eff ≥ 0.5) (n={len(strong_up)}): "
        f"median day_net = **{strong_up['day_net'].median():.1f}**, "
        f"P(day_net>0) = **{(strong_up['day_net']>0).mean()*100:.1f}%**, "
        f"P(TREND_UP) = **{(strong_up['label']=='TREND_UP').mean()*100:.1f}%**"
    )
    rep.append(
        f"- Strong DOWN setup (OR break DN + m_eff ≤ -0.5) (n={len(strong_dn)}): "
        f"median day_net = **{strong_dn['day_net'].median():.1f}**, "
        f"P(day_net<0) = **{(strong_dn['day_net']<0).mean()*100:.1f}%**, "
        f"P(TREND_DOWN) = **{(strong_dn['label']=='TREND_DOWN').mean()*100:.1f}%**"
    )
    rep.append(
        f"- Inside-range narrow setup (n={len(inside_flat)}): "
        f"median |day_net| = **{inside_flat['day_abs_net'].median():.1f}**, "
        f"P(FLAT+CHOPPY) = **{((inside_flat['label']=='FLAT')|(inside_flat['label']=='CHOPPY')).mean()*100:.1f}%**"
    )

    # Q9: Afternoon late move (after 14:00)
    rep.append("\n\n## Q9: Late-afternoon move size (14:00 → close)\n")
    lines_full = []
    for date, g in minute.groupby("date"):
        g = g.sort_values("time_min")
        g["time"] = g["time_min"].dt.time
        ses = g[(g["time"] >= pd.Timestamp("09:15").time()) & (g["time"] <= pd.Timestamp("15:15").time())]
        if ses.empty:
            continue
        aft = ses[ses["time"] >= pd.Timestamp("14:00").time()]
        if aft.empty:
            continue
        open_px = float(ses["spot"].iloc[0])
        close_px = float(ses["spot"].iloc[-1])
        spot_1400 = float(aft["spot"].iloc[0])
        aft_net = close_px - spot_1400
        aft_range = float(aft["spot"].max() - aft["spot"].min())
        lines_full.append(dict(
            date=date, dte=int(g["dte"].iloc[0]),
            aft_net=aft_net, aft_range=aft_range, aft_abs=abs(aft_net),
            morning_abs=abs(spot_1400 - open_px),
        ))
    aft_df = pd.DataFrame(lines_full)
    rep.append(f"- Days: {len(aft_df)}")
    rep.append(f"- Median late-aft range (14:00→close): **{aft_df['aft_range'].median():.1f} pts**")
    rep.append(f"- P(|aft_net| ≥ 50 pts): **{(aft_df['aft_abs']>=50).mean()*100:.1f}%**")
    # By morning move size: does quiet morning predict wild afternoon?
    aft_df["m_abs_bin"] = pd.qcut(aft_df["morning_abs"], 4, labels=["Q1_quiet","Q2","Q3","Q4_wild"])
    rep.append("\nBy morning |move|:\n")
    aft_tbl = aft_df.groupby("m_abs_bin", observed=True).agg(
        n=("date","size"),
        med_aft_range=("aft_range","median"),
        med_aft_abs=("aft_abs","median"),
        p_aft_big=("aft_abs", lambda s: (s>=50).mean()),
    ).round(2)
    rep.append(aft_tbl.to_markdown() + "\n")

    with open(os.path.join(OUT_DIR, "04_morning_to_day.md"), "w") as f:
        f.write("\n".join(rep))
    print("wrote 04_morning_to_day.md")


if __name__ == "__main__":
    main()
