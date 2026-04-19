"""
Flag Engine — post-10:30 monitoring.

Given the parsed minute panel, the model's prediction at 10:30, and a "current"
timestamp T (>=10:30), compute a set of flags showing whether the market action
since 10:30 is *confirming* or *contradicting* the original prediction.

Each flag returns:
    name        -> short human label
    status      -> "green" | "yellow" | "red"
    value       -> numeric reading at time T
    delta       -> change since 10:30
    expected    -> direction the prediction needs (text)
    note        -> one-line explanation
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# How far adverse spot must travel for STOP exit (matches production engine).
STOP_PTS = 75.0


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _row_at_or_before(df: pd.DataFrame, ts: pd.Timestamp) -> pd.Series | None:
    sub = df[df["time_min"] <= ts]
    if sub.empty:
        return None
    return sub.iloc[-1]


def _slope(series: pd.Series) -> float:
    s = series.dropna().values.astype(float)
    if len(s) < 3:
        return 0.0
    xs = np.arange(len(s))
    return float(np.polyfit(xs, s, 1)[0])


def _flag(name: str, status: str, value: float, delta: float,
          expected: str, note: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "value": round(float(value), 4) if value is not None else None,
        "delta": round(float(delta), 4) if delta is not None else None,
        "expected": expected,
        "note": note,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Individual flag computations
# ─────────────────────────────────────────────────────────────────────────────

def _flag_adverse_move(signal: str, entry_spot: float, current_spot: float) -> dict:
    if signal == "UP":
        adv = entry_spot - current_spot       # bad if spot drops
    elif signal == "DOWN":
        adv = current_spot - entry_spot       # bad if spot rises
    else:  # RANGE
        adv = abs(current_spot - entry_spot)  # bad either way

    pct = adv / STOP_PTS
    if pct >= 1.0:
        status = "red"
        note = f"Stop hit. Adverse move {adv:.0f} pts ≥ {STOP_PTS:.0f} threshold."
    elif pct >= 0.6:
        status = "red"
        note = f"Approaching stop. Adverse {adv:.0f} pts ({pct*100:.0f}% of {STOP_PTS:.0f})."
    elif pct >= 0.3:
        status = "yellow"
        note = f"Mild drawdown. Adverse {adv:.0f} pts ({pct*100:.0f}% of stop)."
    else:
        status = "green"
        note = f"Position safe. Adverse {adv:.0f} pts ({pct*100:.0f}% of stop)."
    return _flag("Adverse Spot Move", status, adv, adv,
                 expected=f"≤ {STOP_PTS:.0f} pts adverse", note=note)


def _flag_pcr_drift(signal: str, pcr_at_1030: float, pcr_now: float) -> dict:
    """
    PCR rising = put writers more aggressive vs calls = bullish bias.
    UP wants PCR rising; DOWN wants PCR falling; RANGE wants stable PCR.
    """
    if pd.isna(pcr_at_1030) or pd.isna(pcr_now):
        return _flag("PCR Drift", "yellow", 0, 0, expected="depends",
                     note="PCR data unavailable.")
    delta = pcr_now - pcr_at_1030
    if signal == "UP":
        expected = "rising"
        if delta >= 0.02:
            status, note = "green", f"PCR rising as expected ({delta:+.3f})."
        elif delta <= -0.05:
            status, note = "red", f"PCR sharply falling ({delta:+.3f}) — bears taking over."
        elif delta <= -0.02:
            status, note = "yellow", f"PCR drifting against UP ({delta:+.3f})."
        else:
            status, note = "green", f"PCR stable ({delta:+.3f})."
    elif signal == "DOWN":
        expected = "falling"
        if delta <= -0.02:
            status, note = "green", f"PCR falling as expected ({delta:+.3f})."
        elif delta >= 0.05:
            status, note = "red", f"PCR sharply rising ({delta:+.3f}) — bulls taking over."
        elif delta >= 0.02:
            status, note = "yellow", f"PCR drifting against DOWN ({delta:+.3f})."
        else:
            status, note = "green", f"PCR stable ({delta:+.3f})."
    else:  # RANGE
        expected = "stable"
        if abs(delta) <= 0.03:
            status, note = "green", f"PCR stable ({delta:+.3f})."
        elif abs(delta) <= 0.06:
            status, note = "yellow", f"PCR drifting ({delta:+.3f}) — directional pressure building."
        else:
            status, note = "red", f"PCR moving sharply ({delta:+.3f}) — RANGE thesis breaking."
    return _flag("PCR-OI Drift", status, pcr_now, delta, expected=expected, note=note)


def _flag_oi_imbalance(signal: str, ce_oi_chg: float, pe_oi_chg: float) -> dict:
    """
    PE OI growing > CE OI growing = put writers active = bullish.
    Recompute net OI imbalance vs the morning baseline.
    """
    denom = abs(ce_oi_chg) + abs(pe_oi_chg)
    imb = (pe_oi_chg - ce_oi_chg) / denom if denom > 0 else 0.0

    if signal == "UP":
        expected = "PE OI > CE OI build"
        if imb >= 0.2:
            status, note = "green", f"Put writers active (imb={imb:+.2f})."
        elif imb <= -0.2:
            status, note = "red", f"Call writers dominant (imb={imb:+.2f}) — bearish."
        elif imb < 0:
            status, note = "yellow", f"OI imbalance turning negative ({imb:+.2f})."
        else:
            status, note = "green", f"OI imbalance neutral-positive ({imb:+.2f})."
    elif signal == "DOWN":
        expected = "CE OI > PE OI build"
        if imb <= -0.2:
            status, note = "green", f"Call writers active (imb={imb:+.2f})."
        elif imb >= 0.2:
            status, note = "red", f"Put writers dominant (imb={imb:+.2f}) — bullish."
        elif imb > 0:
            status, note = "yellow", f"OI imbalance turning positive ({imb:+.2f})."
        else:
            status, note = "green", f"OI imbalance neutral-negative ({imb:+.2f})."
    else:  # RANGE
        expected = "balanced"
        if abs(imb) <= 0.25:
            status, note = "green", f"OI balanced ({imb:+.2f})."
        elif abs(imb) <= 0.5:
            status, note = "yellow", f"OI imbalance growing ({imb:+.2f})."
        else:
            status, note = "red", f"Strong OI bias ({imb:+.2f}) — directional move likely."
    return _flag("OI Imbalance (CE vs PE)", status, imb, imb,
                 expected=expected, note=note)


def _flag_iv_trend(signal: str, iv_at_1030: float, iv_now: float) -> dict:
    """
    IV rising while in a sell-premium trade = bad.
    UP/DOWN/RANGE all want IV stable or falling.
    """
    if pd.isna(iv_at_1030) or pd.isna(iv_now):
        return _flag("IV Trend", "yellow", 0, 0, expected="stable/falling",
                     note="IV data unavailable.")
    delta = iv_now - iv_at_1030
    pct = delta / iv_at_1030 * 100 if iv_at_1030 > 0 else 0
    expected = "stable or falling (we're short premium)"
    if pct <= -0.5:
        status, note = "green", f"IV crushing as expected ({pct:+.1f}%)."
    elif pct <= 0.5:
        status, note = "green", f"IV stable ({pct:+.1f}%)."
    elif pct <= 2.0:
        status, note = "yellow", f"IV expanding ({pct:+.1f}%) — premium working against us."
    else:
        status, note = "red", f"IV spiking ({pct:+.1f}%) — short premium under stress."
    return _flag("IV Trend", status, iv_now, delta, expected=expected, note=note)


def _flag_straddle(signal: str, str_at_1030: float, str_now: float) -> dict:
    """
    Straddle % of spot rising = either spot moved a lot OR IV expanded.
    For sellers (UP/DOWN/RANGE all sell premium), we want straddle to compress.
    """
    if pd.isna(str_at_1030) or str_at_1030 == 0:
        return _flag("Straddle Compression", "yellow", 0, 0, expected="compressing",
                     note="Straddle data unavailable.")
    delta = str_now - str_at_1030
    pct = delta / str_at_1030 * 100
    expected = "compressing (theta works for us)"
    if pct <= -2:
        status, note = "green", f"Straddle compressing ({pct:+.1f}%) — theta in our favor."
    elif pct <= 1:
        status, note = "green", f"Straddle stable ({pct:+.1f}%)."
    elif pct <= 4:
        status, note = "yellow", f"Straddle expanding ({pct:+.1f}%) — vol pickup."
    else:
        status, note = "red", f"Straddle blow-out ({pct:+.1f}%) — strong directional move."
    return _flag("Straddle Compression", status, str_now, delta,
                 expected=expected, note=note)


def _flag_chop(signal: str, ses_so_far: pd.DataFrame) -> dict:
    """
    Chop = number of times spot reverses direction. High chop hurts directional
    trades, helps RANGE.
    """
    spot = ses_so_far["spot"].values
    if len(spot) < 5:
        return _flag("Chop Score", "yellow", 0, 0, expected="—",
                     note="Not enough data.")
    diffs = np.diff(spot)
    sign  = np.sign(diffs)
    sign[sign == 0] = 1
    flips = int(((sign[1:] * sign[:-1]) < 0).sum())
    bars  = max(len(spot) - 1, 1)
    chop  = flips / bars

    if signal in ("UP", "DOWN"):
        expected = "low chop (clean trend)"
        if chop <= 0.25:
            status, note = "green", f"Clean trend ({chop:.2f} flips/bar)."
        elif chop <= 0.4:
            status, note = "yellow", f"Some chop ({chop:.2f} flips/bar)."
        else:
            status, note = "red", f"Choppy action ({chop:.2f} flips/bar) — directional thesis weak."
    else:  # RANGE
        expected = "high chop"
        if chop >= 0.4:
            status, note = "green", f"Choppy as expected ({chop:.2f} flips/bar)."
        elif chop >= 0.25:
            status, note = "yellow", f"Mid chop ({chop:.2f} flips/bar)."
        else:
            status, note = "red", f"Trending ({chop:.2f} flips/bar) — RANGE thesis breaking."
    return _flag("Chop Score", status, chop, chop, expected=expected, note=note)


def _flag_net_delta(signal: str, nd_at_1030: float, nd_now: float) -> dict:
    """
    Net delta of full chain. Rising = bullish positioning.
    """
    delta = (nd_now - nd_at_1030) / 1e6
    if signal == "UP":
        expected = "rising"
        if delta >= 0.05:
            status, note = "green", f"Net delta rising ({delta:+.2f}M) — bullish flow."
        elif delta <= -0.1:
            status, note = "red", f"Net delta falling sharply ({delta:+.2f}M)."
        elif delta < 0:
            status, note = "yellow", f"Net delta drifting negative ({delta:+.2f}M)."
        else:
            status, note = "green", f"Net delta stable-positive ({delta:+.2f}M)."
    elif signal == "DOWN":
        expected = "falling"
        if delta <= -0.05:
            status, note = "green", f"Net delta falling ({delta:+.2f}M) — bearish flow."
        elif delta >= 0.1:
            status, note = "red", f"Net delta rising sharply ({delta:+.2f}M)."
        elif delta > 0:
            status, note = "yellow", f"Net delta drifting positive ({delta:+.2f}M)."
        else:
            status, note = "green", f"Net delta stable-negative ({delta:+.2f}M)."
    else:  # RANGE
        expected = "stable"
        if abs(delta) <= 0.05:
            status, note = "green", f"Net delta stable ({delta:+.2f}M)."
        elif abs(delta) <= 0.15:
            status, note = "yellow", f"Net delta drifting ({delta:+.2f}M)."
        else:
            status, note = "red", f"Strong delta flow ({delta:+.2f}M) — directional move."
    return _flag("Net Delta Flow", status, nd_now / 1e6, delta,
                 expected=expected, note=note)


def _flag_hi_lo(signal: str, ses_so_far: pd.DataFrame) -> dict:
    """
    New highs vs new lows since session open. Strong imbalance = trend.
    """
    spot = ses_so_far["spot"].values
    if len(spot) < 5:
        return _flag("New Hi/Lo Imbalance", "yellow", 0, 0, expected="—",
                     note="Not enough data.")
    new_h = new_l = 0
    cur_hi = cur_lo = spot[0]
    for v in spot[1:]:
        if v > cur_hi:
            new_h += 1; cur_hi = v
        elif v < cur_lo:
            new_l += 1; cur_lo = v
    total = max(new_h + new_l, 1)
    imb = (new_h - new_l) / total

    if signal == "UP":
        expected = "more new highs"
        if imb >= 0.3:
            status, note = "green", f"Highs dominate ({new_h} vs {new_l} lows)."
        elif imb <= -0.3:
            status, note = "red", f"Lows dominate ({new_l} lows vs {new_h} highs)."
        else:
            status, note = "yellow", f"Balanced ({new_h} highs / {new_l} lows)."
    elif signal == "DOWN":
        expected = "more new lows"
        if imb <= -0.3:
            status, note = "green", f"Lows dominate ({new_l} lows vs {new_h} highs)."
        elif imb >= 0.3:
            status, note = "red", f"Highs dominate ({new_h} vs {new_l} lows)."
        else:
            status, note = "yellow", f"Balanced ({new_h} highs / {new_l} lows)."
    else:  # RANGE
        expected = "balanced"
        if abs(imb) <= 0.3:
            status, note = "green", f"Balanced hi/lo ({new_h} highs / {new_l} lows)."
        elif abs(imb) <= 0.6:
            status, note = "yellow", f"Mild bias ({new_h} highs / {new_l} lows)."
        else:
            status, note = "red", f"Strong bias ({new_h} highs / {new_l} lows) — RANGE breaking."
    return _flag("New Hi/Lo Imbalance", status, imb, imb,
                 expected=expected, note=note)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def compute_flags(minute_df: pd.DataFrame, ts_now: pd.Timestamp,
                  ts_1030: pd.Timestamp, signal: str,
                  entry_spot: float) -> list[dict]:
    """
    Build the full flag set at time `ts_now` for a position opened at `ts_1030`
    with original prediction `signal`.
    """
    df = minute_df.sort_values("time_min").reset_index(drop=True)

    row_now  = _row_at_or_before(df, ts_now)
    row_1030 = _row_at_or_before(df, ts_1030)
    row_open = df.iloc[0]
    if row_now is None or row_1030 is None:
        return []

    # full-session slice from open to now (for chop / hi-lo)
    ses_so_far = df[df["time_min"] <= ts_now]

    # OI changes since session open (consistent w/ training feature `ce_oi_d`)
    ce_oi_d = float(row_now["total_ce_oi"] - row_open["total_ce_oi"])
    pe_oi_d = float(row_now["total_pe_oi"] - row_open["total_pe_oi"])

    flags = [
        _flag_adverse_move(signal, entry_spot, float(row_now["spot"])),
        _flag_pcr_drift(signal, float(row_1030.get("pcr_oi", np.nan)),
                        float(row_now.get("pcr_oi", np.nan))),
        _flag_oi_imbalance(signal, ce_oi_d, pe_oi_d),
        _flag_iv_trend(signal, float(row_1030["atm_iv_avg"]),
                       float(row_now["atm_iv_avg"])),
        _flag_straddle(signal, float(row_1030["atm_straddle_pct_spot"]),
                       float(row_now["atm_straddle_pct_spot"])),
        _flag_chop(signal, ses_so_far),
        _flag_net_delta(signal, float(row_1030["net_delta"]),
                        float(row_now["net_delta"])),
        _flag_hi_lo(signal, ses_so_far),
    ]
    return flags


def summary_score(flags: list[dict]) -> dict:
    """Return aggregate health: counts + overall status."""
    g = sum(1 for f in flags if f["status"] == "green")
    y = sum(1 for f in flags if f["status"] == "yellow")
    r = sum(1 for f in flags if f["status"] == "red")
    if r >= 3:
        overall = "red"
    elif r >= 1 or y >= 4:
        overall = "yellow"
    else:
        overall = "green"
    return {"green": g, "yellow": y, "red": r, "overall": overall}
