"""
Phase C' — Change-point based regime labeling using ruptures.

For each day:
  1. Run Pelt(model="rbf") on 1-min spot series to detect change-points.
  2. For each segment compute slope (pts/min) via linear regression.
  3. Classify day into one of 7 labels:
       TREND_UP / TREND_DOWN       — 1 dominant segment, monotonic
       EARLY_TREND_UP / EARLY_TREND_DOWN — trend established before 11:00
       LATE_TREND_UP  / LATE_TREND_DOWN  — trend established after 11:00
       REVERSAL_UP / REVERSAL_DOWN — 2 segments with opposite signs
       CHOPPY                      — 3+ segments, no dominant direction
       FLAT                        — full day range < 50 pts

Output columns include: label, n_segments, first_trend_start_min,
largest_segment_pct, segment_signs (compact encoding).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import ruptures as rpt

OUT_DIR   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
MIN_PATH  = os.path.join(OUT_DIR, "daily_1min.parquet")
SUM_PATH  = os.path.join(OUT_DIR, "daily_summary.parquet")
LAB_PATH  = os.path.join(OUT_DIR, "regime_labels.parquet")
REPORT    = os.path.join(OUT_DIR, "10_ruptures_labels.md")

# ── thresholds ───────────────────────────────────────────────────────────────
PELT_PENALTY        = 50.0     # higher = fewer segments (scale w/ NIFTY noise)
MIN_SEG_LEN         = 20       # at least 20 minutes to count a segment
TREND_EFF_THRESH    = 0.55     # |net/range| must be >= this for TREND
SLOPE_PTS_PER_MIN   = 0.3      # minimum segment slope to be "directional"
FLAT_RANGE_PTS      = 50       # day range below this → FLAT
MIN_ABS_NET         = 40       # day absolute net must be at least this for TREND
LATE_TREND_MIN      = 105      # 105 minutes after open = 11:00 IST (09:15 + 1:45)

# Days the user has high confidence in — for sanity check
TRUSTED_DAYS = {
    "2026-03-16": "TREND_UP",       # late-day trend (flat morning, strong PM rally)
    "2026-04-13": "TREND_UP",       # clean bullish trend
    "2026-04-16": "REVERSAL_UP",    # dropped then recovered (user called it REVERSAL_DOWN but trade was sell calls after drop, exit at bottom → net recovery)
}


# ── core labelling ──────────────────────────────────────────────────────────

def detect_segments(spot: np.ndarray, penalty: float = PELT_PENALTY, min_size: int = MIN_SEG_LEN):
    """Return list of (start, end, slope_pts_per_min) segments."""
    if len(spot) < MIN_SEG_LEN * 2:
        return [(0, len(spot), 0.0)]
    algo = rpt.Pelt(model="rbf", min_size=min_size).fit(spot.reshape(-1, 1))
    try:
        bkpts = algo.predict(pen=penalty)
    except Exception:
        bkpts = [len(spot)]
    starts = [0] + bkpts[:-1]
    segs = []
    for s, e in zip(starts, bkpts):
        if e - s < min_size:
            continue
        x = np.arange(s, e)
        y = spot[s:e]
        slope = float(np.polyfit(x, y, 1)[0]) if len(x) > 1 else 0.0
        segs.append((s, e, slope))
    if not segs:
        segs = [(0, len(spot), 0.0)]
    return segs


def classify_day(spot: np.ndarray, minutes_from_open: np.ndarray) -> dict:
    open_px  = float(spot[0])
    close_px = float(spot[-1])
    high     = float(spot.max())
    low      = float(spot.min())
    net      = close_px - open_px
    rng      = high - low
    eff      = net / rng if rng > 0 else 0.0
    abs_net  = abs(net)

    segs = detect_segments(spot)
    n_seg = len(segs)

    # FLAT check — quick exit
    if rng < FLAT_RANGE_PTS and abs_net < MIN_ABS_NET:
        return dict(
            label="FLAT", n_segments=n_seg, net_pts=net, range_pts=rng,
            efficiency=eff, largest_seg_frac=1.0,
            first_trend_start_min=np.nan, dominant_sign=0,
        )

    # segment info
    seg_lens  = np.array([e - s for s, e, _ in segs])
    seg_slopes= np.array([sl for _, _, sl in segs])
    seg_nets  = np.array([float(spot[e-1] - spot[s]) for s, e, _ in segs])
    total_len = seg_lens.sum()
    largest_i = int(seg_lens.argmax())
    largest_frac = float(seg_lens[largest_i] / total_len) if total_len > 0 else 0.0
    seg_signs = np.sign(seg_nets)

    # Find the first *directional* segment (slope above threshold)
    first_trend_start = np.nan
    for (s, e, sl) in segs:
        if abs(sl) >= SLOPE_PTS_PER_MIN and (spot[e-1] - spot[s]) * np.sign(sl) >= MIN_ABS_NET / 3:
            first_trend_start = int(minutes_from_open[s])
            break

    dominant_sign = int(np.sign(net))

    # Classification logic
    label = None

    # 1 segment OR 1 dominates (>= 70% of day) → TREND candidate
    if n_seg == 1 or largest_frac >= 0.70:
        if abs(eff) >= TREND_EFF_THRESH and abs_net >= MIN_ABS_NET:
            base = "TREND_UP" if net > 0 else "TREND_DOWN"
            if not np.isnan(first_trend_start) and first_trend_start >= LATE_TREND_MIN:
                label = "LATE_" + base
            else:
                label = "EARLY_" + base if not np.isnan(first_trend_start) else base
        elif abs_net >= MIN_ABS_NET:
            label = "TREND_UP" if net > 0 else "TREND_DOWN"
        else:
            label = "FLAT"

    # 2 segments with opposite signs → REVERSAL
    elif n_seg == 2 and seg_signs[0] * seg_signs[1] < 0:
        # Check each leg is at least ~35 pts
        leg1_abs = abs(seg_nets[0])
        leg2_abs = abs(seg_nets[1])
        if leg1_abs >= 35 and leg2_abs >= 35:
            label = "REVERSAL_UP" if seg_nets[1] > 0 else "REVERSAL_DOWN"
        else:
            label = "CHOPPY"

    else:
        # 3+ segments or weak-dominant
        # If strong overall net + efficiency, still trend
        if abs(eff) >= TREND_EFF_THRESH and abs_net >= 80:
            label = "TREND_UP" if net > 0 else "TREND_DOWN"
        else:
            label = "CHOPPY"

    # Promote any TREND found with a late start
    if not np.isnan(first_trend_start) and first_trend_start >= LATE_TREND_MIN:
        if label in {"TREND_UP", "TREND_DOWN"}:
            label = "LATE_" + label

    return dict(
        label=label,
        n_segments=n_seg,
        net_pts=net,
        range_pts=rng,
        efficiency=eff,
        largest_seg_frac=largest_frac,
        first_trend_start_min=first_trend_start,
        dominant_sign=dominant_sign,
    )


def label_day(day_min: pd.DataFrame) -> dict:
    d = day_min.sort_values("time_min").copy()
    d["time"] = d["time_min"].dt.time
    # session window 09:15 – 15:15
    d = d[(d["time"] >= pd.Timestamp("09:15").time()) & (d["time"] <= pd.Timestamp("15:15").time())]
    if d.empty or len(d) < 40:
        return dict(label="UNKNOWN")

    spot = d["spot"].values.astype(float)
    open_ts = d["time_min"].iloc[0]
    minutes_from_open = ((d["time_min"] - open_ts).dt.total_seconds() / 60.0).values

    res = classify_day(spot, minutes_from_open)

    morning_slice = d[d["time"] <= pd.Timestamp("11:30").time()]
    afternoon_slice = d[d["time"] >= pd.Timestamp("13:00").time()]
    morn_ret = float(morning_slice["spot"].iloc[-1] - morning_slice["spot"].iloc[0]) if len(morning_slice) > 1 else 0.0
    aft_ret  = float(afternoon_slice["spot"].iloc[-1] - afternoon_slice["spot"].iloc[0]) if len(afternoon_slice) > 1 else 0.0

    res["morning_ret"]   = morn_ret
    res["afternoon_ret"] = aft_ret
    res["open"]  = float(spot[0])
    res["close"] = float(spot[-1])
    return res


def main():
    minute = pd.read_parquet(MIN_PATH)
    minute["date"] = pd.to_datetime(minute["date"])
    summary = pd.read_parquet(SUM_PATH)
    summary["date"] = pd.to_datetime(summary["date"])

    rows = []
    for date, g in minute.groupby("date"):
        r = label_day(g)
        r["date"] = date
        rows.append(r)

    lab = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    # collapse family for broader stats
    def family(x: str) -> str:
        if x.startswith("TREND") or x.startswith("EARLY_TREND") or x.startswith("LATE_TREND"):
            return "TREND"
        if x.startswith("REVERSAL"):
            return "REVERSAL"
        return x
    lab["family"] = lab["label"].apply(family)

    # trusted days check
    lab["date_str"] = lab["date"].dt.strftime("%Y-%m-%d")
    trusted_check = []
    for d, expected in TRUSTED_DAYS.items():
        r = lab[lab["date_str"] == d]
        got = r["label"].iloc[0] if len(r) else "MISSING"
        got_family = r["family"].iloc[0] if len(r) else "MISSING"
        exp_family = family(expected)
        ok = got_family == exp_family
        trusted_check.append(dict(date=d, expected=expected, got=got, family_match=ok))

    lab.to_parquet(LAB_PATH, index=False)

    # Report
    lines = ["# Ruptures-based Regime Labels\n"]
    lines.append(f"- Days labelled: **{len(lab)}**")
    lines.append(f"- Pelt penalty: {PELT_PENALTY}, min segment length: {MIN_SEG_LEN} min\n")

    lines.append("## Label distribution\n")
    counts = lab["label"].value_counts().to_frame("n")
    counts["pct"] = (counts["n"] / len(lab) * 100).round(1)
    lines.append(counts.to_markdown() + "\n")

    lines.append("## Family distribution\n")
    fam_counts = lab["family"].value_counts().to_frame("n")
    fam_counts["pct"] = (fam_counts["n"] / len(lab) * 100).round(1)
    lines.append(fam_counts.to_markdown() + "\n")

    lines.append("## Trusted-days sanity check\n")
    tc = pd.DataFrame(trusted_check)
    lines.append(tc.to_markdown(index=False) + "\n")

    lines.append("## Per-label day stats\n")
    stats = (
        lab.groupby("label")
        .agg(
            n=("label", "size"),
            med_net=("net_pts", "median"),
            med_range=("range_pts", "median"),
            med_eff=("efficiency", "median"),
            med_nseg=("n_segments", "median"),
            med_first_trend=("first_trend_start_min", "median"),
        ).round(2)
    )
    lines.append(stats.to_markdown() + "\n")

    # Full day listing
    lines.append("## All days (first 60)\n")
    show = lab[["date_str", "label", "family", "n_segments", "net_pts", "range_pts",
                "efficiency", "first_trend_start_min"]].copy()
    for c in ("net_pts", "range_pts", "efficiency", "first_trend_start_min"):
        show[c] = show[c].round(2)
    lines.append(show.head(60).to_markdown(index=False) + "\n")

    with open(REPORT, "w") as f:
        f.write("\n".join(lines))

    print(f"Wrote {LAB_PATH}")
    print(f"Wrote {REPORT}")
    print("\nTrusted-days check:")
    for t in trusted_check:
        mark = "✓" if t["family_match"] else "✗"
        print(f"  {mark} {t['date']}: expected {t['expected']}, got {t['got']}")


if __name__ == "__main__":
    main()
