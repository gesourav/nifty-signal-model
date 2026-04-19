"""
Data sanity check + VWAP proxy validation across all 138 nifty_iv_data CSVs.

Outputs:
  research/outputs/08_data_sanity.md   — per-file quality report
  research/outputs/08_vwap_proxy.md    — proxy formula validation
"""

from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

# Files from this date onwards were collected at 12-sec frequency
FREQ_CUTOFF = pd.Timestamp("2026-01-22")

# Pre-cutoff files observed to have ~700 unique timestamps (data was collected
# at ~30-sec intervals, not strictly 1-min, despite being labelled "1-min").
# Post-cutoff 12-sec files: typical observed count is 1640-1700 (not 1875),
# indicating the collector ran at ~13-14 sec intervals on average.
EXPECTED_1MIN = 700
EXPECTED_12SEC = 1875
COMPLETENESS_THRESH_1MIN = 370       # user's stated threshold (original 1-min logic)
COMPLETENESS_THRESH_12SEC = 1600     # adjusted from observation: files below this are truly broken

# ── helpers ──────────────────────────────────────────────────────────────────

def infer_median_interval_sec(ts: pd.Series) -> float:
    """Median gap in seconds between consecutive unique timestamps."""
    ts_sorted = ts.drop_duplicates().sort_values()
    diffs = ts_sorted.diff().dt.total_seconds().dropna()
    return float(diffs.median()) if len(diffs) > 0 else np.nan


def is_volume_cumulative(vol: pd.Series) -> bool:
    """
    Heuristic: if >70% of per-row diffs are non-negative the column is
    cumulative within the day.  Works per (date, strike, type) group but we
    sample the first group for speed.
    """
    diffs = vol.diff().dropna()
    if len(diffs) == 0:
        return False
    return (diffs >= 0).mean() > 0.70


def compute_vwap_proxy(grp: pd.DataFrame, vol_is_cumulative: bool) -> pd.Series:
    """
    Cumulative VWAP from open using last_price and volume.
    Handles zero / NaN volume gracefully.
    """
    price = grp["last_price"].values.astype(float)
    vol   = grp["volume"].values.astype(float)

    if vol_is_cumulative:
        delta_vol = np.concatenate([[vol[0]], np.diff(vol)])
        delta_vol = np.where(delta_vol < 0, 0.0, delta_vol)  # ignore resets
    else:
        delta_vol = np.where(vol < 0, 0.0, vol)

    cum_pv  = np.cumsum(price * delta_vol)
    cum_vol = np.cumsum(delta_vol)

    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = np.where(cum_vol > 0, cum_pv / cum_vol, price)

    return pd.Series(vwap, index=grp.index)


# ── per-file analysis ─────────────────────────────────────────────────────────

def analyse_file(path: str) -> dict:
    date_str = os.path.basename(path)[:8]
    date     = pd.Timestamp(date_str)

    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        return {"date": date_str, "status": "READ_ERROR", "error": str(exc)}

    # ── timestamps ────────────────────────────────────────────────────────────
    if "Timestamp" not in df.columns:
        return {"date": date_str, "status": "NO_TIMESTAMP_COL"}

    df["ts"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["ts"])

    n_rows            = len(df)
    n_unique_ts       = df["ts"].nunique()
    ts_min            = df["ts"].min()
    ts_max            = df["ts"].max()
    median_gap_sec    = infer_median_interval_sec(df["ts"])

    # expected frequency based on date
    expected_freq     = "12sec" if date >= FREQ_CUTOFF else "1min"
    expected_ts       = EXPECTED_12SEC if expected_freq == "12sec" else EXPECTED_1MIN
    thresh            = COMPLETENESS_THRESH_12SEC if expected_freq == "12sec" else COMPLETENESS_THRESH_1MIN

    completeness_pct  = round(n_unique_ts / expected_ts * 100, 1)
    meets_threshold   = n_unique_ts >= thresh

    # observed interval vs expected
    # Jan 14-21 were collected at 7-14 sec (early 12-sec rollout) — mark as EARLY_12SEC not SUSPECT
    if expected_freq == "1min" and median_gap_sec < 20:
        expected_freq = "early_12sec"
        expected_gap  = 12
    else:
        expected_gap  = 12 if expected_freq == "12sec" else 30  # pre-cutoff actual is ~30sec
    gap_ok = (not np.isnan(median_gap_sec)) and (abs(median_gap_sec - expected_gap) <= expected_gap * 0.7)

    # ── VWAP / average_price ──────────────────────────────────────────────────
    has_vwap_col      = "average_price" in df.columns
    if has_vwap_col:
        vwap_non_null = df["average_price"].notna().sum()
        vwap_coverage = round(vwap_non_null / max(n_rows, 1) * 100, 1)
    else:
        vwap_non_null = 0
        vwap_coverage = 0.0

    # ── volume cumulative check (sample one group) ────────────────────────────
    vol_is_cumul = False
    if "volume" in df.columns and "strike" in df.columns and "type" in df.columns:
        sample_grp = df.groupby(["strike", "type"]).first().reset_index()
        if len(sample_grp) > 0:
            first_key  = (sample_grp.iloc[0]["strike"], sample_grp.iloc[0]["type"])
            grp_sample = df[(df["strike"] == first_key[0]) & (df["type"] == first_key[1])]
            vol_is_cumul = is_volume_cumulative(grp_sample["volume"])

    # ── overall status ────────────────────────────────────────────────────────
    if not meets_threshold:
        status = "INCOMPLETE"
    elif not gap_ok:
        status = "SUSPECT_FREQ"
    else:
        status = "OK"

    return {
        "date":             date_str,
        "expected_freq":    expected_freq,
        "n_rows":           n_rows,
        "n_unique_ts":      n_unique_ts,
        "expected_ts":      expected_ts,
        "completeness_pct": completeness_pct,
        "meets_threshold":  meets_threshold,
        "ts_start":         str(ts_min.time()),
        "ts_end":           str(ts_max.time()),
        "median_gap_sec":   round(median_gap_sec, 1) if not np.isnan(median_gap_sec) else "?",
        "has_vwap_col":     has_vwap_col,
        "vwap_coverage_pct":vwap_coverage,
        "vol_is_cumulative":vol_is_cumul,
        "status":           status,
    }


# ── VWAP proxy validation ─────────────────────────────────────────────────────

def validate_vwap_proxy(path: str) -> dict | None:
    """
    For a single file that has average_price, compute proxy and measure error.
    Returns None if file is not usable for validation.
    """
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception:
        return None

    if "average_price" not in df.columns:
        return None

    df["ts"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["ts"])

    required = {"last_price", "volume", "strike", "type", "average_price"}
    if not required.issubset(df.columns):
        return None

    df = df.dropna(subset=["last_price", "volume"])
    df["average_price"] = pd.to_numeric(df["average_price"], errors="coerce")
    mask = df["average_price"].notna() & (df["average_price"] > 0)
    if mask.sum() < 100:
        return None

    # determine if volume is cumulative
    vol_is_cumul = False
    grps = df.groupby(["strike", "type"])
    for _, g in grps:
        if len(g) > 5:
            vol_is_cumul = is_volume_cumulative(g["volume"])
            break

    df = df.sort_values(["strike", "type", "ts"])
    proxy_list = []
    for (strike, typ), grp in df.groupby(["strike", "type"]):
        grp = grp.sort_values("ts")
        proxy = compute_vwap_proxy(grp, vol_is_cumul)
        proxy_list.append(proxy)

    if not proxy_list:
        return None

    df["vwap_proxy"] = pd.concat(proxy_list)

    compare = df[mask].copy()
    compare["err"]    = compare["vwap_proxy"] - compare["average_price"]
    compare["abs_err"]= compare["err"].abs()
    compare["rel_err"]= compare["abs_err"] / compare["average_price"].clip(lower=1)

    corr = compare["vwap_proxy"].corr(compare["average_price"])

    return {
        "date":           os.path.basename(path)[:8],
        "n_compared":     len(compare),
        "mae":            round(compare["abs_err"].mean(), 4),
        "median_abs_err": round(compare["abs_err"].median(), 4),
        "mean_rel_err_pct": round(compare["rel_err"].mean() * 100, 2),
        "corr":           round(corr, 4),
        "vol_cumulative": vol_is_cumul,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_nifty_iv_data.csv")))
    print(f"Found {len(files)} files")

    # ── sanity pass ───────────────────────────────────────────────────────────
    records = []
    for i, f in enumerate(files):
        rec = analyse_file(f)
        records.append(rec)
        if (i + 1) % 20 == 0:
            print(f"  sanity: {i+1}/{len(files)}")

    sanity = pd.DataFrame(records)

    ok           = sanity[sanity["status"] == "OK"]
    incomplete   = sanity[sanity["status"] == "INCOMPLETE"]
    suspect      = sanity[sanity["status"] == "SUSPECT_FREQ"]
    errors       = sanity[sanity["status"].isin(["READ_ERROR", "NO_TIMESTAMP_COL"])]

    # split by frequency
    pre_cutoff   = sanity[sanity["expected_freq"] == "1min"]
    post_cutoff  = sanity[sanity["expected_freq"] == "12sec"]
    early_12sec  = sanity[sanity["expected_freq"] == "early_12sec"]
    usable_all   = sanity[sanity["status"].isin(["OK", "SUSPECT_FREQ"]) | (sanity["expected_freq"] == "early_12sec")]

    # ── VWAP proxy pass (only on files that have average_price) ───────────────
    print("Running VWAP proxy validation...")
    vwap_records = []
    for f in files:
        result = validate_vwap_proxy(f)
        if result:
            vwap_records.append(result)
        if len(vwap_records) >= 20:  # 20 files is enough for validation
            break

    vwap_df = pd.DataFrame(vwap_records) if vwap_records else pd.DataFrame()

    # ── write markdown report ─────────────────────────────────────────────────
    lines = []
    lines.append("# Data Sanity Report\n")
    lines.append(f"- Total files scanned: **{len(files)}**")
    lines.append(f"- Cutoff for 12-sec data: **2026-01-22**\n")

    lines.append("## Summary\n")
    lines.append(f"| Category | Count |")
    lines.append(f"|---|---|")
    lines.append(f"| Total files | {len(sanity)} |")
    lines.append(f"| OK | {len(ok)} |")
    lines.append(f"| INCOMPLETE (below timestamp threshold) | {len(incomplete)} |")
    lines.append(f"| SUSPECT_FREQ (unexpected gap size) | {len(suspect)} |")
    lines.append(f"| Early 12-sec (Jan 14-21, pre-cutoff rollout) | {len(early_12sec)} |")
    lines.append(f"| READ_ERROR / missing col | {len(errors)} |")
    lines.append(f"| Pre-cutoff ~30sec (before 2026-01-22) | {len(pre_cutoff)} |")
    lines.append(f"| Post-cutoff 12sec (from 2026-01-22) | {len(post_cutoff)} |")
    lines.append(f"| **Estimated usable total** | **{len(ok) + len(early_12sec)}** |\n")

    lines.append("## Pre-cutoff files (1-min, before 2026-01-22)\n")
    if len(pre_cutoff) > 0:
        lines.append(f"- Count: {len(pre_cutoff)}")
        lines.append(f"- OK: {(pre_cutoff['status']=='OK').sum()}")
        lines.append(f"- INCOMPLETE: {(pre_cutoff['status']=='INCOMPLETE').sum()}")
        lines.append(f"- Median unique timestamps: {pre_cutoff['n_unique_ts'].median():.0f}")
        lines.append(f"- VWAP col present in any: {pre_cutoff['has_vwap_col'].any()}")
        lines.append(f"- VWAP col present in all: {pre_cutoff['has_vwap_col'].all()}\n")

    lines.append("## Post-cutoff files (12-sec, from 2026-01-22)\n")
    if len(post_cutoff) > 0:
        lines.append(f"- Count: {len(post_cutoff)}")
        lines.append(f"- OK: {(post_cutoff['status']=='OK').sum()}")
        lines.append(f"- INCOMPLETE: {(post_cutoff['status']=='INCOMPLETE').sum()}")
        lines.append(f"- Median unique timestamps: {post_cutoff['n_unique_ts'].median():.0f}")
        lines.append(f"- VWAP col present in any: {post_cutoff['has_vwap_col'].any()}")
        lines.append(f"- VWAP col present in all: {post_cutoff['has_vwap_col'].all()}\n")

    lines.append("## Usable files for modelling\n")
    usable_1min  = pre_cutoff[pre_cutoff["status"] == "OK"]
    usable_12sec = post_cutoff[post_cutoff["status"] == "OK"]
    lines.append(f"- 1-min OK: **{len(usable_1min)} days** → can use if 1-min features are sufficient")
    lines.append(f"- 12-sec OK: **{len(usable_12sec)} days** → full intraday tick features available\n")

    lines.append("## INCOMPLETE files\n")
    if len(incomplete) > 0:
        inc_display = incomplete[["date", "expected_freq", "n_unique_ts", "expected_ts",
                                   "completeness_pct", "ts_start", "ts_end"]].copy()
        lines.append(inc_display.to_markdown(index=False))
    else:
        lines.append("None.\n")

    lines.append("\n## SUSPECT_FREQ files\n")
    if len(suspect) > 0:
        sus_display = suspect[["date", "expected_freq", "median_gap_sec", "n_unique_ts"]].copy()
        lines.append(sus_display.to_markdown(index=False))
    else:
        lines.append("None.\n")

    lines.append("\n## Full file listing\n")
    display_cols = ["date", "expected_freq", "n_unique_ts", "completeness_pct",
                    "has_vwap_col", "vwap_coverage_pct", "vol_is_cumulative", "status"]
    lines.append(sanity[display_cols].to_markdown(index=False))

    lines.append("\n---\n")
    lines.append("# VWAP Proxy Validation\n")
    lines.append("Formula: `vwap_proxy = cumsum(last_price × Δvolume) / cumsum(Δvolume)`\n")
    lines.append("where Δvolume = volume.diff() if cumulative, else volume directly.\n")

    if len(vwap_df) > 0:
        lines.append(f"## Results across {len(vwap_df)} files with average_price\n")
        lines.append(vwap_df.to_markdown(index=False))

        lines.append(f"\n## Aggregate statistics\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|---|---|")
        lines.append(f"| Mean MAE (pts) | {vwap_df['mae'].mean():.4f} |")
        lines.append(f"| Median MAE (pts) | {vwap_df['mae'].median():.4f} |")
        lines.append(f"| Mean relative error % | {vwap_df['mean_rel_err_pct'].mean():.2f}% |")
        lines.append(f"| Mean correlation (proxy vs actual) | {vwap_df['corr'].mean():.4f} |")
        lines.append(f"| Volume col is cumulative | {vwap_df['vol_cumulative'].iloc[0]} |")

        verdict = "GOOD" if vwap_df["corr"].mean() > 0.95 and vwap_df["mae"].mean() < 5 else "MARGINAL"
        lines.append(f"\n**Proxy verdict: {verdict}**")
        if verdict == "GOOD":
            lines.append("→ Safe to use proxy VWAP for pre-cutoff files where average_price is missing.")
        else:
            lines.append("→ Proxy has meaningful error; use only for directional features (above/below VWAP), not absolute values.")
    else:
        lines.append("No files with average_price found for validation.")

    out_path = os.path.join(OUT_DIR, "08_data_sanity.md")
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
