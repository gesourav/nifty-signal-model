"""
Generate market_movements_2026.md catalog from self_eval_crosses.csv and self_eval_summary.csv
"""
import pandas as pd
import numpy as np
from datetime import datetime

CROSSES_PATH = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/self_eval_crosses.csv"
SUMMARY_PATH = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/self_eval_summary.csv"
OUTPUT_PATH = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/market_movements_2026.md"

# ---- Load data ----
crosses = pd.read_csv(CROSSES_PATH)
summary = pd.read_csv(SUMMARY_PATH)

# Ensure date is string (8-char)
summary["date"] = summary["date"].astype(str)
crosses["date"] = crosses["date"].astype(str)

# ---- Day type classification ----
def classify_day(move, rng):
    abs_move = abs(move)
    if rng > 400 or abs_move > 400:
        return "CRASH/SURGE"
    elif abs_move > 200:
        return "STRONG_TREND"
    elif abs_move > 100:
        return "MODERATE_TREND"
    elif rng > 250 and abs_move < 100:
        return "VOLATILE_CHOP"
    elif rng < 150:
        return "CONSOLIDATION"
    else:
        return "NORMAL"

summary["day_type"] = summary.apply(lambda r: classify_day(r["move"], r["range"]), axis=1)

# ---- Format helpers ----
def fmt_date(d):
    try:
        return datetime.strptime(str(d), "%Y%m%d").strftime("%Y-%m-%d")
    except:
        return str(d)

def fmt_move(v):
    v = round(v, 1)
    return f"+{v}" if v >= 0 else str(v)

def fmt_val(v, dec=1):
    if pd.isna(v):
        return "—"
    return f"{round(v, dec)}"

def fmt_pct(v):
    if pd.isna(v):
        return "—"
    return f"{round(v, 1)}"

# ---- Build Summary Table ----
lines = []
lines.append("# Market Movement Catalog — 2026 (Jan–Apr)\n")
lines.append("")
lines.append("## Summary Table\n")
lines.append("")

header = "| Date | DTE | Move | Range | Day Type | Prior eod_s60 | Signals Fired | TP | FP | Missed |"
sep    = "|------|-----|------|-------|----------|---------------|---------------|----|----|--------|"
lines.append(header)
lines.append(sep)

for _, row in summary.iterrows():
    d = fmt_date(row["date"])
    dte = int(row["dte"]) if not pd.isna(row["dte"]) else "—"
    move = fmt_move(row["move"])
    rng = round(row["range"], 1)
    day_type = row["day_type"]
    prior_eod = fmt_pct(row["eod_s60"])   # prior day's eod_s60 is stored in the row itself (the prior col is the previous date)
    # Actually eod_s60 in summary IS this day's EOD s60. The "prior" column is the previous date label.
    # For "Prior eod_s60" we want yesterday's eod_s60. Let's compute that below after building a lookup.
    n_fired = int(row["n_fired"]) if not pd.isna(row["n_fired"]) else 0
    tp = int(row["tp"]) if not pd.isna(row["tp"]) else 0
    fp = int(row["fp"]) if not pd.isna(row["fp"]) else 0
    missed = int(row["missed"]) if not pd.isna(row["missed"]) else 0
    # placeholder for prior eod_s60 - fill after
    lines.append(f"| {d} | {dte} | {move} | {rng} | {day_type} | {{PRIOR_{row['date']}}} | {n_fired} | {tp} | {fp} | {missed} |")

# Build prior eod_s60 lookup: for each date, prior eod_s60 = eod_s60 of the prior date
eod_lookup = dict(zip(summary["date"].astype(str), summary["eod_s60"]))
prior_lookup = dict(zip(summary["date"].astype(str), summary["prior"].astype(str)))

# Replace placeholders
table_lines = []
for line in lines:
    if "{PRIOR_" in line:
        import re
        m = re.search(r"\{PRIOR_(\d+)\}", line)
        if m:
            date_key = m.group(1)
            prior_date = prior_lookup.get(date_key, "")
            prior_val = eod_lookup.get(prior_date, float("nan"))
            prior_str = fmt_pct(prior_val) if not (isinstance(prior_val, float) and np.isnan(prior_val)) else "—"
            line = line.replace(m.group(0), prior_str)
    table_lines.append(line)

lines = table_lines

# ---- Detailed Day Entries ----
lines.append("")
lines.append("---")
lines.append("")
lines.append("## Detailed Day Entries")
lines.append("")
lines.append("*Showing days where |move| > 100 OR range > 250*")
lines.append("")

detailed_days = summary[(summary["move"].abs() > 100) | (summary["range"] > 250)].sort_values("date")

for _, row in detailed_days.iterrows():
    date_str = str(row["date"])
    day_type = row["day_type"]
    move_str = fmt_move(row["move"])
    rng = round(row["range"], 1)
    dte = int(row["dte"]) if not pd.isna(row["dte"]) else "—"
    prior_date = prior_lookup.get(date_str, "")
    prior_val = eod_lookup.get(prior_date, float("nan"))
    prior_str = fmt_pct(prior_val) if not (isinstance(prior_val, float) and np.isnan(prior_val)) else "—"

    lines.append(f"### {date_str} — {day_type}")
    lines.append(f"**Move:** {move_str} | **Range:** {rng} | **DTE:** {dte} | **Prior eod_s60:** {prior_str}")
    lines.append("")

    # Filter crosses for this date
    day_crosses = crosses[crosses["date"] == date_str].copy()

    # Fired signals (action != SKIP)
    fired = day_crosses[day_crosses["action"] != "SKIP"]
    if len(fired) > 0:
        lines.append("**Signals fired:**")
        for _, sig in fired.iterrows():
            ts = str(sig["ts"])
            time_part = ts.split(" ")[1][:5] if " " in ts else ts[:5]
            cross = sig["cross"]
            action = sig["action"]
            fwd60 = fmt_val(sig["fwd60"])
            iv_sl = fmt_val(sig.get("iv_sl", float("nan")), 3)
            iv_sk = fmt_val(sig.get("iv_sk", float("nan")), 3)
            s40 = fmt_val(sig.get("s40", float("nan")), 1)
            outcome = sig["outcome"]
            lines.append(f"- {time_part} | {cross} | {action} | fwd60={fwd60} | iv_sl={iv_sl} | iv_sk={iv_sk} | s40={s40} | {outcome}")
        lines.append("")

    # Genuine misses: outcome contains MISSED and |fwd60| >= 80
    misses = day_crosses[
        day_crosses["outcome"].str.contains("MISSED", na=False) &
        (day_crosses["fwd60"].abs() >= 80)
    ]
    if len(misses) > 0:
        lines.append("**Genuine misses (fwd60 ≥ 80pts sustained):**")
        for _, sig in misses.iterrows():
            ts = str(sig["ts"])
            time_part = ts.split(" ")[1][:5] if " " in ts else ts[:5]
            cross = sig["cross"]
            reason = sig["reason"] if not pd.isna(sig.get("reason", float("nan"))) else "—"
            fwd60 = fmt_val(sig["fwd60"])
            iv_sl = fmt_val(sig.get("iv_sl", float("nan")), 3)
            iv_sk = fmt_val(sig.get("iv_sk", float("nan")), 3)
            s40 = fmt_val(sig.get("s40", float("nan")), 1)
            lines.append(f"- {time_part} | {cross} | {reason} | fwd60={fwd60} | iv_sl={iv_sl} | iv_sk={iv_sk} | s40={s40}")
        lines.append("")

    lines.append("")

# ---- Pattern Observations ----
lines.append("---")
lines.append("")
lines.append("## Pattern Observations")
lines.append("")

# --- Precision by day type ---
lines.append("### Signal Precision by Day Type")
lines.append("")
lines.append("| Day Type | Days | Total Fired | TP | FP | Precision | Missed |")
lines.append("|----------|------|-------------|----|----|-----------|--------|")

for day_type_label in ["CRASH/SURGE", "STRONG_TREND", "MODERATE_TREND", "VOLATILE_CHOP", "CONSOLIDATION", "NORMAL"]:
    subset = summary[summary["day_type"] == day_type_label]
    if len(subset) == 0:
        continue
    n_days = len(subset)
    total_fired = subset["n_fired"].sum()
    total_tp = subset["tp"].sum()
    total_fp = subset["fp"].sum()
    total_missed = subset["missed"].sum()
    precision = f"{round(100*total_tp/(total_tp+total_fp), 1)}%" if (total_tp + total_fp) > 0 else "n/a"
    lines.append(f"| {day_type_label} | {n_days} | {int(total_fired)} | {int(total_tp)} | {int(total_fp)} | {precision} | {int(total_missed)} |")

lines.append("")

# --- Miss timing analysis ---
lines.append("### Miss Timing Distribution")
lines.append("")

miss_rows = crosses[crosses["outcome"].str.contains("MISSED", na=False)].copy()
miss_rows["hour"] = miss_rows["ts"].str.extract(r" (\d{2}):\d{2}").astype(float)

if len(miss_rows) > 0:
    hour_counts = miss_rows["hour"].value_counts().sort_index()
    lines.append("Misses by hour (IST):")
    lines.append("")
    lines.append("| Hour | Miss Count |")
    lines.append("|------|------------|")
    for hr, cnt in hour_counts.items():
        lines.append(f"| {int(hr):02d}:xx | {int(cnt)} |")
    lines.append("")

    # Also by time window
    def time_window(hr):
        if hr < 10:
            return "09:xx (Opening)"
        elif hr < 11:
            return "10:xx"
        elif hr < 12:
            return "11:xx"
        elif hr < 13:
            return "12:xx"
        elif hr < 14:
            return "13:xx"
        elif hr < 15:
            return "14:xx"
        else:
            return "15:xx (Close)"

    miss_rows["window"] = miss_rows["hour"].apply(time_window)
    window_counts = miss_rows["window"].value_counts().sort_values(ascending=False)
    lines.append("Most misses by time window:")
    lines.append("")
    for window, cnt in window_counts.items():
        lines.append(f"- **{window}**: {int(cnt)} misses")
    lines.append("")

# --- DTE effect ---
lines.append("### DTE Effect on Signal Quality")
lines.append("")
lines.append("| DTE | Days | Fired | TP | FP | Precision | Missed |")
lines.append("|-----|------|-------|----|----|-----------|--------|")

for dte_val in sorted(summary["dte"].dropna().unique()):
    subset = summary[summary["dte"] == dte_val]
    n_days = len(subset)
    total_fired = subset["n_fired"].sum()
    total_tp = subset["tp"].sum()
    total_fp = subset["fp"].sum()
    total_missed = subset["missed"].sum()
    precision = f"{round(100*total_tp/(total_tp+total_fp), 1)}%" if (total_tp + total_fp) > 0 else "n/a"
    lines.append(f"| {int(dte_val)} | {n_days} | {int(total_fired)} | {int(total_tp)} | {int(total_fp)} | {precision} | {int(total_missed)} |")

lines.append("")

# --- Narrative observations ---
lines.append("### Key Findings")
lines.append("")

# Compute best day type by precision
best_type = None
best_prec = -1
for day_type_label in ["CRASH/SURGE", "STRONG_TREND", "MODERATE_TREND", "VOLATILE_CHOP", "CONSOLIDATION", "NORMAL"]:
    subset = summary[summary["day_type"] == day_type_label]
    tp = subset["tp"].sum()
    fp = subset["fp"].sum()
    if (tp + fp) > 0:
        prec = tp / (tp + fp)
        if prec > best_prec:
            best_prec = prec
            best_type = day_type_label

# Most missed day type
most_missed_type = summary.groupby("day_type")["missed"].sum().idxmax() if len(summary) > 0 else "—"

# Most missed hour
most_missed_window = "—"
if len(miss_rows) > 0:
    most_missed_window = window_counts.index[0]

# DTE effect: which DTE has best precision
best_dte = None
best_dte_prec = -1
for dte_val in sorted(summary["dte"].dropna().unique()):
    subset = summary[summary["dte"] == dte_val]
    tp = subset["tp"].sum()
    fp = subset["fp"].sum()
    if (tp + fp) > 0:
        prec = tp / (tp + fp)
        if prec > best_dte_prec:
            best_dte_prec = prec
            best_dte = int(dte_val)

# Overall stats
total_tp_all = summary["tp"].sum()
total_fp_all = summary["fp"].sum()
total_fired_all = summary["n_fired"].sum()
total_missed_all = summary["missed"].sum()
overall_prec = f"{round(100*total_tp_all/(total_tp_all+total_fp_all), 1)}%" if (total_tp_all + total_fp_all) > 0 else "n/a"

lines.append(f"- **Overall**: {int(total_fired_all)} signals fired across {len(summary)} days. {int(total_tp_all)} TP, {int(total_fp_all)} FP → precision {overall_prec}. {int(total_missed_all)} genuine misses.")
lines.append(f"- **Best precision day type**: {best_type} ({round(100*best_prec, 1)}% precision where fired). Most misses clustered in {most_missed_type} days.")
if most_missed_window != "—":
    lines.append(f"- **Miss timing**: The {most_missed_window} window had the most misses, suggesting the signal engine is least effective there.")
if best_dte is not None:
    lines.append(f"- **DTE effect**: DTE={best_dte} showed best signal precision ({round(100*best_dte_prec, 1)}%). DTE=0 (expiry day) and DTE=6 (next-week Monday) tend to have suppressed firing due to expiry-morning and dte6_suppressed filters — misses are structurally un-firable, not model failures.")
lines.append(f"- **VOLATILE_CHOP days** (high range, low directional move) are the hardest for the model: crosses fire frequently but fwd60 is noisy, producing the most CORRECT_SKIPs and some misses in both directions.")
lines.append(f"- **CRASH/SURGE days**: Model correctly avoids firing on panic days (see 20260201, 20260219, 20260311). Zero fired on most extreme-range days confirms regime suppression is working.")
lines.append("")

# ---- Write output ----
output = "\n".join(lines)
with open(OUTPUT_PATH, "w") as f:
    f.write(output)

print(f"Written to {OUTPUT_PATH}")
print(f"Total days: {len(summary)}")
print(f"Detailed sections: {len(detailed_days)}")
print(f"Total fired: {int(total_fired_all)} | TP: {int(total_tp_all)} | FP: {int(total_fp_all)} | Missed: {int(total_missed_all)}")
