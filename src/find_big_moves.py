"""
Find all big intraday moves (>100pts) in NIFTY50 spot data for 2026.
Uses a zigzag/swing-point approach to produce DISCRETE, NON-OVERLAPPING bull/bear zones.

Algorithm:
  - Build zigzag path: alternate swing highs and swing lows
  - A new turning point is accepted when price reverses >= REVERSAL_THRESH from the last turning point
  - Each segment (low→high = BULL, high→low = BEAR) is one discrete zone
  - Only report segments with move >= MOVE_THRESH
"""

import os
import glob
import pandas as pd
from pathlib import Path

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUTPUT_MD = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/big_moves_2026.md"

MOVE_THRESH = 100   # minimum pts to call it a "big move"
REVERSAL_THRESH = 80  # minimum reversal to close a segment and start a new one


def load_spot(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp")
    # one row per minute: keep first occurrence of each minute
    df["minute"] = df["Timestamp"].dt.floor("1min")
    df = df.groupby("minute", as_index=False)["underlying_price"].first()
    df = df.rename(columns={"minute": "ts", "underlying_price": "px"})
    df = df.dropna(subset=["px"])
    # clip to market hours 09:15–15:30
    df = df[(df["ts"].dt.time >= pd.Timestamp("09:15").time()) &
            (df["ts"].dt.time <= pd.Timestamp("15:30").time())]
    return df.reset_index(drop=True)


def build_calendar(data_dir: str):
    files = sorted(glob.glob(os.path.join(data_dir, "????????_nifty_iv_data.csv")))
    cal = {}
    for f in files:
        name = os.path.basename(f)
        if len(name) == 26:
            date_str = name[:8]
            cal[date_str] = f
    return cal


def zigzag_swings(ts_list, px_list, reversal_thresh):
    """
    Return list of turning points as (ts, px, direction) where direction is 'HIGH' or 'LOW'.
    Uses a threshold-based zigzag: a reversal is accepted only if price moves >= reversal_thresh
    from the last turning point.
    """
    if len(px_list) < 2:
        return []

    turns = []
    # initialise: we don't know if first turn is high or low yet
    # track the running extreme since the last accepted turn
    last_turn_px = px_list[0]
    last_turn_ts = ts_list[0]
    last_turn_dir = None  # unknown at start

    running_high_px = px_list[0]
    running_high_ts = ts_list[0]
    running_low_px = px_list[0]
    running_low_ts = ts_list[0]

    # Determine initial direction from first reversal_thresh move
    initial_dir = None
    for i in range(1, len(px_list)):
        px = px_list[i]
        ts = ts_list[i]
        if px > running_high_px:
            running_high_px = px
            running_high_ts = ts
        if px < running_low_px:
            running_low_px = px
            running_low_ts = ts
        up_move = running_high_px - px_list[0]
        dn_move = px_list[0] - running_low_px
        if up_move >= reversal_thresh and up_move >= dn_move:
            initial_dir = 'UP'
            # first turn is a LOW at the start
            turns.append({'ts': ts_list[0], 'px': px_list[0], 'dir': 'LOW'})
            # and we're now looking for a HIGH
            last_turn_dir = 'LOW'
            last_turn_px = px_list[0]
            last_turn_ts = ts_list[0]
            running_high_px = px
            running_high_ts = ts
            running_low_px = px
            running_low_ts = ts
            start_idx = i
            break
        elif dn_move >= reversal_thresh and dn_move > up_move:
            initial_dir = 'DOWN'
            # first turn is a HIGH at the start
            turns.append({'ts': ts_list[0], 'px': px_list[0], 'dir': 'HIGH'})
            last_turn_dir = 'HIGH'
            last_turn_px = px_list[0]
            last_turn_ts = ts_list[0]
            running_high_px = px
            running_high_ts = ts
            running_low_px = px
            running_low_ts = ts
            start_idx = i
            break
    else:
        return []  # no move big enough to establish initial direction

    # Now iterate through remaining bars
    for i in range(start_idx, len(px_list)):
        px = px_list[i]
        ts = ts_list[i]

        if last_turn_dir == 'LOW':
            # looking for a HIGH: track the running high since last turn
            if px > running_high_px:
                running_high_px = px
                running_high_ts = ts
            # check if we've reversed enough from the running high to confirm a HIGH turn
            pullback = running_high_px - px
            if pullback >= reversal_thresh:
                # accept running_high as a HIGH turn
                turns.append({'ts': running_high_ts, 'px': running_high_px, 'dir': 'HIGH'})
                last_turn_dir = 'HIGH'
                last_turn_px = running_high_px
                last_turn_ts = running_high_ts
                # reset running extremes from current bar
                running_high_px = px
                running_high_ts = ts
                running_low_px = px
                running_low_ts = ts

        elif last_turn_dir == 'HIGH':
            # looking for a LOW: track the running low since last turn
            if px < running_low_px:
                running_low_px = px
                running_low_ts = ts
            # check if we've reversed enough from the running low to confirm a LOW turn
            bounce = px - running_low_px
            if bounce >= reversal_thresh:
                # accept running_low as a LOW turn
                turns.append({'ts': running_low_ts, 'px': running_low_px, 'dir': 'LOW'})
                last_turn_dir = 'LOW'
                last_turn_px = running_low_px
                last_turn_ts = running_low_ts
                # reset running extremes from current bar
                running_high_px = px
                running_high_ts = ts
                running_low_px = px
                running_low_ts = ts

    return turns


def process_day(date_str, csv_path):
    try:
        df = load_spot(csv_path)
    except Exception as e:
        return []

    if len(df) < 30:
        return []

    ts_list = df["ts"].tolist()
    px_list = df["px"].tolist()

    turns = zigzag_swings(ts_list, px_list, REVERSAL_THRESH)

    if len(turns) < 2:
        return []

    moves = []
    for i in range(len(turns) - 1):
        t0 = turns[i]
        t1 = turns[i + 1]
        move_pts = abs(t1['px'] - t0['px'])
        if move_pts < MOVE_THRESH:
            continue

        if t0['dir'] == 'LOW' and t1['dir'] == 'HIGH':
            direction = 'BULL'
        elif t0['dir'] == 'HIGH' and t1['dir'] == 'LOW':
            direction = 'BEAR'
        else:
            continue

        duration = int((t1['ts'] - t0['ts']).total_seconds() / 60)
        moves.append({
            'date': date_str,
            'day': t0['ts'].strftime('%a'),
            'direction': direction,
            'start_ts': t0['ts'].strftime('%H:%M'),
            'start_px': int(round(t0['px'])),
            'end_ts': t1['ts'].strftime('%H:%M'),
            'end_px': int(round(t1['px'])),
            'move_pts': int(round(move_pts)),
            'duration': duration,
        })

    return moves


def main():
    cal = build_calendar(DATA_DIR)
    # Filter to 2026 Jan–Apr
    target_dates = [d for d in sorted(cal.keys()) if '20260101' <= d <= '20260430']

    all_moves = []
    for date_str in target_dates:
        csv_path = cal[date_str]
        day_moves = process_day(date_str, csv_path)
        all_moves.extend(day_moves)

    # Write markdown
    lines = []
    lines.append("# Big Moves 2026 — NIFTY50 Spot (>100pts)")
    lines.append("")
    lines.append(f"**Period**: Jan–Apr 2026  ")
    lines.append(f"**Threshold**: >{MOVE_THRESH}pts per swing segment  ")
    lines.append(f"**Zigzag reversal**: {REVERSAL_THRESH}pts (minimum reversal to close a segment)  ")

    bull_count = sum(1 for m in all_moves if m['direction'] == 'BULL')
    bear_count = sum(1 for m in all_moves if m['direction'] == 'BEAR')
    lines.append(f"**Total big moves found**: {len(all_moves)} ({bull_count} BULL, {bear_count} BEAR)  ")
    lines.append(f"**Zones are discrete and non-overlapping** (each row starts where the previous ends)")
    lines.append("")
    lines.append("> Please verify direction and timestamps. Mark any corrections in the Notes column.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("| # | Date | Day | Dir | Start | Start px | End | End px | Move (pts) | Duration |")
    lines.append("|---|------|-----|-----|-------|----------|-----|--------|------------|----------|")

    for idx, m in enumerate(all_moves, 1):
        arrow = "↑" if m['direction'] == 'BULL' else "↓"
        date_fmt = f"{m['date'][:4]}-{m['date'][4:6]}-{m['date'][6:]}"
        lines.append(
            f"| {idx} | {date_fmt} | {m['day']} | {arrow} {m['direction']} | "
            f"{m['start_ts']} | {m['start_px']} | {m['end_ts']} | {m['end_px']} | "
            f"**{m['move_pts']}** | {m['duration']} min |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Zones are discrete: each segment starts at the exact end of the previous one")
    lines.append("- A turn point is only accepted after price reverses >= {REVERSAL_THRESH}pts from the local extreme")
    lines.append("- This means very short counter-moves < {REVERSAL_THRESH}pts are absorbed into the current swing")

    with open(OUTPUT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Written {len(all_moves)} moves to {OUTPUT_MD}")
    print(f"BULL: {bull_count}, BEAR: {bear_count}")

    # Print April rows for quick verification
    print("\n--- April 2026 moves ---")
    for m in all_moves:
        if m['date'].startswith('202604'):
            arrow = "↑" if m['direction'] == 'BULL' else "↓"
            date_fmt = f"{m['date'][:4]}-{m['date'][4:6]}-{m['date'][6:]}"
            print(f"{date_fmt} {m['day']}  {arrow}{m['direction']}  {m['start_ts']}→{m['end_ts']}  {m['move_pts']}pts  {m['duration']}min")


if __name__ == "__main__":
    main()
