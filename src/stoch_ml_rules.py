"""
Stochastic ML Rules — Move-First Analysis (2-min chart only)
=============================================================
For every 2-min s60 cross across all 2026 data, extract the state of
s9, s14, s40 at that moment and ask: did a big move follow?

Direction-adjusted features: for DOWN signals, x → (100-x) so that
"aligned with signal direction" always means a HIGHER number.
The decision tree therefore discovers universal rules that apply to
both bull and bear signals.

Features at each 2-min s60 cross:
  s9_dir, s14_dir, s40_dir          direction-adjusted values [0-100]
  s9_d3_dir, s14_d3_dir, s40_d3_dir 3-bar momentum, direction-adjusted
  s9_d1_dir, s14_d1_dir             1-bar momentum (bouncing detection)
  s9_bouncing, s14_bouncing         bool: stoch moved AGAINST signal last bar
  cascade_70                        count of {s9,s14,s40} with dir-value > 70
  cascade_50                        count with dir-value > 50
  level                             20 or 80 (s60 cross level)
  hour                              time of day
  prior_s60_dir                     prior day eod s60, direction-adjusted

Target: fwd90 in signal direction > 80 pts  (big move)
"""

import os
import sys
import numpy as np
import pandas as pd
from collections import defaultdict

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUT_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"

BIG_MOVE_PTS  = 80    # pts in fwd90 to count as a big move
BIG_MOVE_MINS = 90    # forward window in minutes


# ── data helpers ──────────────────────────────────────────────────────────────

def load_spot(date_str: str) -> pd.Series | None:
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, usecols=['Timestamp', 'underlying_price'])
    df['Timestamp'] = pd.to_datetime(df['Timestamp']).dt.floor('1min')
    spot = df.groupby('Timestamp')['underlying_price'].first().sort_index()
    spot = spot.between_time('09:15', '15:29')
    return spot if len(spot) >= 60 else None


def stoch(s: pd.Series, pk: int, sk: int, pd_: int) -> pd.Series:
    lo  = s.rolling(pk, min_periods=pk).min()
    hi  = s.rolling(pk, min_periods=pk).max()
    rng = hi - lo
    raw = np.where(rng > 0, 100.0 * (s - lo) / rng, 50.0)
    k   = pd.Series(raw, index=s.index).rolling(sk, min_periods=1).mean()
    return k.rolling(pd_, min_periods=1).mean()


def compute_stochs(spot: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        's9':  stoch(spot,  9, 1,  3),
        's14': stoch(spot, 14, 1,  3),
        's40': stoch(spot, 40, 1,  4),
        's60': stoch(spot, 60, 1, 10),
    })


def resample2(spot: pd.Series) -> pd.Series:
    return spot.resample('2min', origin='start').last().dropna()


def build_calendar() -> list[str]:
    return sorted([
        f[:8] for f in os.listdir(DATA_DIR)
        if f.endswith('_nifty_iv_data.csv') and len(f) == 26
    ])


def fwd(spot1m: pd.Series, ts, mins: int) -> float:
    if ts not in spot1m.index:
        return np.nan
    entry  = float(spot1m.loc[ts])
    target = ts + pd.Timedelta(minutes=mins)
    idx    = spot1m.index.searchsorted(target)
    return round(float(spot1m.iloc[idx]) - entry, 2) if idx < len(spot1m) else np.nan


# ── feature extraction ────────────────────────────────────────────────────────

def extract_features(stochs2m: pd.DataFrame, spot1m: pd.Series,
                     prior_eod_s60: float) -> list[dict]:
    """
    Walk every 2-min s60 cross and extract features + label.
    """
    s60 = stochs2m['s60'].values
    s9v = stochs2m['s9'].values
    s14v = stochs2m['s14'].values
    s40v = stochs2m['s40'].values
    ts_list = stochs2m.index.tolist()
    records = []

    for i in range(3, len(s60)):      # need at least 3 prior bars for d3
        p, c = s60[i - 1], s60[i]
        ts   = ts_list[i]

        # detect cross
        if   p < 20  and c >= 20: direction, level = 'UP',   20
        elif p >= 20 and c <  20: direction, level = 'DOWN', 20
        elif p < 80  and c >= 80: direction, level = 'UP',   80
        elif p >= 80 and c <  80: direction, level = 'DOWN', 80
        else: continue

        is_bull = (direction == 'UP')
        sgn     = 1 if is_bull else -1   # sign for direction-adjusting deltas

        def dir_adj(x):    return x if is_bull else (100.0 - x)
        def dir_delta(dx): return dx * sgn

        # values at cross bar and 3 bars earlier and 1 bar earlier
        s9_now,  s9_p1,  s9_p3  = s9v[i],  s9v[i-1],  s9v[i-3]
        s14_now, s14_p1, s14_p3 = s14v[i], s14v[i-1], s14v[i-3]
        s40_now, s40_p1, s40_p3 = s40v[i], s40v[i-1], s40v[i-3]

        # direction-adjusted values
        s9d  = dir_adj(s9_now)
        s14d = dir_adj(s14_now)
        s40d = dir_adj(s40_now)

        # 3-bar momentum, direction-adjusted (positive = still moving right way)
        s9_d3  = dir_delta(s9_now  - s9_p3)
        s14_d3 = dir_delta(s14_now - s14_p3)
        s40_d3 = dir_delta(s40_now - s40_p3)

        # 1-bar momentum (bouncing detection)
        s9_d1  = dir_delta(s9_now  - s9_p1)
        s14_d1 = dir_delta(s14_now - s14_p1)

        # prior day eod s60, direction-adjusted
        prior_dir = dir_adj(prior_eod_s60)

        # cascade counts
        casc70 = int(s9d > 70) + int(s14d > 70) + int(s40d > 70)
        casc50 = int(s9d > 50) + int(s14d > 50) + int(s40d > 50)

        # forward move labels (using 1-min spot for precision)
        f60 = fwd(spot1m, ts, 60)
        f90 = fwd(spot1m, ts, 90)
        if not np.isnan(f60):
            dir_f60 = f60 if is_bull else -f60
        else:
            dir_f60 = np.nan
        if not np.isnan(f90):
            dir_f90 = f90 if is_bull else -f90
        else:
            dir_f90 = np.nan

        is_big = bool(dir_f90 > BIG_MOVE_PTS) if not np.isnan(dir_f90) else None

        records.append({
            # identifiers
            'ts':        ts,
            'time':      ts.strftime('%H:%M'),
            'direction': direction,
            'level':     level,
            'cross_type': ('↑' if is_bull else '↓') + str(level),
            # raw values
            's9':  round(s9_now,  1),
            's14': round(s14_now, 1),
            's40': round(s40_now, 1),
            's60': round(c,       1),
            # direction-adjusted features
            's9_dir':    round(s9d,  1),
            's14_dir':   round(s14d, 1),
            's40_dir':   round(s40d, 1),
            's9_d3_dir':  round(s9_d3,  1),
            's14_d3_dir': round(s14_d3, 1),
            's40_d3_dir': round(s40_d3, 1),
            's9_d1_dir':  round(s9_d1,  1),
            's14_d1_dir': round(s14_d1, 1),
            's9_bouncing':  bool(s9_d1  < 0),
            's14_bouncing': bool(s14_d1 < 0),
            'cascade_70': casc70,
            'cascade_50': casc50,
            'level_code': level,
            'hour':       ts.hour,
            'prior_s60_dir': round(prior_dir, 1),
            # targets
            'dir_fwd60':  dir_f60,
            'dir_fwd90':  dir_f90,
            'is_big_move': is_big,
        })

    return records


# ── main data build ───────────────────────────────────────────────────────────

def build_dataset(all_dates: list[str], dates_2026: list[str]) -> pd.DataFrame:
    all_records = []
    skipped = 0

    for date_str in dates_2026:
        spot_curr = load_spot(date_str)
        if spot_curr is None:
            skipped += 1
            continue

        # find nearest prior day
        idx = all_dates.index(date_str)
        spot_prior = None
        for j in range(idx - 1, max(idx - 5, -1), -1):
            spot_prior = load_spot(all_dates[j])
            if spot_prior is not None:
                break

        combined = (
            pd.concat([spot_prior, spot_curr]).sort_index()
            if spot_prior is not None else spot_curr.copy()
        )

        # prior day eod s60 (last s60 of prior day's 2-min series)
        prior_eod_s60 = 50.0
        if spot_prior is not None:
            prior_2m  = resample2(spot_prior)
            prior_st  = compute_stochs(prior_2m)
            prior_eod_s60 = float(prior_st['s60'].iloc[-1])

        # 2-min stochs on combined → slice to current day
        combined_2m = resample2(combined)
        stochs_2m_full = compute_stochs(combined_2m)
        curr_2m = resample2(spot_curr)
        stochs_2m = stochs_2m_full.loc[curr_2m.index[0]:]

        recs = extract_features(stochs_2m, spot_curr, prior_eod_s60)
        for r in recs:
            r['date'] = date_str
        all_records.extend(recs)

    df = pd.DataFrame(all_records)
    print(f"Built dataset: {len(dates_2026)-skipped} days processed, {skipped} skipped")
    print(f"Total 2-min s60 crosses: {len(df)}")
    return df


# ── model training + rules ────────────────────────────────────────────────────

FEATURE_COLS = [
    's9_dir', 's14_dir', 's40_dir',
    's9_d3_dir', 's14_d3_dir', 's40_d3_dir',
    's9_d1_dir', 's14_d1_dir',
    's9_bouncing', 's14_bouncing',
    'cascade_70', 'cascade_50',
    'level_code', 'hour', 'prior_s60_dir',
]

def train_and_report(df: pd.DataFrame):
    from sklearn.tree import DecisionTreeClassifier, export_text
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.inspection import permutation_importance

    dv = df.dropna(subset=['is_big_move']).copy()
    dv['is_big_move'] = dv['is_big_move'].astype(int)

    X = dv[FEATURE_COLS].fillna(50.0)
    y = dv['is_big_move']

    n_pos = y.sum()
    n_neg = len(y) - n_pos
    baseline = n_pos / len(y) * 100

    print(f"\n{'='*68}")
    print(f"  DATASET SUMMARY")
    print(f"{'='*68}")
    print(f"  Total 2-min s60 crosses with fwd90: {len(dv)}")
    print(f"  Big moves (>{BIG_MOVE_PTS}pts in {BIG_MOVE_MINS}min): {n_pos}  ({baseline:.1f}%)")
    print(f"  Flat/small:                          {n_neg}")
    print(f"  Baseline precision: {baseline:.1f}%\n")

    # ── breakdown by cross type ──────────────────────────────────────────────
    print(f"  {'Cross':<7} {'N':>5}  {'BigMoves':>9}  {'Rate':>7}")
    for ct in ['↑20','↓20','↑80','↓80']:
        sub = dv[dv['cross_type']==ct]
        r   = sub['is_big_move'].mean()*100
        print(f"  {ct:<7} {len(sub):>5}  {sub['is_big_move'].sum():>9}  {r:>6.1f}%")

    # ── Decision Tree (depth 3 — interpretable rules) ────────────────────────
    print(f"\n{'='*68}")
    print(f"  DECISION TREE  (max_depth=3, min_samples_leaf=10)")
    print(f"{'='*68}")
    dt = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=10, class_weight='balanced', random_state=42
    )
    dt.fit(X, y)
    cv = cross_val_score(dt, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                         scoring='precision')
    print(f"  5-fold CV precision: {cv.mean()*100:.1f}% ± {cv.std()*100:.1f}%\n")
    print(export_text(dt, feature_names=FEATURE_COLS, show_weights=True))

    # ── Decision Tree depth 4 ────────────────────────────────────────────────
    print(f"\n{'='*68}")
    print(f"  DECISION TREE  (max_depth=4, min_samples_leaf=8)")
    print(f"{'='*68}")
    dt4 = DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=8, class_weight='balanced', random_state=42
    )
    dt4.fit(X, y)
    cv4 = cross_val_score(dt4, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                          scoring='precision')
    print(f"  5-fold CV precision: {cv4.mean()*100:.1f}% ± {cv4.std()*100:.1f}%\n")
    print(export_text(dt4, feature_names=FEATURE_COLS, show_weights=True))

    # ── Random Forest — feature importance ───────────────────────────────────
    print(f"\n{'='*68}")
    print(f"  RANDOM FOREST — FEATURE IMPORTANCE")
    print(f"{'='*68}")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=8,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(X, y)
    cv_rf = cross_val_score(rf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                            scoring='precision')
    print(f"  5-fold CV precision: {cv_rf.mean()*100:.1f}% ± {cv_rf.std()*100:.1f}%\n")

    importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print(f"  {'Feature':<20} {'Importance':>12}  Bar")
    for feat, imp in importances.items():
        bar = '█' * int(imp * 200)
        print(f"  {feat:<20} {imp:>11.3f}  {bar}")

    # permutation importance (more reliable)
    perm = permutation_importance(rf, X, y, n_repeats=20, random_state=42, n_jobs=-1)
    perm_imp = pd.Series(perm.importances_mean, index=FEATURE_COLS).sort_values(ascending=False)
    print(f"\n  Permutation importance (mean decrease in precision):")
    print(f"  {'Feature':<20} {'Mean':>8}  {'Std':>7}")
    for feat in perm_imp.index:
        m = perm_imp[feat]
        s = perm.importances_std[FEATURE_COLS.index(feat)]
        bar = '█' * max(0, int(m * 500))
        print(f"  {feat:<20} {m:>8.4f}  {s:>7.4f}  {bar}")

    return dt, dt4, rf, dv


# ── manual rule testing ───────────────────────────────────────────────────────

def test_manual_rules(dv: pd.DataFrame):
    """
    Test progressively refined rules derived from the examples and tree output.
    Goal: catch most big moves while keeping precision meaningful.
    """
    print(f"\n{'='*68}")
    print(f"  MANUAL RULE TESTING  (based on example patterns)")
    print(f"{'='*68}")
    print(f"  Target: fwd90 > {BIG_MOVE_PTS}pts in signal direction\n")

    total_big = dv['is_big_move'].sum()

    rules = {
        'Baseline (all 2-min crosses)': dv,

        'R1: s9_dir>70 AND s14_dir>70':
            dv[(dv['s9_dir']>70) & (dv['s14_dir']>70)],

        'R2: s9_dir>70 AND s14_dir>70 AND s40_d3_dir>0':
            dv[(dv['s9_dir']>70) & (dv['s14_dir']>70) & (dv['s40_d3_dir']>0)],

        'R3: R2 AND NOT s9_bouncing':
            dv[(dv['s9_dir']>70) & (dv['s14_dir']>70) &
               (dv['s40_d3_dir']>0) & (~dv['s9_bouncing'])],

        'R4: R3 AND s40_dir>35':
            dv[(dv['s9_dir']>70) & (dv['s14_dir']>70) &
               (dv['s40_d3_dir']>0) & (~dv['s9_bouncing']) &
               (dv['s40_dir']>35)],

        'R5: cascade_70>=2 AND s40_d3_dir>0':
            dv[(dv['cascade_70']>=2) & (dv['s40_d3_dir']>0)],

        'R6: cascade_50>=3 AND s40_d3_dir>-5':
            dv[(dv['cascade_50']>=3) & (dv['s40_d3_dir']>-5)],

        'R7: s9_dir>60 AND s14_dir>60 AND s40_d3_dir>-10 AND NOT s9_bouncing':
            dv[(dv['s9_dir']>60) & (dv['s14_dir']>60) &
               (dv['s40_d3_dir']>-10) & (~dv['s9_bouncing'])],
    }

    print(f"  {'Rule':<45} {'N':>5}  {'BigMv':>6}  {'Prec%':>7}  {'Recall%':>8}")
    print("  " + "-"*80)
    for name, sub in rules.items():
        sub_v = sub.dropna(subset=['is_big_move'])
        n     = len(sub_v)
        big   = sub_v['is_big_move'].sum()
        prec  = big/n*100 if n > 0 else 0
        rec   = big/total_big*100 if total_big > 0 else 0
        print(f"  {name:<45} {n:>5}  {big:>6}  {prec:>6.1f}%  {rec:>7.1f}%")


# ── example move validation ───────────────────────────────────────────────────

def validate_examples(df: pd.DataFrame):
    """Show what the model saw at each of the user's example move starts."""
    examples = [
        ('20260430', '11:43', 'UP',   'Apr 30 bull move to 14:59'),
        ('20260429', '13:27', 'DOWN', 'Apr 29 bear move to EOD'),
        ('20260421', '09:17', 'UP',   'Apr 21 bull move to 12:37'),
        ('20260416', '09:43', 'DOWN', 'Apr 16 bear move to 13:43'),
        ('20260413', '10:23', 'UP',   'Apr 13 ↑20 cross (s40 still low)'),
    ]

    print(f"\n{'='*68}")
    print(f"  EXAMPLE MOVE VALIDATION")
    print(f"{'='*68}")
    print(f"  {'Date/Time':<20} {'Cross':<6} {'s9d':>6} {'s14d':>6} {'s40d':>6} {'s40_d3':>7} {'Cas70':>6} {'s9Bnc':>6}  {'fwd90':>7}  {'BigMv'}")
    print("  " + "-"*90)

    for date_str, t, d, label in examples:
        day_df = df[(df['date']==date_str) & (df['direction']==d)]
        # find row closest to given time
        target_ts = pd.Timestamp(f"2026-{date_str[4:6]}-{date_str[6:8]} {t}")
        day_df = day_df.copy()
        day_df['dt_diff'] = day_df['ts'].apply(lambda x: abs((x-target_ts).total_seconds()))
        if day_df.empty:
            print(f"  {label:<20}  NO DATA")
            continue
        row = day_df.sort_values('dt_diff').iloc[0]
        bm  = '✓ BIG' if row['is_big_move'] else ('FLAT' if row['is_big_move']==False else '?')
        f90 = f"{row['dir_fwd90']:+.0f}" if not pd.isna(row['dir_fwd90']) else '?'
        print(f"  {label:<20}  {row['cross_type']:<6} {row['s9_dir']:>6.1f} {row['s14_dir']:>6.1f} "
              f"{row['s40_dir']:>6.1f} {row['s40_d3_dir']:>7.1f} {row['cascade_70']:>6}  "
              f"{str(row['s9_bouncing']):>6}  {f90:>7}  {bm}")
    print()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    all_dates  = build_calendar()
    dates_2026 = [d for d in all_dates if d[:4] == '2026']
    print(f"Calendar: {len(all_dates)} total  |  2026: {len(dates_2026)} days")

    df = build_dataset(all_dates, dates_2026)
    df.to_csv(os.path.join(OUT_DIR, 'stoch_ml_features.csv'), index=False)
    print(f"Features saved → research/outputs/stoch_ml_features.csv\n")

    dt, dt4, rf, dv = train_and_report(df)
    test_manual_rules(dv)
    validate_examples(df)


if __name__ == '__main__':
    main()
