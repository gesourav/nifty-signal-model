"""
Hybrid analysis: V2 regime alignment + stochastic cascade.

Goal: compute a V2-style composite score at every s60 cross using the already-computed
features (ce_av, pe_av, iv_sl) in self_eval_crosses.csv, then compare TP / FLAT / MISSED
by alignment score to determine:

1. Do TPs have higher regime alignment than FLATs?
2. Can alignment filter reduce FLAT signals without losing TPs?
3. Which MISSED signals have high alignment (potential recovery)?
4. What additional gate (if any) would have best precision/recall tradeoff?
"""
import numpy as np
import pandas as pd

DATA_PATH = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/self_eval_crosses.csv"
OUT_DIR   = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"


def v2_score(ce_av, pe_av, iv_sl):
    """
    V2-style composite regime score.
    ce_av: fraction of CE strikes above VWAP (high = calls being bought = bull)
    pe_av: fraction of PE strikes above VWAP (high = puts being bought = bear)
    iv_sl: iv_skew 5-candle diff (negative = fear deflating = bull, positive = fear building = bear)
    Returns (bull_pts, bear_pts, net) where net > 0 = bull, net < 0 = bear
    """
    bull = bear = 0

    if not np.isnan(ce_av):
        if   ce_av >= 0.70: bull += 3
        elif ce_av >= 0.55: bull += 2
        elif ce_av >= 0.40: bull += 1
        if   ce_av <= 0.15: bear += 2
        elif ce_av <= 0.35: bear += 1

    if not np.isnan(pe_av):
        if   pe_av >= 0.70: bear += 3
        elif pe_av >= 0.55: bear += 2
        elif pe_av >= 0.40: bear += 1
        if   pe_av <= 0.15: bull += 2
        elif pe_av <= 0.35: bull += 1

    if not np.isnan(iv_sl):
        if   iv_sl < -0.40: bull += 3
        elif iv_sl < -0.10: bull += 2
        elif iv_sl <  0.0:  bull += 1
        if   iv_sl >  0.40: bear += 3
        elif iv_sl >  0.10: bear += 2
        elif iv_sl >  0.0:  bear += 1

    return bull, bear, bull - bear


def alignment_score(cross, ce_av, pe_av, iv_sl):
    """
    Signed alignment: positive = score agrees with cross direction, negative = disagrees.
    For bull crosses (↑20, ↑80): alignment = net (positive net = aligned)
    For bear crosses (↓80, ↓20): alignment = -net (negative net = aligned, so we flip)
    """
    bull, bear, net = v2_score(ce_av, pe_av, iv_sl)
    if cross in ('↑20', '↑80'):
        return net        # positive = bull momentum agrees
    else:
        return -net       # positive = bear momentum agrees


def run():
    df = pd.read_csv(DATA_PATH)
    df['ts'] = pd.to_datetime(df['ts'])
    df['date'] = df['date'].astype(str)

    # Compute alignment score for every cross
    df['v2_net'] = df.apply(
        lambda r: v2_score(r['ce_av'], r['pe_av'], r['iv_sl'])[2], axis=1)
    df['v2_align'] = df.apply(
        lambda r: alignment_score(r['cross'], r['ce_av'], r['pe_av'], r['iv_sl']), axis=1)

    is_bull_cross = df['cross'].isin(['↑20', '↑80'])
    is_bear_cross = df['cross'].isin(['↓80', '↓20'])

    # ── 1. TP vs FLAT vs MISSED by alignment score ─────────────────────────────
    print("=" * 70)
    print("SECTION 1: Alignment score distribution by outcome")
    print("=" * 70)
    for outcome in ['TP', 'FLAT', 'MISSED_BULL', 'MISSED_BEAR']:
        sub = df[df['outcome'] == outcome]
        if sub.empty:
            continue
        print(f"\n  {outcome} (n={len(sub)})")
        print(f"  align: mean={sub['v2_align'].mean():+.2f}  "
              f"median={sub['v2_align'].median():+.2f}  "
              f"min={sub['v2_align'].min():+.0f}  "
              f"max={sub['v2_align'].max():+.0f}")
        # Distribution
        for thr in [-3, -1, 0, 1, 2, 3, 4, 5]:
            pct = (sub['v2_align'] >= thr).mean()
            print(f"    align >= {thr:+d}: {pct:.0%}")

    # ── 2. Fired signals (TP + FLAT) by alignment ─────────────────────────────
    fired = df[df['outcome'].isin(['TP', 'FLAT'])]
    print(f"\n{'=' * 70}")
    print("SECTION 2: Fired signal breakdown by v2_align threshold")
    print(f"{'=' * 70}")
    print(f"{'Threshold':>10} {'Kept':>6} {'TP':>5} {'FLAT':>6} {'Precision':>10}")
    for thr in range(-2, 7):
        sub = fired[fired['v2_align'] >= thr]
        tp   = (sub['outcome'] == 'TP').sum()
        flat = (sub['outcome'] == 'FLAT').sum()
        prec = tp / (tp + flat) if (tp + flat) > 0 else 0
        print(f"  {thr:>+8d}  {len(sub):>6} {tp:>5} {flat:>6}  {prec:>10.1%}")

    # ── 3. MISSED signals with high alignment (potential recovery) ─────────────
    print(f"\n{'=' * 70}")
    print("SECTION 3: MISSED signals with high v2_align (recovery candidates)")
    print(f"{'=' * 70}")
    missed = df[df['outcome'].isin(['MISSED_BULL', 'MISSED_BEAR'])].copy()
    missed_high = missed[missed['v2_align'] >= 3].sort_values('v2_align', ascending=False)
    print(f"  MISSED with align >= 3: {len(missed_high)} / {len(missed)}")
    print()
    print(f"  {'date':>10} {'ts':>6} {'cross':>5} {'align':>6} {'fwd60':>7} {'s40':>6} {'iv_sl':>7} {'reason'}")
    for _, r in missed_high.head(25).iterrows():
        ts_str = str(r['ts']).split(' ')[1][:5] if ' ' in str(r['ts']) else str(r['ts'])[:5]
        print(f"  {r['date']:>10} {ts_str:>6} {r['cross']:>5} {r['v2_align']:>+6.0f} "
              f"{r['fwd60']:>+7.0f} {r['s40']:>6.0f} {r['iv_sl']:>+7.3f}  {r['reason']}")

    # ── 4. Component analysis: which feature drives alignment for TPs? ─────────
    print(f"\n{'=' * 70}")
    print("SECTION 4: Feature breakdown — TPs vs FLATs (fired signals)")
    print(f"{'=' * 70}")
    print(f"  {'Feature':>20} {'TP mean':>10} {'FLAT mean':>10} {'TP>FLAT?':>10}")
    tp_fired   = fired[fired['outcome'] == 'TP']
    flat_fired = fired[fired['outcome'] == 'FLAT']

    # For each feature, compute signed direction (bull cross → raw, bear cross → flipped)
    for feat in ['ce_av', 'pe_av', 'iv_sl', 'iv_sk', 's40', 'v2_align']:
        tp_m   = tp_fired[feat].mean()
        flat_m = flat_fired[feat].mean()
        print(f"  {feat:>20} {tp_m:>+10.3f} {flat_m:>+10.3f} {'YES' if tp_m > flat_m else 'no':>10}")

    # ── 5. Bull vs Bear FLAT analysis ─────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("SECTION 5: FLAT signals by cross type")
    print(f"{'=' * 70}")
    for cross_type in ['↑80', '↑20', '↓80', '↓20']:
        sub = fired[fired['cross'] == cross_type]
        tp   = (sub['outcome'] == 'TP').sum()
        flat = (sub['outcome'] == 'FLAT').sum()
        if len(sub) == 0: continue
        print(f"\n  {cross_type}: fired={len(sub)}, TP={tp}, FLAT={flat}")
        if flat > 0:
            flat_sub = sub[sub['outcome'] == 'FLAT']
            print(f"    FLAT align: {flat_sub['v2_align'].values}")
            print(f"    FLAT iv_sl: {flat_sub['iv_sl'].round(3).values}")
            print(f"    FLAT ce_av: {flat_sub['ce_av'].round(3).values}")
            print(f"    FLAT pe_av: {flat_sub['pe_av'].round(3).values}")
            print(f"    FLAT s40:   {flat_sub['s40'].round(1).values}")
        if tp > 0:
            tp_sub = sub[sub['outcome'] == 'TP']
            print(f"    TP   align: {tp_sub['v2_align'].values}")
            print(f"    TP   iv_sl: {tp_sub['iv_sl'].round(3).values}")

    # ── 6. Hybrid gate test: v2_align threshold on fired signals ──────────────
    print(f"\n{'=' * 70}")
    print("SECTION 6: Simulate hybrid filter on fired signals")
    print(f"{'=' * 70}")
    print("  If we add v2_align >= 2 as a required gate on FIRE signals:")
    fired_aligned = fired[fired['v2_align'] >= 2]
    tp_a   = (fired_aligned['outcome'] == 'TP').sum()
    flat_a = (fired_aligned['outcome'] == 'FLAT').sum()
    print(f"    Kept: {len(fired_aligned)} (of {len(fired)}), TP={tp_a}, FLAT={flat_a}, "
          f"precision={tp_a/(tp_a+flat_a+1e-9):.1%}")
    print("  Lost TPs:")
    lost_tp = fired[(fired['outcome'] == 'TP') & (fired['v2_align'] < 2)]
    for _, r in lost_tp.iterrows():
        ts_str = str(r['ts']).split(' ')[1][:5] if ' ' in str(r['ts']) else str(r['ts'])[:5]
        print(f"    {r['date']} {ts_str} {r['cross']} align={r['v2_align']:+.0f} "
              f"fwd60={r['fwd60']:+.0f} iv_sl={r['iv_sl']:+.3f}")

    print()
    print("  If we add v2_align >= 3 as a required gate on FIRE signals:")
    fired_aligned3 = fired[fired['v2_align'] >= 3]
    tp_a3   = (fired_aligned3['outcome'] == 'TP').sum()
    flat_a3 = (fired_aligned3['outcome'] == 'FLAT').sum()
    print(f"    Kept: {len(fired_aligned3)} (of {len(fired)}), TP={tp_a3}, FLAT={flat_a3}, "
          f"precision={tp_a3/(tp_a3+flat_a3+1e-9):.1%}")
    print("  Lost TPs:")
    lost_tp3 = fired[(fired['outcome'] == 'TP') & (fired['v2_align'] < 3)]
    for _, r in lost_tp3.iterrows():
        ts_str = str(r['ts']).split(' ')[1][:5] if ' ' in str(r['ts']) else str(r['ts'])[:5]
        print(f"    {r['date']} {ts_str} {r['cross']} align={r['v2_align']:+.0f} "
              f"fwd60={r['fwd60']:+.0f} iv_sl={r['iv_sl']:+.3f}")

    # ── 7. MISSED signals — what are the cascade-blocker reasons? ─────────────
    print(f"\n{'=' * 70}")
    print("SECTION 7: Why were genuine missed signals blocked?")
    print(f"{'=' * 70}")
    missed_all = df[df['outcome'].isin(['MISSED_BULL', 'MISSED_BEAR'])]
    reason_counts = missed_all['reason'].value_counts().head(20)
    print(missed_all['reason'].value_counts().head(20).to_string())

    print(f"\n  High-align misses (align >= 2) by reason:")
    missed_align2 = missed_all[missed_all['v2_align'] >= 2]
    print(missed_align2['reason'].value_counts().head(15).to_string())

    # ── 8. Recovery candidates — high align misses blocked only by cascade ─────
    print(f"\n{'=' * 70}")
    print("SECTION 8: Recovery candidates (missed, high align, cascade gate is the barrier)")
    print(f"{'=' * 70}")
    cascade_reasons = ['s40', 'iv_sl']  # keywords in reason string
    cascade_blocked = missed_all[
        missed_all['reason'].str.contains('s40|iv_sl|cascade', case=False, na=False) &
        (missed_all['v2_align'] >= 3)
    ].sort_values('v2_align', ascending=False)
    print(f"  n={len(cascade_blocked)}")
    print(f"  {'date':>10} {'ts':>6} {'cross':>5} {'align':>6} {'fwd60':>7} {'s40':>6} {'iv_sl':>7}  reason")
    for _, r in cascade_blocked.head(20).iterrows():
        ts_str = str(r['ts']).split(' ')[1][:5] if ' ' in str(r['ts']) else str(r['ts'])[:5]
        print(f"  {r['date']:>10} {ts_str:>6} {r['cross']:>5} {r['v2_align']:>+6.0f} "
              f"{r['fwd60']:>+7.0f} {r['s40']:>6.0f} {r['iv_sl']:>+7.3f}  {r['reason']}")

    # Save enriched CSV
    out = df[['date','ts','cross','action','outcome','fwd60','v2_net','v2_align',
              'ce_av','pe_av','iv_sl','iv_sk','s40','dte']].copy()
    out.to_csv(f"{OUT_DIR}/self_eval_hybrid.csv", index=False)
    print(f"\n  Saved to research/outputs/self_eval_hybrid.csv")


if __name__ == '__main__':
    run()
