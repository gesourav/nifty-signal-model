"""
Systematic self-evaluation across all 2026 trading days.
For each day: run live simulation, score every s60 cross, identify gaps.
Uses full options chain features: iv_skew, GEX, PCR, DTE, straddle, ce_av/pe_av.
Output: per-day signal log + aggregate statistics to drive rule refinement.
"""
import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict

DATA_DIR = "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data"
OUT_DIR  = "/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs"

# All available nifty_iv csv dates
def get_available_dates():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith('_nifty_iv_data.csv'))
    return [f.replace('_nifty_iv_data.csv','') for f in files if f[:4] == '2026']

# NSE holidays
HOLIDAYS = {
    '20260115','20260126','20260303','20260326','20260331',
    '20260403','20260414','20260501','20260528','20260626',
    '20260914','20261002',
}

# ── stochastics ───────────────────────────────────────────────────────────────
def stoch_d(series, k, sk, d):
    lo  = series.rolling(k, min_periods=k).min()
    hi  = series.rolling(k, min_periods=k).max()
    rng = hi - lo
    raw = np.where(rng > 0, 100*(series-lo)/rng, 50.0)
    ks  = pd.Series(raw, index=series.index).rolling(sk, min_periods=1).mean()
    return ks.rolling(d, min_periods=1).mean()

def compute_stochs(spot):
    return pd.DataFrame({
        's9':  stoch_d(spot, 9,  1,  3),
        's14': stoch_d(spot, 14, 1,  3),
        's40': stoch_d(spot, 40, 1,  4),
        's60': stoch_d(spot, 60, 1, 10),
    }, index=spot.index)

# ── data loading ──────────────────────────────────────────────────────────────
def load_full(date_str):
    path = os.path.join(DATA_DIR, f"{date_str}_nifty_iv_data.csv")
    df = pd.read_csv(path, low_memory=False)
    df['Timestamp'] = pd.to_datetime(df['Timestamp']).dt.floor('1min')
    df = df.set_index('Timestamp').sort_index()
    return df.between_time('09:15','15:30')

# ── feature engineering ───────────────────────────────────────────────────────
def build_features(df):
    spot_ts = df.groupby(level=0)['underlying_price'].mean()
    iv_skew_r, ce_atm_r, pe_atm_r = {}, {}, {}
    ce_oi_r, pe_oi_r, gex_r, pcr_r = {}, {}, {}, {}
    ce_av_r, pe_av_r = {}, {}
    ce_rv, ce_rp, pe_rv, pe_rp = {}, {}, {}, {}
    dte_r = {}

    for ts in sorted(df.index.unique()):
        grp = df.loc[ts]
        if isinstance(grp, pd.Series): grp = grp.to_frame().T
        sp = spot_ts.get(ts, np.nan)
        if np.isnan(sp): continue
        ce = grp[grp['type']=='CE']
        pe = grp[grp['type']=='PE']
        if len(ce)==0 or len(pe)==0: continue

        # DTE
        if 'expiry_date' in grp.columns:
            try:
                exp = pd.to_datetime(grp['expiry_date'].iloc[0])
                dte_r[ts] = (exp - ts.normalize()).days
            except: pass

        ce_oi = ce['oi'].sum(); pe_oi = pe['oi'].sum()
        if ce_oi > 0 and pe_oi > 0:
            ce_iv = (ce['implied_volatility']*ce['oi']).sum()/ce_oi
            pe_iv = (pe['implied_volatility']*pe['oi']).sum()/pe_oi
            iv_skew_r[ts] = pe_iv - ce_iv
            pcr_r[ts]     = pe_oi / ce_oi
            ce_oi_r[ts]   = ce_oi
            pe_oi_r[ts]   = pe_oi

        # GEX: sum(gamma * oi * 100) CE positive, PE negative (dealer perspective)
        gex = 0.0
        if 'gamma' in ce.columns:
            gex += (ce['gamma'] * ce['oi'] * 100).sum()
            gex -= (pe['gamma'] * pe['oi'] * 100).sum()
        gex_r[ts] = gex

        # ATM straddle
        if len(ce) > 0 and len(pe) > 0:
            ci = (ce['strike']-sp).abs().values.argmin()
            pi = (pe['strike']-sp).abs().values.argmin()
            ce_atm_r[ts] = ce.iloc[ci]['last_price']
            pe_atm_r[ts] = pe.iloc[pi]['last_price']

        # VWAP fraction
        ca = 0
        for _, row in ce.iterrows():
            s=row['strike']; v=row.get('volume',0) or 0; p=row['last_price']
            ce_rv[s]=ce_rv.get(s,0)+v; ce_rp[s]=ce_rp.get(s,0)+p*v
            if ce_rv[s]>0 and p>ce_rp[s]/ce_rv[s]: ca+=1
        pa = 0
        for _, row in pe.iterrows():
            s=row['strike']; v=row.get('volume',0) or 0; p=row['last_price']
            pe_rv[s]=pe_rv.get(s,0)+v; pe_rp[s]=pe_rp.get(s,0)+p*v
            if pe_rv[s]>0 and p>pe_rp[s]/pe_rv[s]: pa+=1
        ce_av_r[ts] = ca/max(len(ce),1)
        pe_av_r[ts] = pa/max(len(pe),1)

    iv_skew  = pd.Series(iv_skew_r)
    straddle = pd.Series(ce_atm_r) + pd.Series(pe_atm_r)
    return pd.DataFrame({
        'spot':         spot_ts,
        'iv_skew':      iv_skew,
        'iv_skew_slope':iv_skew.diff(5),
        'pcr_oi':       pd.Series(pcr_r),
        'gex':          pd.Series(gex_r),
        'ce_av':        pd.Series(ce_av_r),
        'pe_av':        pd.Series(pe_av_r),
        'straddle':     straddle,
        'strad_slope':  straddle.diff(5),
        'dte':          pd.Series(dte_r),
        'ce_oi':        pd.Series(ce_oi_r),
        'pe_oi':        pd.Series(pe_oi_r),
    })

# ── rolling iv_slope distribution ─────────────────────────────────────────────
def rolling_regime(iv_slope_series, current_ts, window=30):
    start = current_ts - pd.Timedelta(minutes=window)
    w = iv_slope_series[(iv_slope_series.index>=start)&(iv_slope_series.index<=current_ts)].dropna()
    if len(w) < 10: return None, None
    pos = (w > 0.15).sum()/len(w)
    neg = (w < -0.15).sum()/len(w)
    return pos, neg

# ── signal evaluation ─────────────────────────────────────────────────────────
def evaluate(cross, iv_sl, s40, iv_sk, strad_sl, ce_av, pe_av, gex, dte,
             ts, opening_end, pos_pct, neg_pct, eod_s60=50.0):
    """Returns (action, reason, confidence)"""
    if ts <= opening_end:
        return 'SKIP', 'opening_window', 0

    if np.isnan(iv_sl):
        return 'SKIP', 'no_iv_slope', 0

    choppy = False
    if pos_pct is not None:
        choppy = max(pos_pct, neg_pct) < 0.55

    # expiry day (DTE=0): theta decay distorts premiums all day — require stronger slope throughout
    if not np.isnan(dte) and dte == 0:
        if ts.hour > 11 or (ts.hour == 11 and ts.minute >= 30):
            return 'SKIP', 'expiry_afternoon', 0
        # ↓20 on expiry morning: IV distorted, theta decay makes these reversals likely — suppress
        if cross == '↓20':
            return 'SKIP', 'expiry_morning_bear_confirm_unreliable', 0
        # ↑80 (TREND_BULL) on expiry day: 0 TP / 4 FLAT across 68 days even with strong iv_sl.
        # Expiry-day IV dynamics distort iv_skew_slope throughout the session — skip entirely.
        if cross == '↑80':
            return 'SKIP', 'expiry_day_trend_bull_unreliable', 0
        if abs(iv_sl) < 0.40:  # morning expiry: require strong slope
            return 'SKIP', f'expiry_morning_weak_slope={iv_sl:+.3f}', 0

    # DTE=6 (Monday, far from expiry): 0 TP / 1 FP across all data — premiums too large, iv_slope noisy
    if not np.isnan(dte) and dte == 6:
        return 'SKIP', f'dte6_suppressed', 0

    # ── BULL signals ──────────────────────────────────────────────────────────
    if cross in ('↑20','↑80'):
        trend = cross == '↑80'

        if s40 <= 70:
            return 'SKIP', f's40={s40:.0f}_weak', 0

        # iv_skew guard for bull TREND: high absolute skew means bears still paying put premium
        # → cascade is a short cover, not a structural reversal
        if trend and iv_sk > 2.0 and iv_sl > -0.40:
            return 'SKIP', f'iv_skew={iv_sk:.2f}_bears_still_paying', 0

        # Macro context: if prior day closed deep bear (eod_s60 < 25),
        # bull bounces are likely short covers — require stronger slope for TREND entry
        if trend and not np.isnan(eod_s60) and eod_s60 < 25 and iv_sl > -0.50:
            return 'SKIP', f'bear_prior_day(eod_s60={eod_s60:.0f})_slope={iv_sl:+.3f}_relief_rally', 0

        # Inverted skew guard for TREND_BULL: if CE_IV > PE_IV (iv_sk < -0.2), the options market
        # is pricing calls over puts = unusual state. Only fire if slope is very strong (< -1.0)
        # confirming genuine fear unwinding rather than noise.
        if trend and iv_sk < -0.2 and iv_sl > -1.0:
            return 'SKIP', f'inverted_skew={iv_sk:.2f}_slope={iv_sl:+.3f}_ambiguous_unwind', 0

        # slope check — no positive-slope exceptions
        if iv_sl > 0.15:
            return 'SKIP', f'iv_sl={iv_sl:+.3f}_fear_building', 0

        if abs(iv_sl) <= 0.15:
            return 'SKIP', f'iv_sl={iv_sl:+.3f}_ambiguous', 0

        # TREND_BULL (↑80) pe_av gate: if >= 30% of PE strikes are above VWAP, puts are actively
        # being bought alongside the bull cascade — the options market has competing bear conviction.
        # Symmetric to pe_av > 0.30 gate for BEAR signals.
        # NOT applied to ↑20 (oversold recovery): at ↑20, residual put fear overhang is normal and
        # TPs often fire with pe_av = 0.4–0.9 (fear clearing, not fear building).
        if trend and not np.isnan(pe_av) and pe_av >= 0.30:
            return 'SKIP', f'pe_av={pe_av:.2f}_puts_active_during_bull_cascade', 0

        # Confidence: ce_av/GEX as soft confluence (not hard gates — bull reversals from oversold
        # often have low ce_av because calls haven't recovered yet when the signal fires)
        conf = 80 if s40 > 85 else 60
        if not np.isnan(ce_av) and ce_av > 0.70:
            conf = min(conf + 15, 95)   # calls strongly above VWAP
        if not np.isnan(gex) and gex < 0:
            conf = min(conf + 10, 95)   # negative GEX = dealer short gamma, moves amplify

        lbl = 'FIRE_TREND_BULL' if trend else 'FIRE_BULL'
        return lbl, f'iv_sl={iv_sl:+.3f}_fear_deflating s40={s40:.0f} ce_av={ce_av:.2f}', conf

    # ── BEAR signals ──────────────────────────────────────────────────────────
    if cross in ('↓80','↓20'):
        confirm = cross == '↓20'

        if s40 >= 30:
            return 'SKIP', f's40={s40:.0f}_cascade_weak', 0

        # PRE-EXISTING FEAR EXCEPTION REMOVED — high skew after a fall = reversal-prone, not continuation

        # ↓20 exhaustion guard: s40 < 11 means the entire cascade is at extreme lows
        # = likely oversold exhaustion → bounce, not continuation
        if confirm and s40 < 11:
            return 'SKIP', f's40={s40:.0f}_cascade_exhausted_bounce_likely', 0

        # Slope check — strictly enforced, no exceptions
        # Negative slope = fear deflating = market likely reversing up = skip bear
        if iv_sl < -0.15:
            return 'SKIP', f'iv_sl={iv_sl:+.3f}_fear_deflating', 0

        # Ambiguous zone
        if abs(iv_sl) <= 0.15:
            return 'SKIP', f'iv_sl={iv_sl:+.3f}_ambiguous', 0

        # Macro context: if prior day closed strongly bullish (eod_s60 > 75),
        # bear signals are more likely pullbacks — require stronger slope
        # Both ↓80 and ↓20 require slope > 0.80 (confirmed: no ↓20 TPs have eod_s60 > 75)
        if not np.isnan(eod_s60) and eod_s60 > 75:
            if iv_sl < 0.80:
                return 'SKIP', f'bull_prior_day(eod_s60={eod_s60:.0f})_slope={iv_sl:+.3f}_too_weak', 0

        # ↓20 requires slightly stronger confirmation than ↓80 (more specific = more demanding)
        min_slope = 0.25 if confirm else 0.15
        if iv_sl < min_slope:
            return 'SKIP', f'iv_sl={iv_sl:+.3f}_below_{min_slope}_threshold', 0

        # pe_av gate: at least 30% of PE strikes must be above their VWAP
        # = actual put buying momentum exists. Bear signals with pe_av < 0.3 are
        # iv_slope spikes without underlying put demand — unreliable.
        if not np.isnan(pe_av) and pe_av < 0.30:
            return 'SKIP', f'pe_av={pe_av:.2f}_no_put_buying_momentum', 0

        # Confidence: pe_av + ce_av + GEX as soft confluences
        conf = 80 if confirm else 60
        if not np.isnan(pe_av) and pe_av > 0.70:
            conf = min(conf + 15, 95)   # strong put momentum
        if not np.isnan(gex) and gex < 0:
            conf = min(conf + 10, 95)   # negative GEX = moves amplify

        lbl = 'FIRE_BEAR_CONFIRM' if confirm else 'FIRE_BEAR_WARN'
        return lbl, f'iv_sl={iv_sl:+.3f}_fear_building s40={s40:.0f} pe_av={pe_av:.2f}', conf

    return 'SKIP', 'unmatched', 0

# ── scoring ───────────────────────────────────────────────────────────────────
# Thresholds:
# FIRE verdict: fwd60 must be >= 60pts in right direction to count as TP/FP
# MISSED verdict: fwd60 must be >= 80pts AND fwd30 must also be moving in same direction (sustained)
# This avoids calling noise a "miss" — we only flag genuine large sustained moves we didn't catch
FIRE_THRESHOLD_PTS   = 60   # minimum fwd60 for a fired signal to be TP or FP
MISSED_THRESHOLD_PTS = 80   # minimum fwd60 to consider a skipped cross a genuine miss

def score_signal(action, cross, fwd60, fwd30=np.nan):
    if np.isnan(fwd60): return 'NO_FWD'
    is_bull = 'BULL' in action
    is_bear = 'BEAR' in action
    if action.startswith('FIRE'):
        if is_bull and fwd60 >= FIRE_THRESHOLD_PTS:   return 'TP'
        if is_bull and fwd60 <= -FIRE_THRESHOLD_PTS:  return 'FP'
        if is_bear and fwd60 <= -FIRE_THRESHOLD_PTS:  return 'TP'
        if is_bear and fwd60 >= FIRE_THRESHOLD_PTS:   return 'FP'
        return 'FLAT'
    else:
        # SKIP — only a genuine miss if:
        # 1. fwd60 is large (>= 80pts)
        # 2. fwd30 also moving in same direction (sustained, not a spike-and-reverse)
        fwd30_ok_bull = not np.isnan(fwd30) and fwd30 >= 40
        fwd30_ok_bear = not np.isnan(fwd30) and fwd30 <= -40
        if cross in ('↑20','↑80') and fwd60 >= MISSED_THRESHOLD_PTS and fwd30_ok_bull:
            return 'MISSED_BULL'
        if cross in ('↓80','↓20') and fwd60 <= -MISSED_THRESHOLD_PTS and fwd30_ok_bear:
            return 'MISSED_BEAR'
        return 'CORRECT_SKIP'

# ── per-day evaluation ────────────────────────────────────────────────────────
def evaluate_day(target, prior):
    try:
        prior_df   = load_full(prior)
        target_df  = load_full(target)
    except FileNotFoundError as e:
        return None

    prior_spot  = prior_df.groupby(level=0)['underlying_price'].mean()
    target_spot = target_df.groupby(level=0)['underlying_price'].mean()

    combined    = pd.concat([prior_spot, target_spot]).sort_index()
    all_stochs  = compute_stochs(combined)
    day_mask    = all_stochs.index.date == pd.Timestamp(target).date()
    day_stochs  = all_stochs[day_mask]
    day_spot    = combined[day_mask]

    feats       = build_features(target_df)
    iv_sl_ser   = feats['iv_skew_slope'].dropna()

    date_str     = f"{target[:4]}-{target[4:6]}-{target[6:8]}"
    opening_end  = pd.Timestamp(f"{date_str} 09:25")

    # prior-day context
    prior_feats  = build_features(prior_df)
    prior_stochs = compute_stochs(prior_spot)
    eod_s60  = prior_stochs['s60'].iloc[-1]
    eod_s40  = prior_stochs['s40'].iloc[-1]
    eod_skew = prior_feats['iv_skew'].dropna().iloc[-5:].mean() if len(prior_feats['iv_skew'].dropna()) >= 5 else np.nan
    eod_gex  = prior_feats['gex'].dropna().iloc[-1] if len(prior_feats['gex'].dropna()) > 0 else np.nan

    # DTE of target day (from first candle)
    dte_today = feats['dte'].dropna().iloc[0] if len(feats['dte'].dropna()) > 0 else np.nan

    records = []
    prev_s60 = None

    for i, (ts, row) in enumerate(day_stochs.iterrows()):
        s60 = row['s60']; s40 = row['s40']
        sp  = day_spot.iloc[i] if i < len(day_spot) else np.nan

        cross = None
        if prev_s60 is not None:
            if prev_s60 < 20 <= s60:  cross = '↑20'
            elif prev_s60 >= 20 > s60: cross = '↓20'
            elif prev_s60 < 80 <= s60: cross = '↑80'
            elif prev_s60 >= 80 > s60: cross = '↓80'

        if cross:
            f   = feats.reindex([ts])
            iv_sl  = f['iv_skew_slope'].iloc[0]  if len(f) and not f['iv_skew_slope'].isna().iloc[0]  else np.nan
            iv_sk  = f['iv_skew'].iloc[0]         if len(f) and not f['iv_skew'].isna().iloc[0]         else np.nan
            strd_s = f['strad_slope'].iloc[0]     if len(f) and not f['strad_slope'].isna().iloc[0]     else np.nan
            ce_av  = f['ce_av'].iloc[0]            if len(f) and not f['ce_av'].isna().iloc[0]            else np.nan
            pe_av  = f['pe_av'].iloc[0]            if len(f) and not f['pe_av'].isna().iloc[0]            else np.nan
            gex    = f['gex'].iloc[0]              if len(f) and not f['gex'].isna().iloc[0]              else np.nan
            dte    = f['dte'].iloc[0]              if len(f) and not f['dte'].isna().iloc[0]              else dte_today

            pos_pct, neg_pct = rolling_regime(iv_sl_ser, ts)

            # forward returns (truth)
            fwd30_i = day_spot.index.searchsorted(ts + pd.Timedelta(minutes=30))
            fwd60_i = day_spot.index.searchsorted(ts + pd.Timedelta(minutes=60))
            fwd30 = day_spot.iloc[fwd30_i]-sp if fwd30_i < len(day_spot) else np.nan
            fwd60 = day_spot.iloc[fwd60_i]-sp if fwd60_i < len(day_spot) else np.nan

            action, reason, conf = evaluate(
                cross, iv_sl, s40, iv_sk, strd_s, ce_av, pe_av, gex, dte,
                ts, opening_end, pos_pct, neg_pct, eod_s60
            )

            outcome = score_signal(action, cross, fwd60, fwd30)

            records.append({
                'date':    target,
                'ts':      ts,
                'cross':   cross,
                'spot':    sp,
                'fwd30':   fwd30,
                'fwd60':   fwd60,
                'action':  action,
                'reason':  reason,
                'conf':    conf,
                'outcome': outcome,
                's40':     s40,
                's60':     s60,
                'iv_sl':   iv_sl,
                'iv_sk':   iv_sk,
                'strd_s':  strd_s,
                'ce_av':   ce_av,
                'pe_av':   pe_av,
                'gex':     gex,
                'dte':     dte,
                'eod_s60': eod_s60,
                'eod_s40': eod_s40,
                'eod_skew':eod_skew,
                'eod_gex': eod_gex,
                'pos_pct': pos_pct,
                'neg_pct': neg_pct,
            })

        prev_s60 = s60

    day_open  = day_spot.iloc[0]  if len(day_spot) > 0 else np.nan
    day_close = day_spot.iloc[-1] if len(day_spot) > 0 else np.nan
    day_high  = day_spot.max()
    day_low   = day_spot.min()

    return {
        'date':    target,
        'prior':   prior,
        'open':    day_open,
        'close':   day_close,
        'move':    day_close - day_open,
        'range':   day_high  - day_low,
        'dte':     dte_today,
        'eod_s60': eod_s60,
        'eod_s40': eod_s40,
        'eod_skew':eod_skew,
        'crosses': records,
    }

# ── batch run ─────────────────────────────────────────────────────────────────
def run_all():
    dates  = get_available_dates()
    date_set = set(dates)
    results  = []
    all_crosses = []

    print(f"Running evaluation on {len(dates)} available dates...\n")

    for i, target in enumerate(dates):
        # find prior trading day (look back up to 7 calendar days)
        tgt_ts = pd.Timestamp(target)
        prior  = None
        for delta in range(1, 8):
            cand = (tgt_ts - pd.Timedelta(days=delta)).strftime('%Y%m%d')
            if cand in date_set:
                prior = cand
                break

        if prior is None:
            print(f"  {target}: no prior day found, skipping")
            continue

        result = evaluate_day(target, prior)
        if result is None:
            print(f"  {target}: load error, skipping")
            continue

        results.append(result)
        all_crosses.extend(result['crosses'])
        n_fired  = sum(1 for r in result['crosses'] if r['action'].startswith('FIRE'))
        n_cross  = len(result['crosses'])
        tp = sum(1 for r in result['crosses'] if r['outcome']=='TP')
        fp = sum(1 for r in result['crosses'] if r['outcome']=='FP')
        mb = sum(1 for r in result['crosses'] if r['outcome']=='MISSED_BULL')
        mr = sum(1 for r in result['crosses'] if r['outcome']=='MISSED_BEAR')
        print(f"  {target}  move={result['move']:+.0f}  range={result['range']:.0f}  "
              f"DTE={result['dte'] if not (isinstance(result['dte'], float) and np.isnan(result['dte'])) else '?'}  "
              f"crosses={n_cross}  fired={n_fired}  "
              f"TP={tp}  FP={fp}  missed_bull={mb}  missed_bear={mr}")

    # ── aggregate stats ──────────────────────────────────────────────────────
    df = pd.DataFrame(all_crosses)
    if len(df) == 0:
        print("No crosses found.")
        return

    print(f"\n{'='*70}")
    print(f"AGGREGATE RESULTS — {len(results)} days, {len(df)} total s60 crosses")
    print(f"{'='*70}")

    fired = df[df['action'].str.startswith('FIRE')]
    skipped = df[~df['action'].str.startswith('FIRE')]

    print(f"\nSignals FIRED: {len(fired)}")
    if len(fired) > 0:
        oc = fired['outcome'].value_counts()
        total_fwd = len(fired[fired['outcome'].isin(['TP','FP','FLAT'])])
        tp_n = oc.get('TP',0); fp_n = oc.get('FP',0); fl_n = oc.get('FLAT',0)
        print(f"  TP={tp_n}  FP={fp_n}  FLAT={fl_n}  NO_FWD={oc.get('NO_FWD',0)}")
        if tp_n+fp_n > 0:
            print(f"  Precision (excl flat): {100*tp_n/(tp_n+fp_n):.1f}%")

    missed = skipped[skipped['outcome'].isin(['MISSED_BULL','MISSED_BEAR'])]
    print(f"\nMISSED real moves: {len(missed)}")
    if len(missed) > 0:
        print(f"  MISSED_BULL={len(missed[missed['outcome']=='MISSED_BULL'])}  "
              f"MISSED_BEAR={len(missed[missed['outcome']=='MISSED_BEAR'])}")

    # ── missed: breakdown by skip reason ────────────────────────────────────
    print(f"\nMISSED signals — why were they blocked?")
    reason_counts = missed['reason'].value_counts()
    for r, c in reason_counts.items():
        fwd_mean = missed[missed['reason']==r]['fwd60'].mean()
        print(f"  {c:>3}x  '{r}'  avg_fwd60={fwd_mean:+.0f}")

    # ── FP: breakdown by skip reason ────────────────────────────────────────
    fp_df = fired[fired['outcome']=='FP']
    if len(fp_df) > 0:
        print(f"\nFALSE POSITIVES — what caused them?")
        for _, row in fp_df.iterrows():
            print(f"  {row['date']} {row['ts'].strftime('%H:%M')}  {row['cross']}  "
                  f"action={row['action']}  fwd60={row['fwd60']:+.0f}  "
                  f"reason={row['reason']}")

    # ── cross type breakdown ─────────────────────────────────────────────────
    print(f"\nPerformance by cross type:")
    for ct in ['↑20','↑80','↓80','↓20']:
        sub = df[df['cross']==ct]
        f_sub = sub[sub['action'].str.startswith('FIRE')]
        tp_n = (f_sub['outcome']=='TP').sum()
        fp_n = (f_sub['outcome']=='FP').sum()
        ms_n = (sub['outcome'].isin(['MISSED_BULL','MISSED_BEAR'])).sum()
        print(f"  {ct}:  fired={len(f_sub)}  TP={tp_n}  FP={fp_n}  missed={ms_n}")

    # ── DTE breakdown ────────────────────────────────────────────────────────
    print(f"\nPerformance by DTE:")
    for dte_val in sorted(df['dte'].dropna().unique()):
        sub = df[df['dte']==dte_val]
        f_sub = sub[sub['action'].str.startswith('FIRE')]
        tp_n = (f_sub['outcome']=='TP').sum()
        fp_n = (f_sub['outcome']=='FP').sum()
        ms_n = (sub['outcome'].isin(['MISSED_BULL','MISSED_BEAR'])).sum()
        print(f"  DTE={dte_val:.0f}:  crosses={len(sub)}  fired={len(f_sub)}  "
              f"TP={tp_n}  FP={fp_n}  missed={ms_n}")

    # ── time-of-day breakdown for misses ─────────────────────────────────────
    print(f"\nMISSED signals by time bucket:")
    missed['hour'] = missed['ts'].dt.hour
    missed['bucket'] = pd.cut(missed['ts'].dt.hour*60 + missed['ts'].dt.minute,
                               bins=[555,600,660,720,780,840,900,930],
                               labels=['09:15-10:00','10:00-11:00','11:00-12:00',
                                       '12:00-13:00','13:00-14:00','14:00-15:00','15:00+'])
    bc = missed['bucket'].value_counts().sort_index()
    for b, c in bc.items():
        print(f"  {b}: {c} missed")

    # ── eod_skew impact on signal quality ───────────────────────────────────
    print(f"\nPrior-day iv_skew impact (bear signals only):")
    bear_fired = fired[fired['action'].str.contains('BEAR')]
    if len(bear_fired) > 0:
        hi_sk = bear_fired[bear_fired['eod_skew'] > 2.0]
        lo_sk = bear_fired[bear_fired['eod_skew'] <= 2.0]
        for lbl, sub in [('eod_skew>2.0', hi_sk), ('eod_skew<=2.0', lo_sk)]:
            tp_n = (sub['outcome']=='TP').sum()
            fp_n = (sub['outcome']=='FP').sum()
            if tp_n+fp_n > 0:
                print(f"  {lbl}: n={len(sub)}  precision={100*tp_n/(tp_n+fp_n):.1f}%")

    # ── save detailed log ────────────────────────────────────────────────────
    df.to_csv(os.path.join(OUT_DIR, 'self_eval_crosses.csv'), index=False)
    summary = [{
        'date':    r['date'],
        'prior':   r['prior'],
        'move':    r['move'],
        'range':   r['range'],
        'dte':     r['dte'],
        'eod_s60': r['eod_s60'],
        'eod_s40': r['eod_s40'],
        'eod_skew':r['eod_skew'],
        'n_cross': len(r['crosses']),
        'n_fired': sum(1 for c in r['crosses'] if c['action'].startswith('FIRE')),
        'tp':      sum(1 for c in r['crosses'] if c['outcome']=='TP'),
        'fp':      sum(1 for c in r['crosses'] if c['outcome']=='FP'),
        'missed':  sum(1 for c in r['crosses'] if c['outcome'] in ('MISSED_BULL','MISSED_BEAR')),
    } for r in results]
    pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, 'self_eval_summary.csv'), index=False)
    print(f"\nDetailed logs saved to research/outputs/")

if __name__ == '__main__':
    run_all()
