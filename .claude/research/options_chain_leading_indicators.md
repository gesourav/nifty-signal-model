# Options Chain Leading Indicator Research
**Analyzed:** Apr 13, 15, 16, 17, 20, 21, 22, 23, 24, 28, 29 (11 days, Apr 2026)
**Status:** Broad validation complete. Reliability map and model improvement recommendations below.

---

## The 5 Core Signals + 1 New Candidate

```python
ce_av      = (ce.last_price > ce.average_price).mean()          # fraction of CE strikes above VWAP
pe_av      = (pe.last_price > pe.average_price).mean()          # fraction of PE strikes above VWAP
iv_skew    = pe_wIV - ce_wIV                                    # OI-weighted IV difference
pcpr       = sum(pe.last_price * pe.oi) / sum(ce.last_price * ce.oi)
straddle_pct = (atm_ce + atm_pe) / spot * 100

# New candidate (see section below): VWAP distance spread
ce['vd'] = (ce['last_price'] - ce['average_price']) / ce['average_price']
pe['vd'] = (pe['last_price'] - pe['average_price']) / pe['average_price']
ce_wt = (ce['vd'] * ce['oi']).sum() / ce['oi'].sum()   # OI-weighted CE distance from VWAP
pe_wt = (pe['vd'] * pe['oi']).sum() / pe['oi'].sum()   # OI-weighted PE distance from VWAP
spread_vd = ce_wt - pe_wt   # positive = bull conviction, negative = bear conviction
```

---

## Reliability Map (11-day validation)

| Date | Day type | ce_av correct? | pe_av correct? | iv_skew signal | pcpr signal | Verdict |
|------|----------|---------------|---------------|----------------|-------------|---------|
| Apr 17 | Uptrend (clean) | ✅ 1.00 sustained | ✅ 0.00 sustained | ✅ compressing | ✅ < 1.0 | STRONG |
| Apr 21 | Uptrend (noisy open) | ✅ after ~5 min | ✅ after ~5 min | ✅ compressing | ✅ < 1.0 | GOOD |
| Apr 29 | Uptrend 6DTE | ✅ clean | ✅ clean | ✅ compressing | n/a | STRONG |
| Apr 28 | Uptrend expiry | ✅ instant | ✅ instant | ✅ fast collapse | n/a | STRONG |
| Apr 13 | Uptrend post-crash | ⚠️ lagged 25 min | ⚠️ lagged | ❌ INVERTED open | ❌ extreme 8.9x | CONDITIONAL |
| Apr 20 | Volatile (4 flips) | ✅ tracked each flip | ✅ tracked | ✅ confirmed | ✅ matched | EXCELLENT |
| Apr 24 | Downtrend | ✅ 0.00 all day | ✅ 1.00 all day | ✅ sustained positive | ✅ > 1.0 | STRONG |
| Apr 16 | Downtrend (false rally) | ✅ VWAP correct | ✅ VWAP correct | ✅ sustained | ❌ wrong direction | VWAP ONLY |
| Apr 22 | Rangebound + early fall | ⚠️ false start at 9:15 | ⚠️ | ⚠️ noisy | partial | WEAK |
| Apr 23 | Rangebound multi-swing | ⚠️ flips match phases | ⚠️ | no compression | no clear | WEAK |
| Apr 15 | Tight rangebound | ❌ 22 flips in day | ❌ | low and noisy | no | FAILS |

**Signal reliability ranking:** `ce_av / pe_av` > `iv_skew trend` > `pcpr`

---

## Critical Finding 1: VWAP signals track correctly but need 3-candle confirmation

On all trending days, the `ce_av` / `pe_av` flip is valid — but acting on a single candle creates false signals.
- Apr 22: ce=1.00 at 9:15 → ce=0.00 at 9:20 (5-minute false start, loss if acted on)
- Apr 20: each flip sustained 3+ candles before next reversal
- **Rule: require ce_av > 0.70 OR pe_av > 0.70 for 3 consecutive candles before signaling**

---

## Critical Finding 2: pcpr is DTE-sensitive — use with caution

| Condition | pcpr behavior | Reliability |
|-----------|---------------|-------------|
| Expiry day (0 DTE) bearish→bullish | Collapses from 2.7 to 0.77 instantly | HIGH |
| Multi-DTE bearish day (Apr 24, 4 DTE) | > 1.0 sustained | HIGH |
| Multi-DTE downtrend (Apr 16, 5 DTE) | Stays < 1.0 despite bearish VWAP | LOW |
| Post-crash conditions (Apr 13) | 8.9x at open — unusable | INVALID |

pcpr depends on the absolute level of CE OI × premium across all strikes. When there's heavy deep-ITM CE OI from a prior trend, the denominator inflates even in a bearish day. **Do not use pcpr alone — always cross-check with ce_av/pe_av.**

---

## Critical Finding 3: iv_skew can INVERT in post-crash conditions

Apr 13 open: iv_skew = **-7.68** (CE wIV was 28.3% vs PE wIV 20.6%). CEs more expensive than PEs — opposite of normal fear structure. This was the day after the Liberation Day/crash recovery. Any iv_skew-based logic would fire backwards.
- Guard: if `abs(iv_skew) > 6` at open OR if `ce_wIV > pe_wIV`, treat iv_skew as unreliable for that session.

---

## Critical Finding 4: Rangebound days have 3 identifying signatures

1. **High flip frequency:** ce_av crosses 0.5 more than 4 times in first 90 minutes
2. **Low iv_skew magnitude:** stays 2.0–3.5 without compressing below 2.0 or expanding above 5.0
3. **Narrow spot range:** < 100 pts in the first 45 minutes

When all 3 are true → suppress signals. Rangebound days do NOT have a clear options-side setup.

---

## Pattern: Regime Flip = Intraday Signal (from Apr 20 validation)

The volatile April 20 day (4 regime changes) shows that ce_av/pe_av flips ARE the intraday signal:

| Time | Event | ce_av | pe_av | Signal |
|------|-------|-------|-------|--------|
| 9:15 | Bear open | 0.00 | 1.00 | BEAR |
| 9:18 | Spot jumps 26 pts | 1.00 | 0.04 | BULL FLIP (3 min!) |
| 9:33–9:42 | Spot falls 70 pts | 0.89→0.00 | 0.20→0.77 | BEAR FLIP forming |
| 9:45 | Bear confirmed | 0.00 | 1.00 | BEAR CONFIRMED |
| 10:03 | Spot bounces | 1.00 | 0.02 | BULL FLIP |
| sustained | Hours of rally | 1.00 | 0.00 | BULL SUSTAINED |

The flips happen within 3–6 minutes of the spot move. Not predictive, but **confirmatory within one 5-minute bar**, which is actionable.

---

## Bottom / Top Rejection Patterns

### Bottom rejection in a bull day (Apr 29, 9:23)
- Spot dips to new low → pe_av spikes to 1.00 briefly
- If pe_av CANNOT sustain > 0.50 for 2+ candles → bear failed → bounce incoming
- ce_av recovers to 1.00 within 2–3 candles = confirmed

### "Failed CE spike" in a downtrend bounce (Apr 24, 10:02–10:13)
- Spot bounces 37 pts → ce_av goes to 0.35 max (never to 0.70+)
- pe_av never drops below 0.95
- pcpr touches 1.02 but returns > 1.0 immediately
- These low-amplitude signals = counter-trend bounce, do NOT switch regime

### Amplitude threshold for real vs fake regime shift:
- Real: ce_av reaches **> 0.70** within 3 candles of flip and sustains
- Fake: ce_av peaks at **0.35–0.60** and reverts within 2 candles

---

## Pre-Top / Pre-Breakdown Warning (Apr 29 top at 12:40)

Leading by 30–90 min:
1. iv_skew stops compressing, starts creeping up while **spot is flat** (silent signal)
2. pcpr bottom forms and starts rising
3. pe_av first non-zero print: 0.032 → 0.084 → 0.232 over 3–4 candles
4. Confirmed: pe_av > 0.15 for 2+ candles + pcpr > 0.95

---

## Expiry Day Behavior (faster and more extreme)

| Feature | 0 DTE (Apr 28) | 4–6 DTE |
|---------|----------------|---------|
| Straddle_pct | 0.35–0.50% | 1.4–1.7% |
| Skew compression speed | 3–10 min | 15–30 min |
| Signal flip speed | Near-instant | 5–15 min |
| pcpr swing range | 0.63–2.70 | 0.54–1.55 |

---

## Model Improvement Recommendations

### Problem
Current model fires once at 10:30. Misses: intraday regime changes, early trend setups, exit signals.

### Proposed Architecture: Continuous Regime State Machine

**State:** `{BULL, BEAR, MIXED}` — updated every minute

**Score computation (per minute):**
```python
ce_av_5m   = ce_av.rolling(5).mean()      # smooth over 5 candles
pe_av_5m   = pe_av.rolling(5).mean()

bull_signal = (ce_av_5m > 0.70) and (pe_av_5m < 0.20)
bear_signal = (ce_av_5m < 0.20) and (pe_av_5m > 0.70)
```

**State transitions (with hysteresis — require N=3 consecutive candles):**
```
MIXED → BULL : bull_signal True for 3 consecutive candles
MIXED → BEAR : bear_signal True for 3 consecutive candles
BULL  → MIXED: ce_av_5m drops below 0.50 for 3 candles
BEAR  → MIXED: pe_av_5m drops below 0.50 for 3 candles
```

**Signal suppression (rangebound filter):**
```python
flip_count_30m = count of ce_av direction changes in last 30 min
spot_range_30m = spot.rolling(30).max() - spot.rolling(30).min()
rangebound = (flip_count_30m >= 4) OR (spot_range_30m < 80)
if rangebound: suppress all signals
```

**Signal emission rules:**
- ENTRY_SELL_CE: state transitions to BEAR + spot dropped 60+ pts from last signal + NOT rangebound
- ENTRY_SELL_PE: state transitions to BULL + spot moved 60+ pts from last signal + NOT rangebound
- EXIT: opposite state transition (BEAR→MIXED or BEAR→BULL = exit SELL CE)
- Minimum 45-min gap between signals (existing cooldown)

### New Features to Add
1. `ce_av_5m`: rolling 5-min mean of ce_av (primary signal)
2. `pe_av_5m`: rolling 5-min mean of pe_av (primary signal)
3. `flip_count_30m`: # of ce_av > 0.5 / < 0.5 crossings in last 30 min (rangebound detector)
4. `spot_range_30m`: rolling 30-min spot range (rangebound detector)
5. `iv_skew_15m_slope`: linear regression slope of iv_skew over 15 min (negative = bullish setup forming)
6. `straddle_pct_15m_slope`: falling while spot flat = IV crush = directional move imminent
7. `spread_vd`: OI-weighted CE VWAP distance minus OI-weighted PE VWAP distance (continuous conviction score — see dedicated section above)
8. `spread_vd_slope`: 5-min rolling slope of spread_vd — **turning negative in BULL state = early exhaustion warning (5-20 min lead on top)**
9. `ce_deep_otm_vd`: VWAP distance of deep OTM CE strikes only — most sensitive leading indicator within the spread_vd family

### Features to DROP or Demote
- Raw `ce_av` / `pe_av` without smoothing — too noisy (single-candle spikes)
- `pcpr` as primary signal — DTE-dependent, unreliable on multi-DTE downtrend days
- Single 10:30 snapshot — replace with continuous regime

### What NOT to Chase
- Counter-trend bounces in downtrend days: ce_av peak < 0.65, quick reversion → ignore
- First-candle signals without 3-candle confirmation: Apr 22 shows this is dangerous
- Intraday micro-moves < 60 pts: rangebound noise

---

## VWAP Distance Feature: spread_vd (New Candidate Signal)

### Definition

For each minute, compute each option strike's normalized distance from its session VWAP, OI-weight across all CE strikes and all PE strikes, then take the difference:

```python
def compute_vd(df):
    rows = []
    for ts, grp in df.groupby(pd.Grouper(key='Timestamp', freq='1min')):
        spot = grp['underlying_price'].iloc[-1]
        ce = grp[grp['type']=='CE'].copy()
        pe = grp[grp['type']=='PE'].copy()
        ce['vd'] = (ce['last_price'] - ce['average_price']) / ce['average_price']
        pe['vd'] = (pe['last_price'] - pe['average_price']) / pe['average_price']
        # Moneyness buckets: CE distance = strike - spot, PE distance = spot - strike
        ce['bucket'] = pd.cut(ce['strike'] - spot,
            bins=[-9999,-300,-100,100,300,9999], labels=['deep_itm','itm','atm','otm','deep_otm'])
        pe['bucket'] = pd.cut(spot - pe['strike'],
            bins=[-9999,-300,-100,100,300,9999], labels=['deep_itm','itm','atm','otm','deep_otm'])
        row = {'Timestamp': ts, 'spot': spot}
        for b in ['deep_itm','itm','atm','otm','deep_otm']:
            row[f'ce_{b}_vd'] = ce[ce['bucket']==b]['vd'].mean()
            row[f'pe_{b}_vd'] = pe[pe['bucket']==b]['vd'].mean()
        ce_wt = (ce['vd']*ce['oi']).sum() / ce['oi'].sum()
        pe_wt = (pe['vd']*pe['oi']).sum() / pe['oi'].sum()
        row['spread_vd'] = ce_wt - pe_wt
        rows.append(row)
    df_out = pd.DataFrame(rows).set_index('Timestamp')
    df_out['spread_vd_5m'] = df_out['spread_vd'].rolling(5).mean()
    df_out['spread_vd_slope'] = df_out['spread_vd_5m'].diff(5)
    return df_out
```

### Key Properties

- **Range**: -1.0 to +1.0 approximately. Bull day open ~+0.10 to +0.20, sustains +0.40 to +0.70 at trend peak. Bear day open ~-0.15 to -0.25.
- **Continuous**: Unlike binary ce_av/pe_av, shows gradual degradation of conviction.
- **OI-weighted**: Skews toward strikes where market participants are most concentrated.

### Moneyness Bucket Sensitivity

- `ce_deep_otm_vd`: Most sensitive, first to decline before exhaustion. Speculative OTM buyers stop adding to positions before ATM hedgers.
- `ce_atm_vd` / `pe_atm_vd`: Slower to move, cleaner signal (less noise), confirm bucket signal.
- `pe_deep_otm_vd`: Symmetric sensitivity on bearish days.

### Validated Findings

#### Apr 29 (Uptrend, 6 DTE) — top detection
- 9:23 pullback: spread_vd dipped to -0.1425 for only 1-2 candles then recovered to +0.0204 by 9:26 → **minor pullback correctly NOT flagged as reversal**
- 12:35: spread_vd peaked at **0.6850** — spot peak was at 12:40. **5-minute lead on spot top.**
- ce_deep_otm_vd showed degradation from 12:20 onwards — **20 min before spot peak.**
- Decline was gradual over 60+ minutes — not a single-candle spike.

#### Apr 24 (Downtrend, 4 DTE) — bear day validation
- Open: spread_vd = -0.19, immediate strong bear confirmation
- Intraday low: spread_vd = -0.69
- 10:02–10:13 bounce (37 pt spot move): spread_vd recovered only to -0.11 — **never crossed zero**, never gave bull signal
- Sustained negative all day. No false positives.

#### Apr 17 (Clean uptrend) — no false exhaustion signals
- spread_vd stayed positive all day through multiple small pullbacks
- No false exhaustion signal during normal intraday corrections — important: would not have caused premature exits on a trending day.

#### Apr 20 (Volatile, 4 regime flips) — tracked all flips
| Time | Event | spread_vd |
|------|-------|-----------|
| 9:15 | Bear open | -0.2983 |
| 9:18–9:25 | Sharp bull flip | +0.5764 (peak) |
| 9:33–9:45 | Bear reversal | -0.3303 |
| 10:03+ | Bull recovery | +0.50+ by 10:09 |

Tracked all 4 regime flips correctly with amplitude showing conviction strength.

### Honest Assessment: Is spread_vd Additive?

**Yes, additive — but not redundant or transformative.**

| Use case | ce_av/pe_av alone | spread_vd adds |
|----------|-------------------|----------------|
| Confirming trend day at open | Correct within 1-2 min | Same speed, more graded |
| Distinguishing pullback vs reversal | Works but binary | 5-10 min earlier warning via slope degradation |
| Exit signal at trend top | Lags 10-15 min | 5-min lead (peaks before spot) |
| Volatile multi-flip day | Correct but binary | Shows conviction amplitude |
| Rangebound day | Noisy | Similarly noisy (not a solution) |

**Lead time on top:** 5 min from spread_vd peak to spot peak (Apr 29 validated). More meaningful: ce_deep_otm_vd starts declining ~20 min before top, but it's noisy at the bucket level.

**Bottom line:** spread_vd should be added as feature #7 in the proposed state machine. It provides a continuous conviction score where ce_av/pe_av give binary regime. The `spread_vd_slope` (5-min rolling slope turning negative while still in BULL state) is the most actionable sub-feature for early top/exhaustion detection.

---

## Unresolved / Need More Data

- [ ] Post-crash iv_skew inversion (Apr 13): how many days does this persist? Rule: skip first 30 min if iv_skew at open is inverted
- [ ] Sideways after big trend (Apr 21: sideways after 11:15 with ce_av oscillating 0.42–0.68): unclear exit threshold
- [ ] Monthly expiry week behavior (different than weekly)
- [ ] Apr 27 missing from data — appears to be non-trading (verify)

---

*Last updated: 2026-04-29. 11 validation dates across uptrend, downtrend, volatile, rangebound regimes. spread_vd feature added and validated across 4 days.*
