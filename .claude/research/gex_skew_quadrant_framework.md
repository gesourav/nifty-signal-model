# GEX × Skew Four-Quadrant Framework
_Source: article shared by user, 2026-04-30_

## Core Insight

GEX and skew measure two different things and must be read together:
- **GEX (Gamma Exposure)**: what market makers must DO mechanically to stay hedged
- **Skew**: what traders FEEL might happen (fear premium in puts vs calls)

When they agree → normal. When they disagree → the disagreement IS the signal.
Skew tends to lead GEX — markets feel the tail before they structurally express it.

## The Four Quadrants

```
              Normal Skew     Steep Skew
Positive GEX    A: SAFE         B: TRAP
Negative GEX    D: STEALTH      C: CRASH
```

### A: Positive GEX + Normal Skew → SAFE
- Dealers stabilise every move AND no hidden fear in puts
- Iron condors work, theta decays cleanly, both wings equally protected
- "What I see is what I get. The stability is real."

### B: Positive GEX + Steep Skew → TRAP
- Chain LOOKS stable (positive GEX) but put IV elevated = smart money hedging
- When shock arrives: vanna consumes the stabilising buffer fast
- The GEX cushion halves exactly when you need it most
- "The market is whispering a warning the structural number isn't hearing"
- **Action**: No symmetric structures. Short call spread only (not puts). Or stay out.
- **Examples**: pre-budget, election weeks, geopolitical flare-ups

### C: Negative GEX + Steep Skew → CRASH SETUP
- Dealers amplify moves AND put demand is real and self-reinforcing
- Cycle: small selloff → dealer selling (neg GEX) → lower spot → more put buying
  → more dealer selling → crash accelerates
- **Action**: Avoid all short premium. Long puts, long vol. Capital preservation.

### D: Negative GEX + Normal Skew → STEALTH RISK
- Chain amplifies but nobody is pricing it in (complacency)
- Rarest quadrant. Appears after long calm periods. First surprise hits hard.
- **Action**: Reduce size. Watch for catalyst. Cheap convexity.

## How to Compute

**GEX sign**: 
- GEX_CE = sum(gamma × OI × spot) for all CE strikes
- GEX_PE = sum(gamma × OI × spot) for all PE strikes
- Net GEX = GEX_CE - GEX_PE
- Positive = dealers net long gamma (stabilising), Negative = dealers net short (amplifying)

**Skew steepness**:
- Use 25-delta put IV minus 25-delta call IV
- Or approximate: OTM put IV (100pts OTM) minus OTM call IV (100pts OTM)
- Steep: >3% difference. Normal: <1.5%. Mid: 1.5–3%.

**Vanna-adjusted GEX** (advanced):
- If vanna-adj GEX is half of regular GEX → skew is steepening → moving toward B
- Signals the stabilising buffer is fragile even if raw GEX is positive

## Relevance to Regime Engine

This framework directly explains our V1/V2 failure modes:

**BEARISH false breaks (V1 40% accuracy) = Scenario B trap**:
- BEARISH signal fires → but positive GEX is stabilising the market
- Market LOOKS like it should fall (pe_av_5m > 0.70) but dealers are buying dips
- The gap-down-and-bounce pattern IS Scenario B: positive GEX absorbs the fear spike
- Our iv_skew filter (iv_skew >= 1.2) partially captures this, but GEX sign is the 
  correct structural discriminator

**BULLISH crashes (avg_move = -26 pts) = Scenario C entries**:
- BULLISH signal fires on crash days with NEGATIVE GEX
- Negative GEX means dealers amplify downward moves — the "bull" move gets crushed
- Recovery candles in a crash day trigger ce_av_5m > 0.70 but the environment is 
  structurally hostile to any bull move sustaining
- Article says "avoid all short premium" in Scenario C = never fire BULLISH in Scenario C

## Integration Plan for Regime Engine

Add to `compute_minute_panel`:
```python
# Net GEX (sign only needed for regime classification)
ce_gex = (ce['gamma'] * ce['oi'] * spot).sum()
pe_gex = (pe['gamma'] * pe['oi'] * spot).sum()
net_gex = ce_gex - pe_gex   # positive = stabilising
```

Add to `get_open_features`:
```python
# Classify quadrant at open using avg net_gex and iv_skew from 9:15–9:30
gex_sign = 'POS' if net_gex_open > 0 else 'NEG'
skew_regime = 'STEEP' if iv_skew_open > 3 else 'NORMAL'  # iv_skew in % pts
quadrant = f'{gex_sign}_{skew_regime}'   # A=POS_NORMAL, B=POS_STEEP, C=NEG_STEEP, D=NEG_NORMAL
```

Entry gate modifications:
- Scenario A (POS_NORMAL): both BULLISH and BEARISH allowed with normal thresholds
- Scenario B (POS_STEEP): suppress BEARISH (market will stabilise), BULLISH OK
- Scenario C (NEG_STEEP): suppress BULLISH (crash regime), BEARISH OK with iv_skew filter
- Scenario D (NEG_NORMAL): both allowed but raise ce_av_5m threshold to 0.80

## Notes / Caveats

- Our iv_skew is currently OI-weighted PE IV minus CE IV across the whole chain,
  not the article's 25-delta measure. Close enough for classification purposes.
- Our existing BEAR_IV_SKEW_MIN = 1.2 filter already proxies for "is it Scenario B or C?"
  (steep skew = C = genuine bear; normal skew = B = trap). The GEX sign adds the 
  second dimension to correctly handle Scenario D (neg GEX + normal skew = stealth).
- GEX sign is more stable than raw value; even computing it at open and using it as 
  a fixed daily context (not per-minute) would add meaningful signal.
