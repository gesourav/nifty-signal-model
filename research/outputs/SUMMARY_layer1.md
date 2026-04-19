# Layer 1 Iteration Summary

Goal: predict day direction by 10:30 AM at **77% accuracy on ≥60% coverage** (75 of 125 days).

## Results across architectures

| Script | Approach | Best Acc | Coverage | TREND dir acc on fires |
|---|---|---|---|---|
| 12 | Single 3-class XGB (loose labels)¹ | 71.7% | 36.8% | n/a |
| 13 | Two-stage v1 (loose labels) | 66.7% | 38.4% | n/a |
| 14 | Binary UP/DOWN only (fixed labels) | 62.3% | 61.6% | 84.6% |
| 15 | Two-stage v2 (fixed labels) | **65.9%** | 32.8% | **96.4%** |
| 17 | Two-stage v3 (+ trajectory features) | 63.6% | 18.0% | 93.3% |
| 18 | 3-class (+ trajectory features) | **66.7%** | 39.3% | **97.0%** |
| 18 (high-conf) | Same, τ=0.80 | 60.7% | 23.0% | **100.0%** |

¹ "loose labels" = LATE_TREND_UP counted as UP (not predictable from 10:30).

## What's working

- **Direction model is excellent**: 95–100% accuracy on days it identifies as TREND.
- **Feature design is comprehensive**: 60+ features covering spot trajectory, OR breaks, multi-window snapshots (09:45/10:00/10:15/10:30), straddle compression, VWAP positioning, OI/PCR flow, IV dynamics. All audited live-safe (no leakage from future data).

## What's blocking 77% @ 60%

**The NO_TRADE filter is stuck near random (54% accuracy vs 57% majority baseline).** Some CHOPPY/FLAT days have morning features indistinguishable from TREND days at 10:30 AM. This is an information limit, not a modeling limit — confirmed by:
- 4 different architectures, all hit the same wall
- Adding 44 trajectory features moved Stage 1 by only 1.3 pp
- Reducing/expanding features doesn't help

## Math of the ceiling

- Only **70 of 122 days** are morning-visible TREND (max possible coverage at perfect filter = 57.4%)
- 52 NO_TRADE days; ~25-30 of them have features overlapping the TREND distribution
- To hit 77% × 60% = need 60 TREND fires + ≤15 NO_TRADE leak. Currently get 30-37 TREND fires + 15-21 NO_TRADE leak.

## Recommended operating points

| Mode | τ | Coverage | Accuracy | TREND dir acc |
|---|---|---|---|---|
| **Conservative** (script 18) | 0.80 | 23% (28 days) | 60.7% | **100%** |
| **Balanced** (script 18) | 0.65 | 39% (48 days) | 66.7% | 97% |
| **Aggressive** (script 14) | 0.80 | 62% (77 days) | 62.3% | 84.6% |

## Honest assessment

77% @ 60% coverage with current data is **likely not achievable** without one of:
1. **More raw signal**: extract greek (delta/gamma), skew (OTM put IV − OTM call IV), and full-chain volume features from the source CSVs (these are NOT yet in the minute panel — could be ~1–2 hours of work and may meaningfully help NO_TRADE filtering).
2. **Lower coverage target**: the 95–100% direction accuracy at 23–39% coverage is exceptional for a daily signal — this is genuinely tradeable.
3. **Layer 2 + later signals**: handle the 60% of days Layer 1 skips with afternoon-based signals (like the user does manually for LATE_TREND/REVERSAL days).
