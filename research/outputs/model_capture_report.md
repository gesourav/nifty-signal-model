# Combined Model — Big Move Capture Report

**Model**: Stochastic + Options combined decision tree (depth=4)  
**Universe**: 498 total 2-min s60 crosses, Jan-Apr 2026  
**Target**: moves >= 150pts in signal direction within 180 min  

## Summary

| | Count | % of 59 big moves |
|--|--|--|
| Captured | 46 | 78.0% |
| Missed   | 13 | 22.0% |
| Total big moves | 59 | -- |

| Metric | Old R8 rule | Combined tree |
|--------|-------------|---------------|
| Big moves captured | 28/59 (47%) | **46/59 (78%)** |
| Precision | 20.4% | **34%** |
| Recall | 47.5% | **78%** |
| F1 | 0.29 | **0.47** |

---

## Captured Moves (46)

| Date | Time | Dir | Move (pts) | s9 | s14 | s40 | prior_s60 | strad_z | ce_av_3m | spread_vd | Quad-A | Panic |
|------|------|-----|------------|-----|-----|-----|-----------|---------|----------|-----------|--------|-------|
| 2026-01-08 | 09:36 | DN | **173** | 91 | 95 | 97 | 10 | -0.51 | 0.96 | 0.26 | Y | - |
| 2026-01-08 | 10:08 | DN | **168** | 100 | 100 | 89 | 10 | -0.54 | 0.96 | 0.27 | Y | - |
| 2026-01-12 | 12:26 | UP | **155** | 100 | 100 | 100 | 13 | 0.00 | 0.97 | 1.05 | Y | - |
| 2026-01-22 | 10:25 | DN | **173** | 97 | 97 | 31 | 44 | 0.08 | 1.00 | 0.18 | Y | - |
| 2026-01-23 | 11:07 | DN | **226** | 97 | 99 | 87 | 5 | -0.06 | 0.98 | 0.22 | Y | - |
| 2026-01-23 | 11:19 | DN | **223** | 58 | 58 | 69 | 5 | -0.11 | 0.99 | 0.26 | Y | - |
| 2026-01-23 | 13:07 | DN | **158** | 97 | 98 | 89 | 5 | -0.19 | 0.99 | 0.47 | Y | - |
| 2026-01-27 | 14:15 | UP | **208** | 74 | 68 | 26 | 15 | -0.55 | 0.05 | -0.21 | - | - |
| 2026-01-27 | 14:37 | UP | **200** | 96 | 89 | 30 | 15 | -0.67 | 0.05 | -0.08 | - | - |
| 2026-01-29 | 10:59 | UP | **195** | 97 | 97 | 83 | 97 | 0.98 | 0.98 | 0.02 | Y | - |
| 2026-02-01 | 11:25 | DN | **648** | 93 | 69 | 51 | 29 | 2.26 | 0.12 | -0.15 | Y | - |
| 2026-02-01 | 11:55 | DN | **548** | 78 | 78 | 87 | 29 | 2.01 | 0.98 | 0.33 | Y | - |
| 2026-02-01 | 14:59 | DN | **189** | 93 | 93 | 96 | 29 | 1.71 | 0.97 | 1.10 | - | - |
| 2026-02-19 | 09:37 | DN | **220** | 99 | 98 | 65 | 5 | -0.19 | 1.00 | 0.33 | - | - |
| 2026-02-19 | 10:09 | DN | **214** | 50 | 63 | 85 | 5 | -0.18 | 0.99 | 0.23 | - | - |
| 2026-02-19 | 13:57 | DN | **176** | 96 | 96 | 90 | 5 | 0.15 | 1.00 | 0.85 | - | - |
| 2026-02-19 | 14:43 | DN | **150** | 77 | 88 | 86 | 5 | 0.11 | 1.00 | 0.97 | - | - |
| 2026-02-25 | 12:27 | DN | **158** | 89 | 89 | 88 | 10 | 0.06 | 1.00 | 0.07 | Y | - |
| 2026-02-27 | 14:17 | DN | **176** | 85 | 68 | 28 | 18 | -0.30 | 0.40 | 0.04 | Y | - |
| 2026-03-02 | 09:53 | DN | **231** | 90 | 53 | 81 | 89 | 1.18 | 0.99 | 0.30 | - | - |
| 2026-03-04 | 12:39 | UP | **214** | 67 | 38 | 30 | 92 | 3.27 | 0.00 | -0.02 | - | Y |
| 2026-03-06 | 12:47 | DN | **165** | 17 | 52 | 80 | 75 | 1.82 | 1.00 | 0.20 | - | - |
| 2026-03-09 | 13:07 | UP | **167** | 84 | 86 | 92 | 9 | 2.29 | 1.00 | 0.32 | - | - |
| 2026-03-11 | 09:41 | DN | **212** | 100 | 100 | 98 | 17 | 2.44 | 1.00 | 0.19 | - | - |
| 2026-03-11 | 12:35 | DN | **157** | 68 | 63 | 73 | 17 | 3.32 | 0.97 | 0.48 | - | Y |
| 2026-03-13 | 11:59 | DN | **242** | 100 | 97 | 33 | 85 | 2.61 | 0.80 | 0.11 | - | Y |
| 2026-03-13 | 12:21 | DN | **187** | 83 | 96 | 90 | 85 | 2.67 | 1.00 | 0.29 | Y | Y |
| 2026-03-16 | 12:09 | UP | **315** | 42 | 42 | 86 | 23 | 1.80 | 0.89 | 0.11 | - | - |
| 2026-03-19 | 13:21 | DN | **251** | 95 | 97 | 97 | 56 | 1.68 | 1.00 | 0.27 | - | - |
| 2026-03-20 | 11:43 | DN | **172** | 100 | 87 | 35 | 68 | 2.54 | 0.54 | -0.07 | - | Y |
| 2026-03-23 | 13:25 | UP | **168** | 87 | 87 | 31 | 14 | 2.84 | 0.04 | -0.36 | - | Y |
| 2026-03-25 | 09:27 | UP | **236** | 99 | 100 | 100 | 24 | 2.52 | 1.00 | 0.16 | - | Y |
| 2026-04-02 | 11:21 | UP | **448** | 9 | 14 | 53 | 3 | 2.73 | 0.00 | -0.12 | - | Y |
| 2026-04-02 | 11:57 | UP | **451** | 86 | 91 | 95 | 3 | 2.68 | 0.91 | 0.06 | - | Y |
| 2026-04-02 | 12:27 | UP | **492** | 83 | 68 | 72 | 3 | 2.66 | 0.96 | 0.08 | - | Y |
| 2026-04-06 | 10:17 | UP | **214** | 100 | 100 | 36 | 87 | 2.40 | 0.96 | 0.12 | Y | - |
| 2026-04-06 | 11:27 | UP | **316** | 75 | 69 | 60 | 87 | 2.28 | 0.02 | -0.06 | Y | - |
| 2026-04-06 | 11:55 | UP | **261** | 93 | 95 | 94 | 87 | 2.27 | 0.98 | 0.18 | - | - |
| 2026-04-06 | 12:53 | UP | **249** | 96 | 96 | 98 | 87 | 2.19 | 0.98 | 0.60 | Y | - |
| 2026-04-16 | 09:43 | DN | **173** | 100 | 79 | 42 | 58 | 0.96 | 1.00 | 0.27 | - | - |
| 2026-04-16 | 11:43 | DN | **158** | 100 | 100 | 99 | 58 | 0.86 | 1.00 | 0.31 | - | - |
| 2026-04-28 | 11:19 | DN | **158** | 92 | 92 | 84 | 24 | -0.45 | 1.00 | 0.08 | - | - |
| 2026-04-29 | 09:29 | UP | **210** | 87 | 90 | 84 | 18 | 1.18 | 1.00 | 0.11 | - | - |
| 2026-04-29 | 13:27 | DN | **166** | 100 | 100 | 33 | 82 | 1.16 | 0.07 | -0.43 | - | - |
| 2026-04-30 | 11:43 | UP | **227** | 78 | 82 | 72 | 1 | 0.99 | 0.96 | -0.16 | - | - |
| 2026-04-30 | 12:15 | UP | **176** | 100 | 100 | 100 | 1 | 0.87 | 0.99 | 0.23 | - | - |

---

## Missed Moves (13)

| Date | Time | Dir | Move (pts) | s9 | s14 | s40 | prior_s60 | strad_z | ce_av_3m | spread_vd | Quad-A | Panic | Why Missed |
|------|------|-----|------------|-----|-----|-----|-----------|---------|----------|-----------|--------|-------|------------|
| 2026-01-12 | 12:10 | UP | **286** | 100 | 100 | 42 | 13 | -0.13 | 0.04 | -0.45 | Y | - | Quad-A (range day) | ce_av weak (0.04) | vd negative (-0.45) |
| 2026-01-13 | 11:48 | DN | **171** | 100 | 95 | 58 | 16 | -0.49 | 0.75 | 0.04 | Y | - | Quad-A (range day) |
| 2026-01-21 | 11:51 | UP | **174** | 85 | 87 | 33 | 5 | 0.68 | 0.22 | -0.27 | - | - | ce_av weak (0.22) | vd negative (-0.27) |
| 2026-01-29 | 12:15 | UP | **171** | 77 | 82 | 79 | 97 | 0.79 | 0.86 | 0.17 | Y | - | Quad-A (range day) |
| 2026-02-20 | 09:33 | UP | **225** | 36 | 36 | 16 | 2 | 0.26 | 0.37 | 0.03 | Y | - | Quad-A (range day) | fresh cross (s9=36) |
| 2026-02-25 | 11:17 | DN | **178** | 88 | 88 | 55 | 10 | 0.11 | 0.95 | -0.04 | Y | - | Quad-A (range day) |
| 2026-03-02 | 14:07 | UP | **167** | 96 | 96 | 73 | 11 | 0.04 | 0.47 | -0.11 | - | - | vd negative (-0.11) |
| 2026-03-16 | 09:59 | DN | **228** | 100 | 73 | 38 | 77 | 1.80 | 0.92 | 0.22 | - | - | mid-range stochs + options ambiguous |
| 2026-03-17 | 12:07 | UP | **226** | 74 | 78 | 31 | 76 | 0.42 | 0.09 | -0.22 | - | - | ce_av weak (0.09) | vd negative (-0.22) |
| 2026-03-17 | 12:35 | UP | **233** | 68 | 40 | 42 | 76 | 0.23 | 0.07 | -0.21 | - | - | ce_av weak (0.07) | vd negative (-0.21) |
| 2026-03-24 | 11:49 | UP | **280** | 87 | 92 | 95 | 8 | 1.03 | 0.75 | 0.19 | - | - | mid-range stochs + options ambiguous |
| 2026-04-09 | 12:25 | DN | **183** | 92 | 92 | 33 | 24 | 1.77 | 0.24 | -0.03 | Y | - | Quad-A (range day) | ce_av weak (0.24) |
| 2026-04-13 | 11:27 | UP | **154** | 68 | 68 | 92 | 87 | 0.36 | 0.85 | 0.72 | - | - | mid-range stochs + options ambiguous |

---

## Patterns in Misses

| Root Cause | Count |
|------------|-------|
| Quad-A (positive GEX + normal skew = model treats as range day) | 6 |
| ce_av_3m_dir < 0.30 (conviction side not bid in options) | 5 |
| spread_vd_dir < -0.10 (options chain pointing OPPOSITE direction) | 5 |
| panic_vol (straddle_z > 2.5) | 0 |
| Fresh cross (s9 < 50 -- stochs barely started) | 1 |

### Key observations

**6 of 13 misses are Quad-A days.** These are structurally range days (positive GEX stabilises moves).
Occasionally the market breaks out anyway -- these are the hardest to catch without adding false signals.

**Mar 17 12:07 and 12:35** -- both UP 226 and 233 pts, both missed. prior_s60=76 (same direction,
not a reversal day), ce_av_3m < 0.10, spread_vd < -0.21. The options chain was firmly bearish while
spot rallied. Genuine options-vs-spot divergence day. Hard to model without overfit.

**Apr 13 11:27** (UP 154pts, smallest of the 59) -- the marginal miss. straddle_z=0.36, all features
moderate. The tree's min_samples_leaf=5 pruning put this in the negative class.

---

## Column Legend

| Column | Meaning |
|--------|---------|
| **s9/s14/s40** | Stochastic values, direction-adjusted (higher = more aligned) |
| **prior_s60** | Prior day EOD s60 direction-adjusted -- < 50 means prior day was opposite = reversal setup |
| **strad_z** | DTE-normalised straddle z-score. 0 = median vol. > 2.5 = panic vol |
| **ce_av_3m** | 3-bar smoothed % of conviction-side strikes above session VWAP. > 0.95 = fully bid |
| **spread_vd** | OI-weighted VWAP distance spread, direction-adjusted. Positive = options confirming signal |
| **Quad-A** | Y = positive GEX + normal iv_skew = structural range day, model suppresses |
| **Panic** | Y = straddle_z > 2.5, vol more than 2.5 std above DTE median |
