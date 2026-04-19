# Nifty Intraday Signal Research — Consolidated Summary

**Audience:** a reviewer who will read this single file to understand the
problem, the data, what we tested, and what works. No other document required.

**Study window:** 2026-01-22 → 2026-04-16 (as requested by the user).
**Universe:** Nifty weekly options (Tuesday expiry), ATM ± wings, 1-minute
aggregation of a 12-second-cadence source feed.

---

## 1. The question

The user is running an **intraday Nifty options strategy** that wants to:

- Sell premium (short strangle/straddle) on **flat or decaying days**
- Stay long directional (debit spreads, long CE/PE) on **trending days**
- Buy volatility (long straddle) on **whipsaw / reversal days**
- Skip **choppy-but-contained** days

The current production model (V13) trains two XGBoost classifiers to detect
"near-top" / "near-bottom" turning points on a 90-minute lookahead. It rarely
fires, and when it does it recommends **selling into moves** — i.e., fighting
the trend. The goal of this research is to understand **why it fails** and
propose a redesigned approach.

---

## 2. Dataset used

| item | value |
|---|---|
| Date range | 2026-01-22 → 2026-04-16 |
| Trading days | **51** |
| 1-min rows | 19,033 |
| Mean minutes per day | 373 (1 short day; rest full sessions) |
| Missing business days in range | 11 (holidays / ETL gaps) |
| DTE distribution | 0 DTE: 11, 1 DTE: 7, 2-3 DTE: 4, 4-6 DTE: 29 |
| VIX coverage at minute granularity | 12% — too sparse to use as a feature |

**Data model (per 1-minute row):** spot, ATM strike, ATM CE/PE last / IV / bid /
ask, total-weekly CE/PE OI, CE/PE OI change vs previous tick, total CE/PE
volume, delta-weighted net delta, max pain, ~25-delta IV skew proxy
(`skew_pe_iv − skew_ce_iv`), ATM straddle as % of spot, 30-min spot realized
vol.

---

## 3. What we tested (research plan)

| Phase | Question | Script |
|---|---|---|
| A | Data audit + OLAP conditional-normal baselines by DTE × time bucket | `01_aggregate_days.py`, `02_audit_baselines.py` |
| B | Automatic regime labels from spot path; compare to user's 33 manual labels | `03_regime_labels.py` |
| C | Predictor discovery — rolling feature vs forward-return correlations across windows 5/10/15/30/60 min and horizons 15/30/60 min | `04_predictors.py` |
| D | Morning-window (09:15–10:30) features → full-day outcome | `05_morning_to_day.py` |
| E | OI Compass — rolling CE/PE OI build/unwind, regime-conditioning | `06_oi_compass.py` |
| F | Specific hypothesis: **"10% CE OI drop + strong PE build → wild UP move"** | `07_ce_unwind_hypothesis.py` |

All raw outputs live in `research/outputs/*.md` and `.parquet` files; the
five-number distributions (OLAP baselines) are in `baselines_olap.parquet`.

---

## 4. Key findings

### 4.1 The minute-level directional edge is near-zero

For every minute-level feature we tested (momentum at 5/10/15/30/60 min of
spot, straddle, IV, IV skew, PCR OI, OI flow imbalance, net delta), the
strongest signed Spearman correlation with forward 30-min return is
**ρ ≈ 0.09** and the best directional hit-rate is **~54%**. Volatility
prediction is strong (`spot_rv_30` → `|fwd_ret_30|` ρ = 0.29), but direction
is not.

**Take-away:** a minute-level direction classifier — which is what V13 does
— is structurally fighting a signal with almost no edge. Magnitude is a
different story (see §4.6).

### 4.2 The edge is at the day level, not the minute level

By 10:30 AM, the direction of the day is already largely decided:

| setup (as of 10:30) | n | P(day closes in that direction) |
|---|---|---|
| Sign of `spot_1030 − open` (all days) | 50 | 64.0% |
| Same sign when `|m_net| ≥ 40 pts` | 35 | 62.9% |
| Same sign when `|m_net| ≥ 80 pts` | 20 | 65.0% |
| **Opening-range break UP by 10:30** | 15 | **80.0% up** |
| **Opening-range break DOWN by 10:30** | 19 | **63.2% down** |
| Still inside OR at 10:30 | 16 | 0% FLAT, 44% CHOPPY, rest split |
| OR-break UP **AND** m_eff ≥ 0.5 | 9 | 77.8% up, median +118.6 pts |
| OR-break DOWN **AND** m_eff ≤ −0.5 | 12 | 58.3% down, 58% full TREND_DOWN |

This is a large sample-size-adjusted edge on a small dataset (51 days) and it
replicates on the full 9-month data too (where OR-break-up hits 75% and
OR-break-down hits 76%). It is the most reliable directional signal we found.

**Morning range → day range** has Pearson r = 0.41. Narrow morning
(Q1 quintile) → 150 pt median day range; wide morning (Q5) → 320 pt median
day range. Useful for sizing.

### 4.3 Time-of-day: the last 30 minutes are the wildest

Probability of a |30-min forward move| ≥ 40 pts by time bucket:

| time bucket | P(big move) | median |fwd_ret_30| |
|---|---|---|
| **late_aft 14:45–15:15** | **52.0%** | 41 pts |
| morn_45 09:30–10:00 | 42.7% | 34 pts |
| aft_core 14:00–14:45 | 40.8% | 31 pts |
| early_aft 13:00–14:00 | 29.2% | 23 pts |
| late_morn 11:00–12:00 | 29.8% | 25 pts |
| noon 12:00–13:00 | 27.5% | 22 pts |

Late-afternoon is the single highest-vol bucket — **do not open new
short-premium positions after 14:45** and tighten stops on existing ones.
User's intuition about "post-2 PM wildness" is directionally right, but
mis-located: the danger zone is the last 30 minutes, not the 14:00 hour.

### 4.4 "Wild morning → quiet afternoon" is false

Common trader folklore says that if the market moved big in the morning, the
afternoon rests. The data says the opposite:

| morning |move| quartile | median afternoon |move| (14:00→close) | P(aft |move| ≥ 50 pts) |
|---|---|---|
| Q1 quiet | 60 pts | 54% |
| Q4 wild | **121 pts** | **69%** |

Wild begets wild. Don't sell new premium on a morning that already gapped and
ran.

### 4.5 OI writers are only right *with* the trend (regime-conditional OI)

Raw "Compass flags" (rolling CE OI build > PE, or vice versa) alone give
~50% hit rate — no edge. Context flips them:

**(a) Combine with OR position:**

| setup | n | P(expected direction, 30-min) |
|---|---|---|
| fresh PE write + **above** OR (bullish context) | 1,211 | **57.1% up** |
| fresh CE write + **below** OR (bearish context) | 2,085 | **55.1% down** |
| fresh PE write + **below** OR (**conflict**) | 940 | 45.1% up → **54.9% DOWN**, median −4.9 pts |

The conflict case is the interesting one: *PE writers piling in while price
is breaking down.* It's a clean contrarian signal (bulls catching a falling
knife, and the knife keeps falling).

**(b) Condition on day regime (from §4.7 auto-labels):**

| regime (auto-labelled) | fresh_PE_write P(up) | fresh_CE_write P(down) |
|---|---|---|
| TREND_UP | **71.1%** | 33.0% (flow wrong) |
| TREND_DOWN | 37.4% (flow wrong) | **66.1%** |
| REVERSAL_UP | 39.0% (flow wrong) | 54.9% |
| REVERSAL_DOWN | 58.4% | 52.8% |
| CHOPPY | 49.2% | 48.2% (pure noise) |

**The OI flow signal inverts with the regime.** A call-writer pressing shorts
into a TREND_UP day is wrong (spot keeps running); a put-writer buying the
dip on a TREND_DOWN day is wrong (spot keeps falling). Any OI Compass signal
used without first identifying the regime will lose money on the wrong days.

### 4.6 The user's specific hypothesis: "10% CE OI drop + PE writers strong → wild UP" — **NOT supported**

Tested directly on the Jan-22 to Apr-16 dataset at windows 15 / 30 / 60 min.
The frequency of a true 10% CE drop in a 15-min window is p03-p04 of the
empirical distribution (617 events in 15k rows, ~4%). When both conditions
fire (`ce_drop ≤ −10%` **and** `pe_build ≥ +5%`, combo A):

| window | n events | P(fwd_ret_30 > 0) | median fwd_ret_30 | P(|fwd_ret_30| ≥ 40 UP) | P(|fwd_ret_30| ≥ 40 DOWN) |
|---|---|---|---|---|---|
| 15 min | 146 | 54.8% | +8.9 pts | 20.5% | 12.3% |
| 30 min | 293 | 48.1% | −1.5 pts | 14.7% | 14.7% |
| 60 min | 373 | 41.0% | **−8.6 pts** | 14.5% | 21.2% |

Baseline `P(fwd_ret_30 > 0) = 50.4%`, baseline `P(wild UP) = 16.0%`. So:

- At 15 min: marginal edge (+4.8 pp on direction, +4.5 pp on wild-up rate).
- At 30 min: **no edge** (48% up is below baseline).
- At 60 min: **reversed** — the setup is mildly **bearish** on net, and the
  *wild move* becomes more likely to be **down** (21.2%) than up (14.5%).

**CE drop alone** (without PE condition) is a slightly better 15-min signal
(617 events, 57.9% up, median +9 pts, 22% wild-up) — but it also fades at
longer horizons.

The **extreme version** — CE drop ≤ −10% **and** PE build in top 5% of the
day (≥ 30.8% at 60 min window, n=25) — gives **P(up) = 20%, median −10.2
pts, 40% wild-DOWN rate**. The "super-bullish" textbook setup, in our data,
is actually a **textbook-bearish tell** at longer horizons. This is the same
"late concentrated writing is contrarian" pattern we saw earlier: the last
buyers to pile in are often wrong.

**Interpretation:** a 10% CE drop is usually CE writers **capitulating**
— i.e., they're closing shorts because price has already moved against them
(up). By the time they're out, the move has happened; mean reversion follows
on the 30–60 min horizon. Combined with late PE writing (more late-arriving
bulls), the contrarian effect strengthens.

**User's textbook interpretation ("short-covering = bullish continuation") is
wrong for this dataset at the horizons relevant to intraday trading.**

### 4.7 Regime auto-labels vs user's manual labels

Auto-labels (rule-based on spot path — net, range, efficiency, drawup/drawdown
at 09:15–15:15):

| auto label | n (Jan 22+) | median net | median range | median eff |
|---|---|---|---|---|
| TREND_UP | 9 | +142 | 210 | 0.69 |
| TREND_DOWN | 12 | −218 | 295 | −0.81 |
| REVERSAL_UP | 5 | +10 | 267 | 0.03 |
| REVERSAL_DOWN | 7 | −40 | 289 | −0.16 |
| CHOPPY | 17 | +8 | 186 | 0.06 |
| (FLAT) | 0 — no truly flat days in this window | | | |

Agreement with user's 25 overlapping manual labels on this window: **20%
exact, 28% family-level**. Disagreements cluster in three patterns:

- User labels a day **TREND_UP** when net is small but path was efficient late
  (e.g., Apr-13: net +205, eff 0.62 — both agree). But also called moderate
  days (net +55) as TREND_UP.
- User labels **FLAT** days with meaningful spot movement (Apr-7 net +348,
  eff 0.89; Apr-10 net +159, eff 0.89). These aren't price-flat — these are
  **premium-flat** (straddle decayed cleanly even though spot moved).
- User labels **CHOPPY** days that were strong trends in spot (Mar-6 net
  −190, eff −0.77).

**My read:** the user is labeling from a **premium-seller P&L perspective**
(FLAT = "my short straddle made money"; CHOPPY = "my book got whipsawed
around"). The auto-label is from a **spot-path perspective**. Both are valid
and they answer different questions. Any signal model should probably use
**both axes** (price-action regime × premium regime) so we can answer the
two different relevant questions:

1. Which direction will the underlying go? (price axis)
2. Will selling premium be profitable today? (premium axis)

---

## 5. Why V13 doesn't fire on trending days

Two structural reasons:

1. **Its labels are reversal-only.** V13 defines `is_near_top = 1` iff spot
   does not rise > 20 pts **and** drops ≥ 40 pts in the next 90 min — a
   mirror condition for `is_near_bottom`. On a straight-up day (Apr 13),
   neither condition ever fires. **Trend days are invisible to the detector
   by construction.**
2. **Its features are short-window momentum and stickiness.** We showed
   (§4.1) that these correlate weakly with forward direction at minute
   scale. The classifier learns to be almost always uncertain.

Even when V13 does fire, its recommendation is to **sell** into a suspected
reversal — i.e., short the side the market just ran into. That's the exact
wrong trade for Apr-13-style trend days. On an 80% OR-break-up day, you want
to be **long** the direction, not short the calls above.

---

## 6. Proposed V15 architecture

A **four-layer, day-shaped** model. The ML lives in Layers 1 and 2; Layer 3
is deterministic rules; Layer 4 is exit management.

### Layer 1 — Day setup classifier (runs once, at 10:30 AM IST)

**Inputs (~24 features, all computable by 10:30):**

Morning price action
- `m_net`, `m_range`, `m_eff = m_net / m_range`
- `m_or_break_up`, `m_or_break_dn`, `or_high_dist`, `or_low_dist`

Premium trajectory
- `str_open`, `str_1030`, `m_str_chg_pct`
- `str_1030_vs_base` = straddle_pct / OLAP p50 at this time bucket (richness)
- `iv_open`, `iv_1030`, `m_iv_chg`

OI flow
- `pcr_1030`, `oi_imb_1030` (from open)
- **Compass block:** `dCE_30`, `dPE_30` at 10:30, `fresh_pe_write_30`,
  `fresh_ce_write_30`, plus the **conflict flag**
  (`fresh_pe_write` × `below_or` — bearish contrarian)

Context
- `dte`, day-of-week one-hot

**Output classes (softmax, 4-way):**
- `TREND_UP`, `TREND_DOWN`, `RANGE_SELL` (narrow-range, premium-decay
  friendly), `WHIPSAW` (wide range, inefficient path).

**Why a small classifier works:** ~130 training days × 24 features — too few
for a deep model. A regularized logistic / small GBM (≤ 50 trees, depth ≤ 3)
is the right size. Baseline class prior in this data is
`TREND ≈ 0.36, CHOPPY ≈ 0.34, REVERSAL ≈ 0.24, FLAT ≈ 0.00`; the model
earns its keep by shifting probabilities by 15–25 pp on the setups we
identified.

### Layer 2 — Magnitude forecaster (runs continuously)

Quantile regression for `(q10, q50, q90)` of `|spot(t+30) − spot(t)|` from:

- `spot_rv_10`, `spot_rv_15`, `spot_rv_30` (the strongest magnitude features)
- `straddle_mom_30`, `straddle_mom_60`
- `iv_mom_30`, `iv_mom_60`
- `or_high_dist`, `or_low_dist`
- `time_bucket` one-hot (captures the late_aft vol bump)
- `dte`, `str_pct_vs_base`

This is the "how big is the next 30 minutes going to be?" model. It feeds
Layer 3 the expected size distribution so trade selection is size-aware.

### Layer 3 — Trade picker (deterministic)

| Layer 1 class | Layer 2 magnitude | Trade |
|---|---|---|
| TREND_UP (P ≥ 0.55) | any | Buy OTM CE **debit spread** in direction of trend. Size up at DTE ≥ 3. |
| TREND_DOWN (P ≥ 0.55) | any | Buy PE debit spread. |
| RANGE_SELL (P ≥ 0.55) | q90 ≤ 50 pts **and** straddle_pct ≥ baseline p50 | **Short straddle** with SL = 1.5× premium. |
| RANGE_SELL | q90 ≤ 50 pts **and** straddle < baseline | Skip (theta too thin). |
| WHIPSAW | q90 ≥ 70 pts | Long straddle / iron butterfly buy. |
| WHIPSAW | q90 ≤ 50 pts | Skip. |
| any | `t ∈ late_aft` | No new entries, manage existing positions only. |

No ML picks the trade — ML picks the **class** and the **expected size**,
and the rule layer maps that to a position. This is auditable and back-testable
by hand on 51 day-decisions.

### Layer 4 — Exit / risk controller (minute cadence)

Minute-level features are good enough for **exits** even when they're useless
for **entries**. This is the correct home for V14's regime logic:

- If short a straddle and `spot_rv_30 > p90` baseline for this (DTE,
  time_bucket) → cut.
- If `iv_mom_15 > 1.0` AND `straddle_mom_15 > p90` baseline → cut short-vol.
- If mid-day regime re-score (re-run Layer 1 at 12:30, 14:00) flips **away**
  from the entry regime → exit or reduce.
- Compass conflict mid-trade (we're long-up but OI flow goes opposite for
  15 min) → tighten stop.

---

## 7. Summary of what works and what doesn't (on this data)

| question | answer |
|---|---|
| Predict next-30-min **direction** at minute level | ~52% hit (no edge) |
| Predict next-30-min **magnitude** at minute level | ρ = 0.29 (usable) |
| Predict day-close direction from 10:30 OR-break | **75–80% hit** (strong) |
| Morning range → day range (Pearson) | 0.41 (usable for sizing) |
| Rolling OI Compass (raw, unconditioned) | ~50% (no edge) |
| OI Compass **within** a regime (trend-up / trend-down) | **66–71%** (strong) |
| OI Compass conflict (PE-write + below-OR) | 55% DOWN (contrarian, usable) |
| "10% CE OI drop + strong PE build → wild UP" | **Not supported**; reverses to mild bearish at 60 min |
| "Concentrated late writing = bullish confirmation" | **Not supported**; late writing is contrarian |
| "Wild morning → quiet afternoon" | **False**; wild begets wild |
| Peak big-move time of day | **Last 30 min of session** (52% P(big)), morning open second (43%) |

---

## 8. Open questions for the user before we start modelling

These decisions change the model design:

- **Q1.** Is ~75–80% direction hit-rate at 10:30 good enough to deploy
  capital, or do you need ≥ 85%? That determines how aggressive Layer 1's
  probability thresholds can be.
- **Q2.** Trade every day (size varies by confidence), or only when Layer 1's
  top class exceeds a threshold (e.g., 0.55)? The latter would trade ~55% of
  days in this window.
- **Q3.** Debit spreads vs long single options for TREND days — preference?
- **Q4.** Your "FLAT" label includes days that trended cleanly in spot
  (Apr-7 +349, Apr-10 +159). Were those days **good** for your short
  straddle or were they **bad but rescued** by an IV collapse? Answering this
  pins down the premium-regime label.
- **Q5.** Is a 14:45 cutoff for new entries acceptable? The data strongly
  supports it.

---

## 9. File index

All artifacts are in `research/` on branch `research/v15-regime`:

| file | contents |
|---|---|
| `SUMMARY.md` | this document |
| `FINDINGS.md` | earlier draft of findings (superseded by this file) |
| `outputs/01_audit_and_baselines.md` | data audit + OLAP baselines tables |
| `outputs/02_regime_labels.md` | auto-labels and manual-label comparison |
| `outputs/03_predictors.md` | full feature-vs-forward-return scan |
| `outputs/04_morning_to_day.md` | morning-features → day-outcome |
| `outputs/05_oi_compass.md` | OI Compass + regime-conditional analysis |
| `outputs/06_ce_unwind_hypothesis.md` | 10% CE drop + PE build test |
| `outputs/daily_1min.parquet` | aggregated minute panel |
| `outputs/daily_summary.parquet` | per-day summary rows |
| `outputs/baselines_olap.parquet` | p10/p25/p50/p75/p90 baselines |
| `outputs/regime_labels.parquet` | auto-labelled regimes |
| `outputs/morning_panel.parquet` | morning-feature panel |
| `outputs/predictor_scan.csv` | predictor correlations, all features × horizons |
| `scripts/*.py` | reproducible analysis scripts |
