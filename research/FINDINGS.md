# V15 Research — Findings & Proposed Architecture

Branch: `research/v15-regime`
Dataset: 138 trading days, 2025-07-25 → 2026-04-16, ~49,400 minute rows
Source: `/algo_trading/daily_data/all_intraday_data/*_nifty_iv_data.csv`
Companion outputs:
- `research/outputs/01_audit_and_baselines.md`
- `research/outputs/02_regime_labels.md`
- `research/outputs/03_predictors.md`
- `research/outputs/04_morning_to_day.md`
- `research/outputs/05_oi_compass.md`
- parquet artifacts in `research/outputs/`

---

## 1. Headline insights

### 1.1 The minute-level directional edge is ~zero, but the day-level edge is large

| horizon | best signed Spearman vs fwd-return | hit rate |
|---|---|---|
| 15 min | 0.045 (`iv_mom_60`) | 51.1% |
| 30 min | 0.062 (`or_low_dist`) | 52.9% |
| 60 min | 0.076 (`or_low_dist`) | 53.7% |
| **Full day from 10:30** | **~0.60** | **70–76%** |

**Implication:** the current V13 model is trying to do the hardest possible thing — call turning points minute-by-minute. It should instead work at **the day level with a confirmation-by-10:30 setup** and use minute-level features only for triggering and risk management.

### 1.2 Magnitude IS predictable even at minute level

- `spot_rv_30` → `|fwd_ret_30|` has Spearman ρ = **0.31**
- `straddle_mom_60` → `|fwd_ret_30|` has Spearman ρ = **0.15**
- Top-decile of `spot_rv_30` has **1.82×** the median absolute forward return vs baseline

So: **predict magnitude first, direction second**. Direction only in context (morning setup, OR break, OI imbalance).

### 1.3 The user's time-of-day intuition is partly wrong

User's hunch: *"wild moves come after 2 PM or mid-day"*.

Data, P(|forward 30-min move| ≥ 40 pts) by time bucket:

| bucket | P(big move) |
|---|---|
| late_aft (14:45–15:15) | **41.2%** ← highest |
| morn_45  (09:30–10:00) | 30.4% |
| aft_core (14:00–14:45) | 28.7% |
| late_morn (11:00–12:00) | 18.5% |
| noon (12:00–13:00) | 17.6% |

So the *peak* is **the last 30 minutes of trade**, not 2 PM. 09:30–10:00 is a close second. The 12:00–13:00 zone is the quiet pocket. **Don't sell premium into the last 30 minutes** and **don't initiate fresh sells after a wild morning** (see §1.4).

### 1.4 "Wild morning → quiet afternoon" is a myth

| morning |move| quartile | median afternoon (14:00→close) |move| | P(afternoon ≥ 50 pts) |
|---|---|---|
| Q1 quiet | 32.1 | 38% |
| Q4 wild | **54.4** | **53%** |

Wild begets wild. No mean-reversion edge inside the day.

---

## 2. What the OLAP baseline tells us

Straddle as % of spot (p50) by DTE × time bucket:

| DTE | open | morn_mid | noon | aft_core | close |
|---|---|---|---|---|---|
| 0 | 0.40% | 0.39% | 0.29% | 0.20% | 0.08% |
| 1 | 0.57% | 0.62% | 0.58% | 0.55% | 0.53% |
| 2–3 | 0.86% | 0.88% | 0.83% | 0.78% | 0.75% |
| 4–6 | 1.02% | 0.97% | 0.93% | 0.91% | 0.94% |

Normal-day ATM straddle at 09:15 is ~1% of spot at 4–6 DTE, collapsing to 0.08% on expiry day close. A live day's `straddle_pct / baseline_p50` is the **cleanest single "richness" metric** — >1.3 means the market is pricing big moves; <0.8 means it's pricing calm. This beats raw VIX (which is mostly missing in our data anyway — 95% of minutes have no intraday VIX; only Jan 19, 2026 onwards is covered).

Spot 30-min realized vol p50:
- Open window (09:15–10:00): 8–10 pts
- Mid-session (11–13:00): 4.5–6 pts
- Close (15:15–15:29): 5–8 pts

So a minute in the morning where `spot_rv_30 > 12` is genuinely abnormal; at noon, even `rv_30 = 8` is already p75+.

---

## 3. Where the real signals are

### 3.1 Direction (day-level, as-of 10:30 AM)

All tested on **~136 days**:

| setup | n | P(day closes in that direction) |
|---|---|---|
| OR-break UP by 10:30 (spot > open-15-min high) | 40 | **75.0% up** |
| OR-break DN by 10:30 | 49 | **75.5% down** |
| OR-break UP **AND** m_eff ≥ 0.5 (efficient trend) | 27 | **74.1% up**, 51.9% full TREND_UP |
| OR-break DN **AND** m_eff ≤ −0.5 | 33 | **75.8% down**, 48.5% full TREND_DOWN |
| Still inside OR at 10:30 | 47 | 36% CHOPPY, only 11% FLAT — direction undefined |

Just the **sign of `(spot_1030 − open)`** gives 70.6% same-sign as close-vs-open over all 136 days, rising to 76.5% when |morning move| ≥ 80 pts.

### 3.2 Magnitude (day range)

`Pearson(morning_range, day_range) = 0.61`. Morning-range quintile → median day range:

| m_range quintile | median day range | P(TREND) | P(FLAT) | P(CHOPPY) |
|---|---|---|---|---|
| Q1 narrow | 100 pts | 29% | 32% | 32% |
| Q3 | 175 pts | 52% | 0% | 19% |
| Q5 wide | 290 pts | 48% | 0% | 22% |

Narrow morning = legitimate sell-premium candidate. Anything Q3+ has basically zero probability of a FLAT day.

### 3.3 Open-interest flow at 10:30 — counter-intuitive but real

OI-imbalance bin (`(PE_chg – CE_chg) / |PE_chg|+|CE_chg|` from 09:15 to 10:30):

| bin | med day_net | P(day up) | P(TREND) |
|---|---|---|---|
| CE_heavy (call writing) | **−94 pts** | 24% | 62% |
| PE_tilt (put writing > call) | **+65 pts** | 68% | 44% |

**Put writers = bullish; call writers = bearish.** This is textbook and it's working in our data. A useful addition to the OR-break signal.

### 3.4 OI Compass — raw flags are weak, but context changes everything

The "Compass" view of rolling ΔOI by side (dCE_W, dPE_W over W=15/30/60 min) is
surprisingly weak **on its own**:

| flag (raw) | n | P(expected direction, 30-min) |
|---|---|---|
| fresh_PE_write_30 (bullish) | 8,468 | 51.7% |
| fresh_CE_write_30 (bearish) | 11,068 | 51.2% |
| fresh_PE_unwind_30 (bearish) | 9,636 | 51.6% |

Essentially coin-flip. But three conditioning tricks lift it sharply:

**(a) Combine with opening-range position (context):**

| setup | n | P(expected dir) | median fwd_ret_30 |
|---|---|---|---|
| fresh_PE_write_30 **above** OR high | 3,832 | **56.6% up** | +3.8 pts |
| fresh_CE_write_30 **below** OR low | 5,273 | 52.9% down | −2.0 pts |
| fresh_PE_write_30 **below** OR low (conflict) | 2,456 | 44.3% up → **55.7% DOWN** | −4.7 pts |

The conflict case (bullish OI flow while price breaks down) is a clean **contrarian** setup — PE writers catching a falling knife, and the knife keeps falling.

**(b) Condition on day regime (auto-label from Phase C):**

| regime | fresh_PE_write P(up) | fresh_CE_write P(down) |
|---|---|---|
| TREND_UP | **68.5%** | 31.5% (i.e., 68.5% up — OI flow wrong) |
| TREND_DOWN | 36.6% (i.e., 63.4% **down**) | **62.5%** |
| FLAT | 54.6% | 48.3% |
| REVERSAL_UP | 43.9% | 53.7% |
| CHOPPY | 47.9% | 51.3% |

**The OI flow signal inverts with the regime.** On trend-up days, PE writers are right (confirming) and CE writers are wrong (fighting). On trend-down days, CE writers are right and PE writers are wrong. On CHOPPY days it's pure noise. This is the strongest regime-conditional signal in the whole dataset.

**(c) "Concentrated late writing" — a contrarian tell:**
When PE writing happens so fast that the last 15 min accounts for ≥ 50% of the day's PE build (n=61 events):

- median fwd_ret_30 = **−11.6 pts**
- P(up) = only 34.4%

Late-frenzied PE writing after spot has already rallied is a fade signal. (CE-side version is neutral — only 50.4% down — so this asymmetry matters: the *late* writers on the PE side are systematically wrong, likely late-arriving bulls).

### 3.5 DTE conditioning

DTE 3–5 are the "prime trend" days: ~60% TREND rate, 200pt+ median day range. DTE 6 and DTE 0 have a higher FLAT rate (16% and 6% respectively) — seller-friendlier on average.

---

## 4. Why V13 doesn't fire on trending days

Two structural reasons:

1. **Labels are "reversal-only".** V13 defines `is_near_top = 1` iff spot doesn't rise >20 pts AND drops ≥40 pts in next 90 min. A straight-up day (Apr 13) never hits `is_near_top`. By construction, trend days are invisible.
2. **Selected features are short-window momentum and stickiness.** These features correlate weakly with forward direction at minute scale (§1.1). The classifier learns to be almost always uncertain.

Even if V13 fired, it would recommend **selling** into a reversal — i.e., fighting a trend that just established. That's exactly the wrong trade for an Apr-13-style trend day, where the right trade is to **stay long the direction** (debit spread, outright long call, or at minimum: avoid selling the side the market is running toward).

---

## 5. Auto-regime labels vs your manual labels

Auto-labels (price-action only) on 136 days:

| auto label | n | median net | median eff | median range |
|---|---|---|---|---|
| TREND_UP | 27 | +134 | 0.67 | 186 |
| TREND_DOWN | 32 | −179 | −0.80 | 225 |
| REVERSAL_UP | 12 | −27 | −0.10 | 258 |
| REVERSAL_DOWN | 11 | −23 | −0.14 | 267 |
| CHOPPY | 47 | +4 | 0.03 | 139 |
| FLAT | 9 | −6 | −0.21 | 57 |

Agreement with your 25 overlapping manual labels: **20% exact, 28% family-level**. Disagreements split into three buckets:

- Days you called **TREND_UP** that were mildly positive with volatility around the path (e.g., Mar-4 net +55, eff 0.19; Mar-24 net +1.8, range 423). The algorithm needed stronger eff/size to fire.
- Days you called **FLAT** that had directional drift we labeled TREND (e.g., Apr-7 net +349, eff 0.89; Apr-10 net +159, eff 0.89). Your FLAT seems to describe **premium behavior** (straddle decayed cleanly) rather than spot behavior.
- Days you called **CHOPPY** that were clearly trending in price (e.g., Mar-6 net −190, eff −0.77). Again reads like an options-book perspective: "we got chopped around even though it trended".

My read: **you are labeling from a premium seller's P&L perspective**, and I am labeling from a pure spot-path perspective. Both are valid — they answer different questions. For a signal model we probably want **both**, because the price-action label tells us what happened and the premium-behavior label tells us whether the strategy would have worked.

**Proposal for Phase E:** add a second label axis — `premium_regime ∈ {DECAY_GOOD, DECAY_BAD, VEGA_EXPANSION, WHIPSAW}` — derived from intraday path of ATM straddle vs its baseline. Train/evaluate against both.

---

## 6. Proposed V15 architecture

A **three-layer, day-shaped** model, trained on daily objects (not minute rows).

### Layer 1 — Day setup classifier (runs 10:30 AM)

**Inputs (~24 features), all computable by 10:30:**
- `m_net`, `m_range`, `m_eff` (morning price behavior)
- `m_or_break_up`, `m_or_break_dn`, `or_high_dist`, `or_low_dist` (context vs OR)
- `str_open`, `str_1030`, `m_str_chg_pct` (premium trajectory)
- `str_1030_vs_base` = straddle_pct / OLAP p50 at 10:30 (richness flag)
- `iv_open`, `iv_1030`, `m_iv_chg`
- `pcr_1030`, `oi_imb` (OI flow from open)
- **Compass block:** `dCE_30`, `dPE_30`, `fresh_pe_write_30`, `fresh_ce_write_30`,
  `oi_flow_above_or` (PE-write flag × `above_or`), `oi_flow_conflict`
  (PE-write flag × `below_or` — the contrarian bearish tell from §3.4(a))
- `dte`, day-of-week one-hot

**Outputs:** softmax over 4 day types
- `TREND_UP` / `TREND_DOWN`
- `RANGE_SELL` (narrow range, premium-rich or decay-friendly)
- `WHIPSAW` (wide range, inefficient path)

**Why a small classifier works:** ~130 training days × 20 features needs a regularized linear/logistic model or a tiny gradient-boosted tree (≤50 trees, depth ≤3). Class prior should dominate early; the model earns its keep by shifting probabilities by 10–20 pp on the good setups identified in §3.

Target calibrated P(TREND_UP | OR-break-UP ∧ m_eff ≥ 0.5) ≈ 0.55–0.65 (baseline over all days is 0.20).

### Layer 2 — Magnitude forecaster (runs continuously)

A quantile regressor (LightGBM with quantile loss, or GradientBoosting with `loss='quantile'`) predicting `(q10, q50, q90)` of `|spot(t+30) − spot(t)|` from:
- `spot_rv_10/15/30`
- `straddle_mom_30/60`
- `iv_mom_30/60`
- `or_high_dist`, `or_low_dist`
- `time_bucket` one-hot (captures the late-aft vol bump)
- `dte`, `str_pct_vs_base`

This is the "how big will the next 30 minutes be" model. It drives whether we're **selling** premium (low predicted magnitude + rich straddle) or **buying** (high predicted magnitude + cheap straddle).

### Layer 3 — Trade picker (rule layer)

Given Layer 1 output `P(day_type)` and Layer 2 quantile forecast, pick a trade:

| day type (Layer 1) | magnitude regime (Layer 2) | trade |
|---|---|---|
| TREND_UP | any | **Buy 1–2 OTM CE debit spread** (or long ATM CE) in direction of the trend. Size by DTE — larger at DTE ≥ 3. |
| TREND_DOWN | any | Buy PE debit spread. |
| RANGE_SELL | q90 ≤ 50 pts, straddle ≥ baseline ×1.0 | **Short straddle** sized to SL = 1.5× premium. Exit if q90 forecast jumps above 60 or OR breaks. |
| RANGE_SELL | q90 ≤ 50 pts, straddle < baseline | Skip (theta too thin). |
| WHIPSAW | q90 ≥ 70 pts | **Long straddle** or iron butterfly buy — pay theta, collect realised vol. |
| WHIPSAW | q90 ≤ 50 pts | Skip. Inside range + no vol = no trade. |
| any | `t ∈ late_aft` | No new entries; manage existing positions only. |

This rule layer is **deterministic and auditable** — no ML picks the trade, ML only picks the day/magnitude class. Back-testing that boils down to 136 daily decisions, one per day, which we can validate by hand.

### Layer 4 — Intraday risk/exit

Minute-level features are good enough for **exits** even when they're useless for **entries**:
- If we're short a straddle and `spot_rv_30` moves above `p90(time_bucket, dte)` baseline → cut.
- If `iv_mom_15 > 1.0` AND `straddle_mom_15 > baseline p90` → cut short-vol legs.
- If net delta of book (after live spot move) crosses ±0.15 of the ATM delta → re-hedge or exit.
- **Compass conflict exit:** if we're long the OR-break direction and OI flow
  suddenly goes *opposite* (e.g., long-up with fresh CE writing > fresh PE
  writing over last 15 min, and spot has stalled) → tighten stop. The regime
  probability from Layer 1 should be re-scored mid-day and any flip away from
  the entry regime triggers an exit or at minimum a position reduction.

This is the V14 regime logic's correct home: not as an entry filter (where it suppresses good signals), but as a **live exit condition** plus a **mid-day regime re-classifier** that feeds into Layer 3's trade picker.

---

## 7. Recommended next steps (for your review, before modelling)

1. **Confirm the architecture split** — day-level entry, minute-level exit — before we invest in model training.
2. **Decide on the second label axis** (`premium_regime`). I propose rule-based labels from straddle trajectory vs baseline:
   - `DECAY_GOOD`: straddle ends ≤ 0.7× baseline, no intraday spike > 1.2× baseline.
   - `VEGA_EXPANSION`: straddle ends ≥ 1.2× baseline **and** IV rose ≥ 0.5pt.
   - `WHIPSAW`: straddle oscillated (max/min > 1.3) without ending expanded.
   - `DECAY_BAD`: straddle ended high but IV flat — spot ran too far.
3. **Re-label your 33 manual days with this dual-axis scheme** so we can audit agreement on the premium axis separately.
4. **Training plan:**
   - Layer 1: logistic/GBM on 130 days, 5-fold time-series CV, 20 features.
   - Layer 2: quantile GBM on ~40k minute rows, grouped by date for CV.
5. **Walk-forward validation window:** train on Jul 2025 – Jan 2026, validate on Feb–Apr 2026 (~40 days). Refit monthly in production.
6. **What to drop from V13:** the `tp_lookahead_minutes`, `tp_tolerance_pts`, `tp_reversal_pts` label logic; the mean-voting + cooldown; the 12-feature MI selection pipeline. None of those solve the real problem.
7. **What to keep from V14:** the baseline parquet infrastructure, the idea of a regime wrapper — but move it from gatekeeper to exit controller.

---

## 8. Open questions for you

- **Q1.** Is the ~75% direction hit-rate at 10:30 good enough to drive real trades, or do you need ≥ 80% before deploying capital? That changes how aggressive Layer 1's thresholds can be.
- **Q2.** Do you want to trade on **every** day (size varies by confidence) or only when Layer 1's top-class probability exceeds a threshold (say 0.55)? The latter would have traded ~60 of 136 days.
- **Q3.** Debit spreads vs long options for TREND days — any preference from a capital / pain-tolerance perspective? Affects what we optimise for in Layer 2.
- **Q4.** Your "FLAT" label includes days that trended cleanly in price (Apr 7 +349, Apr 10 +159). Were those days a *good experience* for your sold straddle, or were they *bad* and you simply got lucky that IV collapsed faster than spot ran? Answering this pins down the `premium_regime` definition.
- **Q5.** Is a 14:45 cutoff for new entries acceptable to you? That's where the data says new longs or shorts face the worst reward/risk.
