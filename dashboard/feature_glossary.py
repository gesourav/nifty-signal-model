"""
Friendly labels + descriptions for every model feature and curated 10:30 signal.

Used by the dashboard backend to attach human-readable metadata to the JSON
response, and by the LLM narrator to give the model context on what each
feature actually measures.
"""

from __future__ import annotations


# ─────────────────────────────────────────────────────────────────────────────
# Curated 10:30 key-signal panel (the small 22-row card on the Signal tab)
# ─────────────────────────────────────────────────────────────────────────────

KEY_SIGNAL_META: dict[str, dict[str, str]] = {
    "spot_at_open": {
        "label": "Spot @ Open (09:15)",
        "desc":  "Nifty spot price at the first tick of the session.",
    },
    "spot_at_1030": {
        "label": "Spot @ 10:30",
        "desc":  "Nifty spot at the 10:30 IST decision time.",
    },
    "morning_net_pts": {
        "label": "Morning Net Move",
        "desc":  "Spot @ 10:30 minus Spot @ Open. Positive = bullish morning, negative = bearish.",
    },
    "morning_range_pts": {
        "label": "Morning Range",
        "desc":  "High − Low of spot from 09:15 to 10:30. Wide range = volatile open.",
    },
    "OR_high (09:30)": {
        "label": "Opening Range High",
        "desc":  "Highest spot in the first 15 min (09:15–09:30). Acts as a key resistance.",
    },
    "OR_low (09:30)": {
        "label": "Opening Range Low",
        "desc":  "Lowest spot in the first 15 min. Key support level.",
    },
    "ORB_break_up": {
        "label": "Broke Above OR High?",
        "desc":  "True if spot at 10:30 is above the Opening Range High — bullish breakout.",
    },
    "ORB_break_down": {
        "label": "Broke Below OR Low?",
        "desc":  "True if spot at 10:30 is below the Opening Range Low — bearish breakdown.",
    },
    "Straddle %_open": {
        "label": "Straddle % at Open",
        "desc":  "ATM (CE+PE) premium as a % of spot at 09:15. Higher = market pricing more volatility.",
    },
    "Straddle %_1030": {
        "label": "Straddle % at 10:30",
        "desc":  "ATM (CE+PE) premium as a % of spot at 10:30.",
    },
    "Straddle change": {
        "label": "Straddle Change",
        "desc":  "% change in straddle from 09:15 to 10:30. Negative = IV/premium crushed (good for sellers).",
    },
    "ATM IV open": {
        "label": "ATM IV @ Open",
        "desc":  "Average implied volatility of ATM CE & PE at open. Higher = expensive options.",
    },
    "ATM IV 10:30": {
        "label": "ATM IV @ 10:30",
        "desc":  "Average implied volatility of ATM CE & PE at 10:30.",
    },
    "PCR-OI open": {
        "label": "PCR (OI) @ Open",
        "desc":  "Put OI / Call OI at open. >1 = more puts written (bullish bias). <1 = more calls written (bearish).",
    },
    "PCR-OI 10:30": {
        "label": "PCR (OI) @ 10:30",
        "desc":  "Put OI / Call OI at 10:30. Direction of change matters more than absolute level.",
    },
    "OI imbalance": {
        "label": "OI Build Imbalance",
        "desc":  "Normalised: (Put OI build − Call OI build) / total. Positive = put-writers more aggressive (bullish).",
    },
    "Net delta change": {
        "label": "Net Delta Change",
        "desc":  "Change in chain-wide net delta from open to 10:30 (in millions). Rising = institutional positioning bullish.",
    },
    "IV skew change": {
        "label": "IV Skew Change",
        "desc":  "Change in (PE IV − CE IV) at OTM strikes. Negative = call IV richer than puts (often bullish).",
    },
    "Vol imbalance": {
        "label": "Volume Imbalance",
        "desc":  "(CE volume − PE volume) / total. Positive = call buyers/sellers more active.",
    },
    "VWAP cross count": {
        "label": "VWAP Crosses (Straddle)",
        "desc":  "How many times the live straddle crossed its VWAP in the morning. High = chop / indecision.",
    },
    "Chop score (eng)": {
        "label": "Chop Score",
        "desc":  "VWAP crosses divided by absolute morning move. High = sideways chop, low = clean trend.",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Model feature glossary (86 features used by layer1_v1.pkl)
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_META: dict[str, dict[str, str]] = {
    # ── Spot trajectory (morning) ─────────────────────────────────────────
    "m_net": {
        "label": "Morning Net Move (pts)",
        "desc":  "Spot at 10:30 minus spot at open. Positive supports UP, negative supports DOWN.",
    },
    "m_range": {
        "label": "Morning Range (pts)",
        "desc":  "High − Low of spot during 09:15–10:30. Wide range = volatile session.",
    },
    "m_eff": {
        "label": "Morning Move Efficiency",
        "desc":  "Net move / range. Near +1 = clean uptrend, near 0 = chop, near −1 = clean downtrend.",
    },
    "abs_m_eff": {
        "label": "|Morning Efficiency|",
        "desc":  "Absolute value of efficiency. High = directional, low = sideways.",
    },
    "spot_slope_morn": {
        "label": "Spot Slope (linear fit)",
        "desc":  "Slope of best-fit line through morning spot. Positive = uptrend.",
    },
    "spot_rv_morn": {
        "label": "Realised Vol (morning)",
        "desc":  "Std dev of minute-to-minute spot returns. High = jumpy.",
    },
    "spot_oscillation": {
        "label": "Spot Oscillation",
        "desc":  "How far spot drifts from its trend line (residual / range). High = noisy chop.",
    },

    # ── Opening Range (ORB) ───────────────────────────────────────────────
    "m_or_break_up": {
        "label": "Broke Above OR High?",
        "desc":  "1 if spot at 10:30 cleared the 09:15–09:30 high. Classic bullish ORB.",
    },
    "m_or_break_dn": {
        "label": "Broke Below OR Low?",
        "desc":  "1 if spot at 10:30 broke below the OR low. Bearish ORB.",
    },
    "or_inside": {
        "label": "Inside Opening Range?",
        "desc":  "1 if spot is still inside the OR (no breakout). Often supports RANGE.",
    },
    "or_break_strength": {
        "label": "ORB Break Strength",
        "desc":  "How far past the OR boundary, in OR-widths. >1 = decisive breakout.",
    },

    # ── Range / net snapshots through morning ─────────────────────────────
    "range_0945": {"label": "Range by 09:45 (pts)",
                   "desc": "Spot range built in the first 30 min."},
    "range_1000": {"label": "Range by 10:00 (pts)",
                   "desc": "Cumulative spot range by 10:00."},
    "range_1015": {"label": "Range by 10:15 (pts)",
                   "desc": "Cumulative spot range by 10:15."},
    "range_grow_45_30": {"label": "Range Growth 09:45→10:30",
                         "desc": "How much new range opened up in the second half of the morning."},
    "range_grow_15_30": {"label": "Range Growth 10:15→10:30",
                         "desc": "Late-morning range expansion. High = momentum picking up."},
    "range_growth_ratio": {"label": "Range Growth Ratio",
                           "desc": "Late-30-min growth vs prior-30-min growth. >1 = accelerating."},
    "net_0945": {"label": "Net Move by 09:45",
                 "desc": "Spot displacement from open by 09:45."},
    "net_1000": {"label": "Net Move by 10:00",
                 "desc": "Spot displacement from open by 10:00."},
    "net_1015": {"label": "Net Move by 10:15",
                 "desc": "Spot displacement from open by 10:15."},
    "net_monotonicity": {"label": "Net-Move Monotonicity",
                         "desc": "Fraction of consecutive checkpoints moving in the same direction. 1 = clean trend."},
    "net_accel": {"label": "Net Move Acceleration",
                  "desc": "Last-segment net change minus first-segment. Positive = move accelerating."},

    # ── New-high / low / big-bar tally ────────────────────────────────────
    "new_high_count": {"label": "New Intraday Highs",
                       "desc": "Count of fresh session highs in the morning."},
    "new_low_count":  {"label": "New Intraday Lows",
                       "desc": "Count of fresh session lows in the morning."},
    "hi_lo_imb": {"label": "Hi/Lo Imbalance",
                  "desc": "(highs − lows) / total. Strong positive = trending up."},
    "big_bar_count": {"label": "Big-Bar Count",
                      "desc": "Number of minutes with > 0.1% spot move. High = strong momentum bursts."},

    # ── Straddle features ─────────────────────────────────────────────────
    "str_open": {"label": "Straddle % @ Open",
                 "desc": "ATM straddle premium / spot at 09:15. Higher = vol-rich open."},
    "str_1030": {"label": "Straddle % @ 10:30",
                 "desc": "ATM straddle premium / spot at 10:30."},
    "m_str_chg_pct": {"label": "Straddle % Change",
                      "desc": "% change in straddle from open to 10:30. Negative = IV crush (good for sellers)."},
    "straddle_comp": {"label": "Straddle Compression",
                      "desc": "(open − 10:30) / open. Positive = premium compressed."},
    "straddle_vs_range": {"label": "Straddle vs Range",
                          "desc": "Straddle / morning range. Low = options cheap relative to realised move."},
    "straddle_vwap_slope": {"label": "Straddle VWAP Slope",
                             "desc": "Trend of the straddle's own VWAP through the morning."},
    "straddle_vs_vwap_1030": {"label": "Straddle vs Its VWAP @ 10:30",
                               "desc": "Where current straddle sits relative to its session VWAP. >1 = above (still rich)."},
    "str_monotonicity": {"label": "Straddle Monotonicity",
                          "desc": "How consistently the straddle moved in one direction across the morning."},

    # ── VWAP / chop ───────────────────────────────────────────────────────
    "vwap_cross_count": {"label": "Straddle VWAP Crosses",
                          "desc": "How many times the straddle crossed its VWAP. High = indecision."},
    "chop_score": {"label": "Chop Score",
                   "desc": "VWAP crosses / |morning efficiency|. High = sideways."},
    "time_to_first_vwap_touch": {"label": "Mins to First VWAP Touch",
                                  "desc": "Minutes until the straddle first crossed its VWAP. Long = persistent trend."},
    "ce_vs_vwap_1030": {"label": "ATM CE / Its VWAP",
                         "desc": ">1 = call premium above its session VWAP at 10:30."},
    "pe_vs_vwap_1030": {"label": "ATM PE / Its VWAP",
                         "desc": ">1 = put premium above its session VWAP at 10:30."},
    "open_ce_vs_vwap_1030": {"label": "Open-ATM CE / VWAP",
                              "desc": "Same metric but locked to the strike that was ATM at the open."},
    "open_pe_vs_vwap_1030": {"label": "Open-ATM PE / VWAP",
                              "desc": "Same metric but locked to the strike that was ATM at the open."},
    "open_ce_minus_pe_vs_vwap": {"label": "CE − PE (vs VWAP)",
                                  "desc": "Difference in CE-vs-VWAP and PE-vs-VWAP. Positive = calls relatively stronger."},

    # ── Implied vol ───────────────────────────────────────────────────────
    "iv_open": {"label": "ATM IV @ Open",
                "desc": "Average ATM IV at 09:15."},
    "iv_1030": {"label": "ATM IV @ 10:30",
                "desc": "Average ATM IV at 10:30."},
    "m_iv_chg": {"label": "IV Change (open→10:30)",
                 "desc": "Change in ATM IV. Negative = IV crushed (sellers benefit)."},
    "iv_slope_morn": {"label": "IV Slope (morning)",
                       "desc": "Linear slope of IV through the morning."},
    "iv_total_drift": {"label": "IV Total Drift (snapshots)",
                        "desc": "Difference between 10:30 and 09:45 IV snapshots."},
    "iv_monotonicity": {"label": "IV Monotonicity",
                         "desc": "How consistently IV moved one way across snapshots."},
    "iv_spot_div": {"label": "IV-Spot Divergence",
                     "desc": "−(IV slope) × (morning efficiency). Positive = IV behaving sensibly with the move."},
    "range_per_iv": {"label": "Range / IV",
                      "desc": "Realised range divided by IV. High = spot moved more than vol implied."},

    # ── OI build ──────────────────────────────────────────────────────────
    "oi_imb": {"label": "OI Build Imbalance",
                "desc": "(PE OI build − CE OI build) / total. Positive = bullish (put writers active)."},
    "abs_oi_imb": {"label": "|OI Imbalance|",
                    "desc": "Magnitude only — measures conviction regardless of direction."},
    "ce_oi_d": {"label": "Call OI Change",
                 "desc": "Total CE OI built/unwound from open to 10:30."},
    "pe_oi_d": {"label": "Put OI Change",
                 "desc": "Total PE OI built/unwound from open to 10:30."},

    # ── PCR ───────────────────────────────────────────────────────────────
    "pcr_open": {"label": "PCR (OI) @ Open",
                 "desc": "Put OI / Call OI at open. >1 = put-heavy."},
    "pcr_1030": {"label": "PCR (OI) @ 10:30",
                 "desc": "Put OI / Call OI at 10:30."},
    "pcr_chg": {"label": "PCR Change",
                "desc": "Change in PCR from open. Rising = bullish, falling = bearish."},
    "pcr_total_drift": {"label": "PCR Drift (snapshots)",
                         "desc": "PCR difference across the 09:45/10:00/10:15/10:30 snapshots."},
    "pcr_monotonicity": {"label": "PCR Monotonicity",
                          "desc": "How consistently PCR moved one way across snapshots."},
    "oi_dir_confirm": {"label": "OI–Direction Confirm",
                        "desc": "OI imbalance × morning efficiency. Positive = OI agrees with spot direction."},
    "pcr_dir_confirm": {"label": "PCR–Direction Confirm",
                         "desc": "−PCR change × morning efficiency. Positive = PCR moved with spot."},

    # ── Conviction / context ──────────────────────────────────────────────
    "trend_conviction": {"label": "Trend Conviction",
                          "desc": "|efficiency| × |OI imbalance|. Combines clean trend + strong OI bias."},
    "dte": {"label": "Days to Expiry",
            "desc": "Days until the nearest weekly expiry. Lower = faster theta decay."},

    # ── Greeks: net delta ─────────────────────────────────────────────────
    "net_delta_open": {"label": "Net Delta @ Open (M)",
                        "desc": "Σ(strike delta × OI) at open, in millions. Positive = bullish positioning."},
    "net_delta_1030": {"label": "Net Delta @ 10:30 (M)",
                        "desc": "Same metric at 10:30."},
    "net_delta_chg": {"label": "Net Delta Change (M)",
                       "desc": "10:30 minus open. Rising = institutions adding longs."},
    "net_delta_slope": {"label": "Net Delta Slope",
                         "desc": "Linear slope through the morning. Tracks intra-window flow."},

    # ── IV skew ───────────────────────────────────────────────────────────
    "iv_skew_open": {"label": "IV Skew @ Open",
                      "desc": "OTM PE IV − OTM CE IV at open. Positive = puts more expensive."},
    "iv_skew_1030": {"label": "IV Skew @ 10:30",
                      "desc": "Same metric at 10:30."},
    "iv_skew_chg": {"label": "IV Skew Change",
                     "desc": "10:30 minus open. Negative = call IV richer (often bullish)."},
    "iv_skew_slope": {"label": "IV Skew Slope",
                       "desc": "Linear slope of skew through the morning."},
    "otm_ce_iv_1030": {"label": "OTM CE IV @ 10:30",
                        "desc": "IV of the first OTM call (~50–150 pts above ATM)."},
    "otm_pe_iv_1030": {"label": "OTM PE IV @ 10:30",
                        "desc": "IV of the first OTM put."},

    # ── Volume ────────────────────────────────────────────────────────────
    "ce_pe_vol_ratio": {"label": "CE / PE Volume Ratio",
                         "desc": "Morning CE volume divided by PE volume."},
    "vol_imb": {"label": "Volume Imbalance",
                 "desc": "(CE − PE) / total volume. Positive = call activity dominant."},
    "ce_vol_morn": {"label": "Call Volume (M)",
                     "desc": "Total CE chain volume in the morning, in millions."},
    "pe_vol_morn": {"label": "Put Volume (M)",
                     "desc": "Total PE chain volume in the morning, in millions."},

    # ── Max pain ──────────────────────────────────────────────────────────
    "max_pain_1030": {"label": "Max Pain @ 10:30",
                       "desc": "Strike at which option writers lose least. Spot tends to gravitate here on expiry."},
    "max_pain_dist_pct": {"label": "Spot vs Max Pain (%)",
                           "desc": "(Spot − Max Pain) / spot × 100. Negative = spot below max pain (room to rise)."},
    "max_pain_drift": {"label": "Max Pain Drift",
                        "desc": "Change in max pain from open to 10:30. Tells where writers are repositioning."},

    # ── Bid-ask spreads ───────────────────────────────────────────────────
    "ba_spread_ce_1030": {"label": "ATM CE Bid-Ask",
                           "desc": "ATM CE ask − bid at 10:30. Wider = thinner liquidity."},
    "ba_spread_pe_1030": {"label": "ATM PE Bid-Ask",
                           "desc": "ATM PE ask − bid at 10:30."},
    "ba_spread_mean_morn": {"label": "Avg Bid-Ask (morning)",
                             "desc": "Average ATM CE+PE half-spread through the morning."},

    # ── Confirmation features ─────────────────────────────────────────────
    "delta_dir_confirm": {"label": "Delta–Direction Confirm",
                           "desc": "sign(net_delta_chg) × sign(spot move). +1 = delta and price agree."},
    "skew_dir_confirm": {"label": "Skew–Direction Confirm",
                          "desc": "−skew_chg × sign(spot move). Positive = skew moved the way it should."},
    "vol_dir_confirm": {"label": "Volume–Direction Confirm",
                         "desc": "vol_imb × sign(spot move). Positive = volume bias agrees with price."},
}


def feat_meta(name: str) -> dict[str, str]:
    """Return {label, desc} for a feature; fall back to the raw name if unknown."""
    return FEATURE_META.get(name, {"label": name, "desc": ""})


def key_signal_meta(name: str) -> dict[str, str]:
    """Return {label, desc} for a curated 10:30 signal; fall back to raw name."""
    return KEY_SIGNAL_META.get(name, {"label": name, "desc": ""})
