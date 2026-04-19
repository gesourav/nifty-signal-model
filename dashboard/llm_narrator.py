"""
Gemini-powered narrator.

Produces two pieces of natural-language commentary:
  1. narrate_signal(...)     — at the 10:30 entry point
  2. narrate_postmortem(...) — when the trade exits (stop or EOD)
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

_GEMINI_KEY = os.getenv("GEMINI_API") or os.getenv("GEMINI_API_KEY")

try:
    from google import genai
    _GENAI_CLIENT = genai.Client(api_key=_GEMINI_KEY) if _GEMINI_KEY else None
    _GENAI_OK = True
except Exception:
    _GENAI_CLIENT = None
    _GENAI_OK = False


# ── Model fallback waterfall ────────────────────────────────────────────────
# Tries cheapest/fastest first; falls through on quota/rate/server errors.
# `gemini-2.5-flash` deliberately omitted (user reports its quota is exhausted).
MODEL_CHAIN = [
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-flash-latest",
    "gemini-2.5-pro",
]

# Errors that should trigger a fallback to the next model.
_FALLBACK_HINTS = (
    "RESOURCE_EXHAUSTED", "429", "quota", "rate limit", "rate-limit",
    "UNAVAILABLE", "503", "INTERNAL", "500", "DEADLINE_EXCEEDED",
)


def _is_fallback_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(h.lower() in msg for h in _FALLBACK_HINTS)


def _generate(prompt: str) -> tuple[str | None, str | None]:
    """
    Try each model in MODEL_CHAIN until one succeeds.

    Returns (text, model_used). If all models fail, returns (None, last_error).
    """
    if not _GENAI_OK or _GENAI_CLIENT is None:
        return None, "no-client"

    last_err: str | None = None
    for model_id in MODEL_CHAIN:
        try:
            resp = _GENAI_CLIENT.models.generate_content(
                model=model_id, contents=prompt,
            )
            text = (resp.text or "").strip()
            if text:
                return text, model_id
            last_err = f"{model_id}: empty response"
        except Exception as e:
            last_err = f"{model_id}: {e}"
            if _is_fallback_error(e):
                continue
            # Non-quota error — still try next model (could be transient).
            continue
    return None, last_err


# ─────────────────────────────────────────────────────────────────────────────
# 10:30 signal narration
# ─────────────────────────────────────────────────────────────────────────────

_MODEL_CONTEXT = """MODEL BACKGROUND
This is 'Layer 1' — a 3-class XGBoost classifier that runs once per day at 10:30
IST on Nifty intraday data. It consumes ~86 features built from the first 75
minutes of trading (09:15–10:30) covering four domains:
  • Spot trajectory (range, net move, efficiency, monotonicity, new hi/lo count)
  • Opening Range Breakout (09:15–09:30 high/low as key levels)
  • Options premium / IV (ATM straddle %, IV slope, crush/expansion, skew)
  • OI flow & PCR (net delta, PCR drift, CE/PE OI build, volume imbalance)

The three classes map to trades:
  • UP    → SELL ATM PE (bullish close expected)
  • DOWN  → SELL ATM CE (bearish close expected)
  • RANGE → SELL ATM Straddle (sideways / range-bound)
A position is opened at 10:30, exits on 75-pt adverse spot move, else EOD 15:05.

Confidence threshold tau=0.65: if max class-probability < 0.65 → SKIP (no trade).
This matters because ORB alone gives too many fakeouts; the model filters by
requiring multi-signal agreement (ORB + PCR + OI flow + IV behaviour + chop).

FEATURE GROUPS — HOW THEY INFLUENCE CLASSES
  • m_net, m_eff, spot_slope_morn, net_monotonicity → directional conviction
  • m_or_break_up/dn, or_break_strength → ORB primary signal
  • str_open/1030, m_str_chg_pct, straddle_comp → seller-friendliness (compression = good)
  • iv_open/1030, m_iv_chg, iv_slope_morn → premium regime (IV falling = sellers happy)
  • oi_imb, pcr_chg, pcr_monotonicity → institutional positioning
  • vwap_cross_count, chop_score, spot_oscillation → regime (low chop → directional; high → RANGE)
  • net_delta_chg, iv_skew_chg, vol_imb → confirmation layer

A 'clean UP' setup typically has: ORB up + rising PCR + positive OI imbalance +
falling IV + low chop + positive net-delta change. Contradictions (e.g. ORB up
but PCR falling, or directional move but high chop) LOWER confidence and are the
#1 reason the model drops from a signal to SKIP.
"""


def narrate_signal(prediction: dict, key_signals: list[dict],
                   feature_brief: list[dict]) -> str:
    """
    Produce an in-depth explanation of why the model emitted this prediction.

    prediction    — dict with pred_class, conf, signal, p_UP, p_DOWN, p_RANGE
    key_signals   — list[{label, value, desc}] curated 10:30 readings
    feature_brief — list[{name, label, value, importance, rank}] top-N features
    """
    if not _GENAI_OK or _GENAI_CLIENT is None:
        return _fallback_signal(prediction, key_signals)

    feat_lines = "\n".join(
        f"  {f['rank']}. {f['label']} ({f['name']}) = {f['value']:.4f}  "
        f"[importance {f['importance']*100:.2f}%] — {f['desc']}"
        for f in feature_brief[:12]
    )
    sig_lines = "\n".join(
        f"  - {s['label']}: {s['value']}  — {s['desc']}"
        for s in key_signals
    )

    prompt = f"""{_MODEL_CONTEXT}

PREDICTION FOR THIS DAY
  Class     : {prediction['pred_class']}
  Signal    : {prediction['signal']}     (SKIP if confidence < 0.65)
  Confidence: {prediction['conf']:.2f}
  Probabilities: UP={prediction['p_UP']:.2f}  DOWN={prediction['p_DOWN']:.2f}  RANGE={prediction['p_RANGE']:.2f}

KEY MARKET SIGNALS AT 10:30 (human-curated panel)
{sig_lines}

TOP 12 MODEL FEATURES BY IMPORTANCE (with their values today)
{feat_lines}

WRITE A 6-9 SENTENCE EXPLANATION FOR AN OPTIONS TRADER:
1. Lead with the trade and class confidence in one sentence.
2. Identify the 2-3 features that most *clearly* support this class, quoting
   their values and what direction/magnitude they imply (use the feature-group
   context above — e.g. "m_net of +144 with an efficiency of 0.92 is a clean
   directional morning").
3. Flag any *contradictions* — features that normally argue against this class
   but are present today. These often explain confidence not being ~99%.
4. Comment on the seller environment: is IV crushing or expanding? Is the
   straddle compressing? What does that say about theta for this trade?
5. State the risk: what would need to happen post-10:30 for this trade to hit
   the 75-pt stop? Reference 1-2 signals that would warn first.

Tone: precise, trader-to-trader, no marketing fluff. Use feature NAMES
naturally (e.g. "the oi_imb of +0.07 is only mildly bullish") so the reader
can cross-reference with the feature panel.

Output: plain text paragraph(s) only. No headers, no markdown, no bullets.
"""
    text, model_used = _generate(prompt)
    if text:
        return f"{text}\n\n— generated by {model_used}"
    return _fallback_signal(prediction, key_signals) + \
           f"\n\n(All Gemini models failed. Last: {model_used})"


def _fallback_signal(prediction: dict, key_signals) -> str:
    return (
        f"Prediction: {prediction['pred_class']} (confidence "
        f"{prediction['conf']:.2f}). Signal: {prediction['signal']}. "
        f"Probabilities — UP {prediction['p_UP']:.2f}, "
        f"DOWN {prediction['p_DOWN']:.2f}, RANGE {prediction['p_RANGE']:.2f}. "
        f"Configure GEMINI_API in .env for narrative explanation."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Post-mortem at stop / EOD
# ─────────────────────────────────────────────────────────────────────────────

def narrate_postmortem(prediction: dict, exit_reason: str, exit_spot: float,
                       entry_spot: float, flag_history: list[dict]) -> str:
    """
    flag_history is a list of {step_label, flags: [...]} captured at each
    "next 15 min" advance. We send the trajectory of each flag so Gemini
    can identify *which* flags flipped and *when*.
    """
    if not _GENAI_OK or _GENAI_CLIENT is None:
        return _fallback_postmortem(prediction, exit_reason, exit_spot, entry_spot)

    # Compress trajectory: per flag, list its status at each step.
    flag_names: list[str] = []
    if flag_history:
        flag_names = [f["name"] for f in flag_history[0]["flags"]]

    traj_lines = []
    for fname in flag_names:
        seq = []
        for snap in flag_history:
            row = next((f for f in snap["flags"] if f["name"] == fname), None)
            if row is None:
                seq.append("?")
            else:
                seq.append(f"{snap['step_label']}={row['status'][0].upper()}")
        traj_lines.append(f"  - {fname}: " + ", ".join(seq))
    traj = "\n".join(traj_lines) if traj_lines else "  (no monitoring data)"

    spot_move = exit_spot - entry_spot
    move_dir  = "rose" if spot_move > 0 else "fell"

    prompt = f"""You are an options-trading analyst writing a brief post-mortem
on a closed Nifty intraday position.

ORIGINAL CALL @ 10:30
  Class : {prediction['pred_class']}
  Confidence: {prediction['conf']:.2f}
  Probabilities: UP={prediction['p_UP']:.2f}  DOWN={prediction['p_DOWN']:.2f}  RANGE={prediction['p_RANGE']:.2f}

EXIT
  Reason: {exit_reason}     (stop = 75pt adverse move, eod = 15:05 IST mandatory close)
  Entry spot: {entry_spot:.0f}
  Exit spot : {exit_spot:.0f}     (spot {move_dir} {abs(spot_move):.0f} pts)

FLAG TRAJECTORY (G=green, Y=yellow, R=red) at each 15-min checkpoint
{traj}

Write a 4-6 sentence post-mortem covering:
1. Did the trade work or fail? (use the exit reason and spot move)
2. Which flags warned us early — name 1-2 specific ones that turned yellow/red
   *before* the stop hit (if any)?
3. Was there any single pivotal change in market behavior post-10:30?
4. One actionable lesson if a similar setup appears again.

Plain text only. No headers, no markdown.
"""
    text, model_used = _generate(prompt)
    if text:
        return f"{text}\n\n— generated by {model_used}"
    return _fallback_postmortem(
        prediction, exit_reason, exit_spot, entry_spot
    ) + f"\n\n(All Gemini models failed. Last: {model_used})"


def _fallback_postmortem(prediction: dict, exit_reason: str,
                         exit_spot: float, entry_spot: float) -> str:
    move = exit_spot - entry_spot
    return (
        f"Trade exited via {exit_reason}. Entry spot {entry_spot:.0f}, exit {exit_spot:.0f} "
        f"(net {move:+.0f} pts). Original call: {prediction['pred_class']} "
        f"(conf {prediction['conf']:.2f}). Configure GEMINI_API for full post-mortem."
    )
