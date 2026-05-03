"""
Regime Engine V2 — Continuous rolling-score state machine
==========================================================
Completely rewritten from V1. No fixed-at-open labels. No time-blocked paths.
No binary quadrant suppression.

Every minute the engine scores the current options chain state from three
rolling signals and emits an entry when the score crosses a threshold for
CONFIRM_MIN consecutive minutes. Score is recomputed fresh every candle using
the last LOOKBACK_FAST / LOOKBACK_SLOW minutes of data.

Scoring (each component 0-3, net range -8 to +8):
  ce_av (fast):         HIGH → bull  |  LOW  → bear (bulls exhausted)
  pe_av (fast):         HIGH → bear  |  LOW  → bull (bears exhausted)
  iv_skew velocity (slow): DECLINING → bull  |  RISING → bear

BULLISH entry : net_score >= ENTRY_SCORE for CONFIRM_MIN consecutive minutes
BEARISH entry : net_score <= -ENTRY_SCORE for CONFIRM_MIN consecutive minutes
Exit          : score reverses past EXIT_SCORE for EXIT_MIN consecutive minutes
Stop          : 75-pt adverse move from entry spot

No quadrant gates. No panic-vol guards. No PCR filters. No time blocks.
The score itself reflects all of this — if fear is building, iv_skew velocity
is rising, which pushes the score negative. If fear is exhausted (PCR extreme),
pe_av stops rising and the score naturally weakens.

Time gates kept (purely operational, not regime-based):
  - No entries before 09:30 (opening auction noise)
  - No entries after 13:30 (< 2h runway)
  - 15-min minimum gap between entries
  - Max 3 entries per day
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────────

LOOKBACK_LEVEL = 5    # minutes — ce_av / pe_av smoothing (short: stays reactive)
LOOKBACK_VEL   = 15   # minutes — iv_skew velocity window (longer: filters noise)
               # Two windows, one principle: at every minute look back N min and recompute.
               # Short window for level keeps the signal current.
               # Longer window for velocity requires sustained fear shift, not a spike.

ENTRY_SCORE   = 6     # |net_score| to enter (max = 8)
               # Score 6 requires velocity to agree with level signals.
               # Prevents firing on pure VWAP-lag ce/pe_av spikes without IV confirmation.
REENTRY_SCORE = 7     # stricter bar for re-entries after exit
EXIT_SCORE    = 2     # net_score must fall below this to start exit sequence

CONFIRM_MIN   = 3     # consecutive minutes at entry score — 3 min sustained conviction
EXIT_MIN      = 3     # consecutive minutes at exit score before exit fires

STOP_PTS      = 75.0

MIN_GAP_MIN   = 15
MAX_ENTRIES   = 3

SIGNAL_LOCK_BEFORE = pd.Timestamp("09:30").time()
SIGNAL_LOCK_AFTER  = pd.Timestamp("13:30").time()


# ── Feature computation ───────────────────────────────────────────────────────

def compute_minute_panel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Raw options chain DataFrame → per-minute feature panel.

    Required columns: Timestamp, strike, type (CE/PE), last_price,
                      average_price, implied_volatility, oi, underlying_price
    """
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    for col in ["strike", "last_price", "average_price", "implied_volatility",
                "oi", "underlying_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Timestamp", "strike", "last_price"])

    df["expiry_date"] = pd.to_datetime(df["expiry_date"], errors="coerce")
    trade_date = df["Timestamp"].dt.normalize().iloc[0]
    future_exps = df[df["expiry_date"] >= trade_date]["expiry_date"].dropna().unique()
    if len(future_exps) == 0:
        return pd.DataFrame()
    nearest_exp = min(future_exps)
    dte_val = int((nearest_exp - trade_date).days)
    df = df[df["expiry_date"] == nearest_exp].copy()

    rows = []
    for ts, grp in df.groupby(pd.Grouper(key="Timestamp", freq="1min")):
        if grp.empty:
            continue
        spot = grp["underlying_price"].iloc[-1]
        if pd.isna(spot) or spot <= 0:
            continue

        ce = grp[grp["type"] == "CE"].copy()
        pe = grp[grp["type"] == "PE"].copy()
        if ce.empty or pe.empty:
            continue

        atm = round(spot / 50) * 50

        # ce_av / pe_av: fraction of strikes trading above session VWAP
        ce_v = ce[ce["average_price"] > 0]
        pe_v = pe[pe["average_price"] > 0]
        ce_av = (ce_v["last_price"] > ce_v["average_price"]).mean() if len(ce_v) > 2 else np.nan
        pe_av = (pe_v["last_price"] > pe_v["average_price"]).mean() if len(pe_v) > 2 else np.nan

        # iv_skew: OI-weighted PE IV minus CE IV
        ce_oi = ce["oi"].sum()
        pe_oi = pe["oi"].sum()
        ce_wiv = (ce["implied_volatility"] * ce["oi"]).sum() / ce_oi if ce_oi > 0 else np.nan
        pe_wiv = (pe["implied_volatility"] * pe["oi"]).sum() / pe_oi if pe_oi > 0 else np.nan
        iv_skew = (pe_wiv - ce_wiv) if not (pd.isna(ce_wiv) or pd.isna(pe_wiv)) else np.nan

        # ATM straddle
        ce_atm = ce[ce["strike"] == atm]["last_price"].iloc[-1] if not ce[ce["strike"] == atm].empty else np.nan
        pe_atm = pe[pe["strike"] == atm]["last_price"].iloc[-1] if not pe[pe["strike"] == atm].empty else np.nan
        straddle_pct = (ce_atm + pe_atm) / spot * 100 if not (pd.isna(ce_atm) or pd.isna(pe_atm)) else np.nan

        rows.append({
            "timestamp": ts, "spot": spot, "dte": dte_val,
            "ce_av": ce_av, "pe_av": pe_av,
            "iv_skew": iv_skew,
            "straddle_pct": straddle_pct,
        })

    if not rows:
        return pd.DataFrame()

    panel = pd.DataFrame(rows).set_index("timestamp")

    # Rolling features — every minute looks back N min and recomputes from scratch
    panel["ce_av_fast"]  = panel["ce_av"].rolling(LOOKBACK_LEVEL, min_periods=2).mean()
    panel["pe_av_fast"]  = panel["pe_av"].rolling(LOOKBACK_LEVEL, min_periods=2).mean()
    panel["iv_skew_vel"] = panel["iv_skew"].diff(LOOKBACK_VEL)
    panel["spot_range"]  = (
        panel["spot"].rolling(30, min_periods=10).max()
        - panel["spot"].rolling(30, min_periods=10).min()
    )

    return panel


# ── Regime scoring ────────────────────────────────────────────────────────────

def score_regime(ce_av: float, pe_av: float, iv_vel: float,
                 iv_skew: float = np.nan) -> tuple[int, int, int]:
    """
    Compute (bull_score, bear_score, net_score) from current rolling features.
    net_score = bull - bear, range roughly -9 to +9.

    Four components:
      1. ce_av level   — call premium breadth (bull signal when high)
      2. pe_av level   — put premium breadth  (bear signal when high)
      3. iv_skew vel   — direction of fear change (velocity, not level)
      4. iv_skew level — genuine fear vs mechanical VWAP-lag gap
         BEAR gets +1 when iv_skew >= 1.5 (real fear premium)
         BEAR gets -1 when iv_skew <  0.8 (likely mechanical, suppress)
         BULL gets +1 when iv_skew <  0.0 (inverted: call demand > put)
    """
    bull = 0
    bear = 0

    # ── 1. ce_av level ────────────────────────────────────────────────────────
    if not np.isnan(ce_av):
        if ce_av >= 0.70:
            bull += 3
        elif ce_av >= 0.55:
            bull += 2
        elif ce_av >= 0.40:
            bull += 1
        if ce_av <= 0.15:
            bear += 2     # bulls exhausted
        elif ce_av <= 0.35:
            bear += 1

    # ── 2. pe_av level ────────────────────────────────────────────────────────
    if not np.isnan(pe_av):
        if pe_av >= 0.70:
            bear += 3
        elif pe_av >= 0.55:
            bear += 2
        elif pe_av >= 0.40:
            bear += 1
        if pe_av <= 0.15:
            bull += 2     # bears exhausted
        elif pe_av <= 0.35:
            bull += 1

    # ── 3. iv_skew velocity ───────────────────────────────────────────────────
    if not np.isnan(iv_vel):
        if iv_vel < -0.40:
            bull += 3     # fear collapsing fast
        elif iv_vel < -0.10:
            bull += 2
        elif iv_vel < 0.0:
            bull += 1

        if iv_vel > 0.40:
            bear += 3     # fear accelerating fast
        elif iv_vel > 0.10:
            bear += 2
        elif iv_vel > 0.0:
            bear += 1

    # ── 4. iv_skew level — genuine fear context ───────────────────────────────
    # Key V1 finding: BEARISH signals on low-iv_skew days are mechanical VWAP
    # gaps (pe premiums float above VWAP purely from price move, no real fear).
    # These almost always reverse. High iv_skew = PE IV genuinely elevated = real.
    if not np.isnan(iv_skew):
        if iv_skew >= 1.5:
            bear += 1     # genuine fear premium present — BEAR context confirmed
        elif iv_skew < 0.8:
            bear -= 1     # low fear: BEAR signal is likely mechanical, suppress
        if iv_skew < 0.0:
            bull += 1     # inverted skew: call demand > put demand = bull context

    return bull, bear, bull - bear


# ── State machine ─────────────────────────────────────────────────────────────

class ContinuousRegimeEngine:
    """
    Processes per-minute panel rows and emits signals.

    Signals:
      ENTRY_SELL_PE  — BULLISH entry (sell put premium)
      ENTRY_SELL_CE  — BEARISH entry (sell call premium)
      REGIME_MIXED   — first candle of weakening (soft warning)
      EXIT           — regime confirmed broken
      STOP           — 75-pt adverse move
    """

    def __init__(self):
        self.state          = "MIXED"
        self._entry_cnt     = 0      # consecutive candles at entry score
        self._exit_cnt      = 0      # consecutive candles at exit score
        self._warned        = False
        self._first_entry   = True
        self.entry_count    = 0
        self.last_entry_time: pd.Timestamp | None = None
        self.last_entry_type: str | None = None
        self.entry_spot: float | None = None

    def _entry_score(self) -> int:
        return ENTRY_SCORE if self._first_entry else REENTRY_SCORE

    def _gap_ok(self, ts: pd.Timestamp) -> bool:
        if self.last_entry_time is None:
            return True
        return (ts - self.last_entry_time).total_seconds() / 60 >= MIN_GAP_MIN

    def _check_stop(self, spot: float) -> bool:
        if self.entry_spot is None or pd.isna(spot):
            return False
        if self.last_entry_type == "ENTRY_SELL_PE":
            return (self.entry_spot - spot) >= STOP_PTS
        if self.last_entry_type == "ENTRY_SELL_CE":
            return (spot - self.entry_spot) >= STOP_PTS
        return False

    def _record_entry(self, ts, entry_type, spot):
        self.state           = "BULL" if entry_type == "ENTRY_SELL_PE" else "BEAR"
        self._entry_cnt      = 0
        self._exit_cnt       = 0
        self._warned         = False
        self.last_entry_time = ts
        self.last_entry_type = entry_type
        self.entry_spot      = spot
        self.entry_count    += 1
        self._first_entry    = False

    def update(self, row: pd.Series, ts: pd.Timestamp) -> tuple[str, str | None]:
        ce_av = row.get("ce_av_fast", np.nan)
        pe_av = row.get("pe_av_fast", np.nan)
        iv_vel = row.get("iv_skew_vel", np.nan)
        spot   = row.get("spot", np.nan)

        bull, bear, net = score_regime(ce_av, pe_av, iv_vel)

        signal    = None
        ts_time   = ts.time()
        time_ok   = SIGNAL_LOCK_BEFORE <= ts_time <= SIGNAL_LOCK_AFTER
        entries_ok = self.entry_count < MAX_ENTRIES and self._gap_ok(ts)

        # Stop check — highest priority
        if self.state != "MIXED" and self._check_stop(spot):
            self.state       = "MIXED"
            self._entry_cnt  = self._exit_cnt = 0
            self._warned     = False
            self.entry_spot  = None
            self.last_entry_type = None
            return "MIXED", "STOP"

        if self.state == "MIXED":
            entry_needed = self._entry_score()

            if net >= entry_needed:
                self._entry_cnt += 1
                self._exit_cnt   = 0
            elif net <= -entry_needed:
                self._entry_cnt -= 1   # negative = bearish count
                self._exit_cnt   = 0
            else:
                # Score insufficient — decay toward 0 but don't snap reset
                # (allows brief dips without losing accumulated conviction)
                if self._entry_cnt > 0:
                    self._entry_cnt = max(0, self._entry_cnt - 1)
                elif self._entry_cnt < 0:
                    self._entry_cnt = min(0, self._entry_cnt + 1)

            if self._entry_cnt >= CONFIRM_MIN and time_ok and entries_ok:
                self._record_entry(ts, "ENTRY_SELL_PE", spot)
                signal = "ENTRY_SELL_PE"

            elif self._entry_cnt <= -CONFIRM_MIN and time_ok and entries_ok:
                self._record_entry(ts, "ENTRY_SELL_CE", spot)
                signal = "ENTRY_SELL_CE"

        elif self.state == "BULL":
            weakening = net < EXIT_SCORE
            if weakening:
                self._exit_cnt += 1
            else:
                self._exit_cnt = 0

            if self._exit_cnt >= 1 and not self._warned:
                self._warned = True
                signal = "REGIME_MIXED"
            if self._exit_cnt >= EXIT_MIN:
                self.state       = "MIXED"
                self._entry_cnt  = 0
                self._exit_cnt   = 0
                self._warned     = False
                self.entry_spot  = None
                signal = "EXIT"

        elif self.state == "BEAR":
            weakening = net > -EXIT_SCORE
            if weakening:
                self._exit_cnt += 1
            else:
                self._exit_cnt = 0

            if self._exit_cnt >= 1 and not self._warned:
                self._warned = True
                signal = "REGIME_MIXED"
            if self._exit_cnt >= EXIT_MIN:
                self.state       = "MIXED"
                self._entry_cnt  = 0
                self._exit_cnt   = 0
                self._warned     = False
                self.entry_spot  = None
                signal = "EXIT"

        return self.state, signal


# ── Session runner ────────────────────────────────────────────────────────────

def run_session(panel: pd.DataFrame, open_features: dict | None = None) -> list[dict]:
    """
    Run the continuous regime engine over a full day's panel.
    open_features is accepted for API compatibility but not used.

    Returns list of signal event dicts.
    """
    engine = ContinuousRegimeEngine()
    events = []

    for ts, row in panel.iterrows():
        state, signal = engine.update(row, ts)

        if signal is not None:
            ce  = row.get("ce_av_fast", np.nan)
            pe  = row.get("pe_av_fast", np.nan)
            vel = row.get("iv_skew_vel", np.nan)
            _, _, net = score_regime(ce, pe, vel)

            events.append({
                "timestamp":   ts,
                "regime_state": state,
                "signal":      signal,
                "spot":        round(row.get("spot", np.nan), 1),
                "ce_av_fast":  round(ce, 3) if not np.isnan(ce) else np.nan,
                "pe_av_fast":  round(pe, 3) if not np.isnan(pe) else np.nan,
                "iv_skew_vel": round(vel, 2) if not np.isnan(vel) else np.nan,
                "net_score":   net,
                "entry_count": engine.entry_count,
            })

    return events
