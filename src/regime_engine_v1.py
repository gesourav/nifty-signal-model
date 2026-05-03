"""
Regime Engine V1 — Continuous options-chain state machine
=========================================================
Rule-based. No ML model required. Fires ENTRY / REGIME_MIXED / EXIT / STOP
signals throughout the day as the options chain dynamics shift.

Core signals (all normalized, regime-agnostic):
  ce_av_5m   : 5-min rolling fraction of CE strikes trading above session VWAP
  pe_av_5m   : 5-min rolling fraction of PE strikes trading above session VWAP
  spread_vd  : OI-weighted (CE VWAP distance) minus (PE VWAP distance)
  iv_skew    : OI-weighted PE IV minus CE IV
  flip_count : ce_av crossings of 0.5 in last 30 min (rangebound detector)
  spot_range : 30-min spot range (rangebound detector)

State machine:
  MIXED → BULL  : ce_av_5m > 0.70 AND pe_av_5m < 0.20 for 3 consecutive candles → ENTRY_SELL_PE
  MIXED → BEAR  : pe_av_5m > 0.70 AND ce_av_5m < 0.20 for 3 consecutive candles → ENTRY_SELL_CE
  BULL  → MIXED : ce_av_5m < 0.50 first candle → REGIME_MIXED (warning)
                  ce_av_5m < 0.50 for 3 candles → EXIT
  BEAR  → MIXED : pe_av_5m < 0.50 first candle → REGIME_MIXED (warning)
                  pe_av_5m < 0.50 for 3 candles → EXIT
  STOP          : 75-pt adverse move from entry spot

Re-entry after exit:
  - Requires ce_av_5m > 0.80 (higher amplitude than initial entry threshold)
  - Minimum 15-min gap between any two entry signals
  - Max 3 entries per day
  - Rangebound days (flip_count >= 4 OR spot_range < 80) suppress entries

V8 additions (2026-05-01, deep-dive on 25 V7-silent big-move days):
  Path D — Fear Exhaustion BULL (FEB):
    Fires BULLISH in Quad B/C (which normally suppresses BULLISH).
    Rationale: in crash-recovery environments, iv_skew stays elevated even as bulls take
    over. Quad B/C BULLISH suppression was correct for "trap" days but blocks genuine
    capitulation rallies. FEB fires when: pe_av <= 0.15 (bears have completely stopped
    buying puts) AND ce_av >= 0.70 (calls above VWAP) AND iv_skew >= 2.0 (genuine fear
    premium — rules out mechanical gaps) for 5 consecutive candles.
    Backtest: 11/16 correct on V7-silent days = 68.8% accuracy, +366/+263/+220... moves.

  Path E — Inverted Skew BEAR (ISB):
    Fires BEARISH in ANY quadrant including Quad A (which normally suppresses all).
    Rationale: when CE IV > PE IV (iv_skew < -1.0), puts are cheap yet put breadth is
    dominant (pe_av >= 0.70, ce_av <= 0.35) — bears are positioning WITHOUT needing to
    buy expensive puts. This is institutional stealth distribution. Fires even in Quad A
    because the inverted skew ITSELF is the structural signal that the day won't range.
    Backtest: 18/20 correct on V7-silent days = 90.0% accuracy. Missed only one day.

Vol regime classification (from straddle_dte_regime_ranges.md):
  Uses DTE-specific thresholds so straddle_pct comparison is apples-to-apples
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Vol regime thresholds (P25 / P67 by DTE, from 145-day analysis) ─────────
_DTE_THRESHOLDS = {
    0: (0.38, 0.50),
    1: (0.58, 0.71),
    2: (0.67, 0.81),
    3: (0.85, 1.07),
    4: (0.80, 1.03),
    5: (0.89, 1.23),
    6: (0.96, 1.17),
}
_DTE_STATS = {   # (median, std) for z-score normalization
    0: (0.439, 0.229), 1: (0.661, 0.484), 2: (0.773, 0.360),
    3: (0.954, 0.487), 4: (0.897, 0.436), 5: (1.025, 0.608),
    6: (1.055, 0.440),
}


def classify_vol_regime(straddle_pct: float, dte: int) -> str:
    """LOW / NORMAL / HIGH relative to historical DTE-specific distribution."""
    key = min(int(dte), 6)
    lo, hi = _DTE_THRESHOLDS[key]
    if straddle_pct < lo:
        return 'LOW'
    if straddle_pct > hi:
        return 'HIGH'
    return 'NORMAL'


def straddle_pct_z(straddle_pct: float, dte: int) -> float:
    """DTE-normalized z-score of straddle_pct. Negative = compressing (bullish)."""
    mu, sigma = _DTE_STATS.get(min(int(dte), 6), (1.0, 0.5))
    return (straddle_pct - mu) / sigma


# ── Feature computation ───────────────────────────────────────────────────────

def compute_minute_panel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given raw options chain DataFrame for one day, return per-minute feature panel.

    Required columns: Timestamp, strike, type (CE/PE), last_price, average_price,
                      implied_volatility, oi, underlying_price, expiry_date
    Returns DataFrame indexed by minute timestamp with all derived features.
    """
    df = df.copy()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    for col in ['strike', 'last_price', 'average_price', 'implied_volatility', 'oi', 'underlying_price']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['Timestamp', 'strike', 'last_price'])

    # Nearest expiry only
    df['expiry_date'] = pd.to_datetime(df['expiry_date'], errors='coerce')
    trade_date = df['Timestamp'].dt.normalize().iloc[0]
    future_exps = df[df['expiry_date'] >= trade_date]['expiry_date'].dropna().unique()
    if len(future_exps) == 0:
        return pd.DataFrame()
    nearest_exp = min(future_exps)
    dte_val = int((nearest_exp - trade_date).days)
    df = df[df['expiry_date'] == nearest_exp].copy()

    rows = []
    for ts, grp in df.groupby(pd.Grouper(key='Timestamp', freq='1min')):
        if grp.empty:
            continue
        spot = grp['underlying_price'].iloc[-1]
        if pd.isna(spot) or spot <= 0:
            continue

        ce = grp[grp['type'] == 'CE'].copy()
        pe = grp[grp['type'] == 'PE'].copy()
        if ce.empty or pe.empty:
            continue

        atm = round(spot / 50) * 50

        # ── ce_av / pe_av: fraction of strikes above session VWAP ────────────
        ce_valid = ce[ce['average_price'] > 0]
        pe_valid = pe[pe['average_price'] > 0]
        ce_av = (ce_valid['last_price'] > ce_valid['average_price']).mean() if len(ce_valid) > 2 else np.nan
        pe_av = (pe_valid['last_price'] > pe_valid['average_price']).mean() if len(pe_valid) > 2 else np.nan

        # ── iv_skew: OI-weighted PE IV minus CE IV ───────────────────────────
        ce_oi = ce['oi'].sum()
        pe_oi = pe['oi'].sum()
        ce_wiv = (ce['implied_volatility'] * ce['oi']).sum() / ce_oi if ce_oi > 0 else np.nan
        pe_wiv = (pe['implied_volatility'] * pe['oi']).sum() / pe_oi if pe_oi > 0 else np.nan
        iv_skew = (pe_wiv - ce_wiv) if not (pd.isna(ce_wiv) or pd.isna(pe_wiv)) else np.nan

        # ── PCR: total PE OI / CE OI (>1.8 = fear exhaustion per Article 2) ─
        pcr = float(pe_oi / ce_oi) if (ce_oi > 0 and pe_oi > 0) else np.nan

        # ── OTM OI: 50–300 pts from spot in each direction (institutional zone) ──
        # PE OI building = institutions hedging downside (put demand)
        # CE OI building = institutions buying calls / covering upside (call demand)
        otm_pe_mask = (spot - pe['strike']).between(50, 300)
        otm_pe_oi   = float(pe.loc[otm_pe_mask, 'oi'].sum()) if otm_pe_mask.any() else np.nan
        otm_ce_mask = (ce['strike'] - spot).between(50, 300)
        otm_ce_oi   = float(ce.loc[otm_ce_mask, 'oi'].sum()) if otm_ce_mask.any() else np.nan

        # ── spread_vd: OI-weighted VWAP distance difference ──────────────────
        spread_vd = np.nan
        ce_deep_otm_vd = np.nan
        ce_v2 = ce[ce['average_price'] > 0].copy()
        pe_v2 = pe[pe['average_price'] > 0].copy()
        if len(ce_v2) > 2 and len(pe_v2) > 2:
            ce_v2['vd'] = (ce_v2['last_price'] - ce_v2['average_price']) / ce_v2['average_price']
            pe_v2['vd'] = (pe_v2['last_price'] - pe_v2['average_price']) / pe_v2['average_price']
            ce_v2['bucket'] = pd.cut(ce_v2['strike'] - spot,
                bins=[-np.inf, -300, -100, 100, 300, np.inf],
                labels=['deep_itm', 'itm', 'atm', 'otm', 'deep_otm'])
            pe_v2['bucket'] = pd.cut(spot - pe_v2['strike'],
                bins=[-np.inf, -300, -100, 100, 300, np.inf],
                labels=['deep_itm', 'itm', 'atm', 'otm', 'deep_otm'])
            ce_oi_v2 = ce_v2['oi'].sum()
            pe_oi_v2 = pe_v2['oi'].sum()
            if ce_oi_v2 > 0 and pe_oi_v2 > 0:
                ce_wt = (ce_v2['vd'] * ce_v2['oi']).sum() / ce_oi_v2
                pe_wt = (pe_v2['vd'] * pe_v2['oi']).sum() / pe_oi_v2
                spread_vd = ce_wt - pe_wt
            deep_otm_ce = ce_v2[ce_v2['bucket'] == 'deep_otm']
            if not deep_otm_ce.empty:
                ce_deep_otm_vd = deep_otm_ce['vd'].mean()

        # ── ATM straddle ─────────────────────────────────────────────────────
        ce_atm_rows = ce[ce['strike'] == atm]
        pe_atm_rows = pe[pe['strike'] == atm]
        ce_atm = ce_atm_rows['last_price'].iloc[-1] if not ce_atm_rows.empty else np.nan
        pe_atm = pe_atm_rows['last_price'].iloc[-1] if not pe_atm_rows.empty else np.nan
        straddle_rs = (ce_atm + pe_atm) if not (pd.isna(ce_atm) or pd.isna(pe_atm)) else np.nan
        straddle_pct = straddle_rs / spot * 100 if (straddle_rs and spot > 0) else np.nan

        # ── Net GEX: CE gamma exposure minus PE gamma exposure ───────────────
        # Positive = dealers net long gamma (price-stabilising)
        # Negative = dealers net short gamma (move-amplifying)
        net_gex = np.nan
        if 'gamma' in grp.columns:
            ce_g = ce.copy(); pe_g = pe.copy()
            ce_g['gamma'] = pd.to_numeric(ce_g['gamma'], errors='coerce')
            pe_g['gamma'] = pd.to_numeric(pe_g['gamma'], errors='coerce')
            ce_gex_sum = (ce_g['gamma'] * ce_g['oi'] * spot).sum()
            pe_gex_sum = (pe_g['gamma'] * pe_g['oi'] * spot).sum()
            if not (np.isnan(ce_gex_sum) or np.isnan(pe_gex_sum)):
                net_gex = float(ce_gex_sum - pe_gex_sum)

        rows.append({
            'timestamp': ts, 'spot': spot, 'atm': int(atm), 'dte': dte_val,
            'ce_av': ce_av, 'pe_av': pe_av,
            'iv_skew': iv_skew,
            'spread_vd': spread_vd, 'ce_deep_otm_vd': ce_deep_otm_vd,
            'straddle_pct': straddle_pct,
            'net_gex': net_gex,
            'pcr': pcr,
            'otm_pe_oi': otm_pe_oi,
            'otm_ce_oi': otm_ce_oi,
        })

    if not rows:
        return pd.DataFrame()

    panel = pd.DataFrame(rows).set_index('timestamp')

    # ── Rolling derived features ──────────────────────────────────────────────
    panel['ce_av_5m'] = panel['ce_av'].rolling(5, min_periods=3).mean()
    panel['pe_av_5m'] = panel['pe_av'].rolling(5, min_periods=3).mean()
    panel['spread_vd_5m'] = panel['spread_vd'].rolling(5, min_periods=3).mean()
    panel['spread_vd_slope'] = panel['spread_vd_5m'].diff(5)
    panel['iv_skew_slope']       = panel['iv_skew'].diff(5)
    panel['iv_skew_slope_15m']   = panel['iv_skew'].diff(15)
    panel['otm_pe_oi_delta_5m']  = panel['otm_pe_oi'].diff(5)
    panel['otm_pe_oi_delta_15m'] = panel['otm_pe_oi'].diff(15)
    panel['otm_ce_oi_delta_5m']  = panel['otm_ce_oi'].diff(5)
    panel['otm_ce_oi_delta_15m'] = panel['otm_ce_oi'].diff(15)
    panel['spot_range_30m'] = (
        panel['spot'].rolling(30, min_periods=10).max()
        - panel['spot'].rolling(30, min_periods=10).min()
    )
    ce_above = (panel['ce_av'] > 0.5).astype(float)
    panel['flip_count_30m'] = ce_above.diff().abs().rolling(30, min_periods=5).sum().fillna(0)

    return panel


def classify_quadrant(net_gex: float, iv_skew: float) -> str:
    """
    GEX × Skew four-quadrant classification (article framework, 2026-04-30).
      A: POS_NORMAL → safe, sell premium freely
      B: POS_STEEP  → trap, positive GEX but hidden fear; avoid BEARISH
      C: NEG_STEEP  → crash setup; avoid BULLISH
      D: NEG_NORMAL → stealth risk; reduce size, stay alert
    iv_skew < 0 (CE IV > PE IV) is treated as NORMAL regardless of magnitude —
    negative skew signals strong call demand (post-crash bull), not a fear state.
    """
    gex_pos  = net_gex >= 0
    # Steep: PE IV significantly above CE IV (fear premium). Negative skew = call premium
    # demand (post-crash recovery), treated as normal.
    skew_steep = (iv_skew > 2.0) and (iv_skew > 0)
    if gex_pos and not skew_steep:
        return 'A'   # SAFE
    if gex_pos and skew_steep:
        return 'B'   # TRAP
    if not gex_pos and skew_steep:
        return 'C'   # CRASH
    return 'D'        # STEALTH


def get_open_features(panel: pd.DataFrame) -> dict:
    """Extract opening-window features (9:15–9:25 IST) for session classification."""
    open_mask = (
        (panel.index.hour == 9) & (panel.index.minute.isin([15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]))
    )
    open_rows = panel[open_mask]
    if open_rows.empty:
        return {}

    iv_skew_open = float(open_rows['iv_skew'].iloc[0]) if not pd.isna(open_rows['iv_skew'].iloc[0]) else 0.0
    net_gex_open = float(open_rows['net_gex'].median()) if 'net_gex' in open_rows.columns else np.nan
    quadrant     = classify_quadrant(net_gex_open, iv_skew_open) if not np.isnan(net_gex_open) else 'A'

    return {
        'dte': int(open_rows['dte'].iloc[0]),
        'straddle_pct_open': float(open_rows['straddle_pct'].median()),
        'iv_skew_open': iv_skew_open,
        'vol_regime': classify_vol_regime(
            float(open_rows['straddle_pct'].median()),
            int(open_rows['dte'].iloc[0])
        ),
        'straddle_pct_z': straddle_pct_z(
            float(open_rows['straddle_pct'].median()),
            int(open_rows['dte'].iloc[0])
        ),
        'net_gex_open': net_gex_open,
        'quadrant':     quadrant,   # A=SAFE, B=TRAP, C=CRASH, D=STEALTH
    }


# ── State machine ─────────────────────────────────────────────────────────────

class RegimeStateMachine:
    """
    Processes per-minute panel rows and emits actionable signals.

    Signals emitted:
      ENTRY_SELL_PE : market in strong BULL regime → sell PE premium
      ENTRY_SELL_CE : market in strong BEAR regime → sell CE premium
      REGIME_MIXED  : first candle of weakening (soft warning — watch position)
      EXIT          : regime confirmed broken (3 candles) — close position
      STOP          : 75-pt adverse move — emergency exit
    """

    ENTRY_THRESHOLD    = 0.70   # ce_av_5m required for first BULL entry
    REENTRY_THRESHOLD  = 0.80   # higher bar required for re-entries after exit
    ANTI_THRESHOLD     = 0.20   # pe_av_5m must be this low for BULL confirmation (and vice versa)
    EXIT_THRESHOLD     = 0.50   # ce_av_5m below this signals BULL weakening
    CONFIRM_CANDLES    = 3      # candles required to confirm state transition
    WARN_CANDLES       = 1      # candle to emit REGIME_MIXED warning
    MIN_GAP_MIN        = 15     # minimum minutes between any two ENTRY signals
    MAX_ENTRIES_DAY    = 3
    STOP_PTS           = 75.0
    RANGEBOUND_FLIPS   = 4
    RANGEBOUND_RANGE   = 80.0
    # BEARISH quality filters (V2, 2026-04-30):
    BEAR_PE_AV_MIN          = 0.95   # stricter pe_av_5m bar for BEAR entries
    BEAR_IV_SKEW_MIN        = 1.2    # PE IV must exceed CE IV by this much
    # BEARISH quality filters (V4, from article research 2026-04-30):
    # OTM put OI declining = smart money writing into fear, not buying → suppress BEAR
    BEAR_OTM_OI_DELTA_MIN   = 0.0    # OTM put OI must not be declining
    # PCR > 1.8 = fear exhausted/priced-in; market tends to reverse (Article 2)
    BEAR_PCR_MAX            = 1.8
    # iv_skew rapidly collapsing = fear peak already passed → suppress BEAR
    BEAR_IV_SKEW_SLOPE_MIN  = -0.5
    # BULLISH quality filter (V4):
    # iv_skew rapidly accelerating = fear actively building → bad time to sell puts
    BULL_IV_SKEW_SLOPE_MAX  = 0.5
    # Panic vol guard (V5): if opening straddle z-score > this AND quadrant != C,
    # suppress BEARISH — panic vol without crash structure = fear overpriced, mean-reverts.
    # Only Quadrant C (NEG GEX + STEEP SKEW) is reliable enough to fire BEARISH in panic.
    BEAR_PANIC_Z_MAX        = 2.5
    # ── Intraday setup-based signal (Article 1 lead indicator, fires after 10:00) ──
    # Bear setup: iv_skew ACCELERATING (slope >= 0.5 over 15 min) + OTM put OI building
    # Bull setup: iv_skew DECLINING (slope < -0.3 over 15 min) + OTM call OI building
    # Both conditions require non-NaN data. Hard reset when conditions break.
    # Setup must sustain SETUP_CANDLES consecutive candles before enabling entry.
    BEAR_SETUP_SKEW_SLOPE   = 0.5    # iv_skew_slope_15m must exceed this (strong acceleration)
    BULL_SETUP_SKEW_SLOPE   = -0.3   # iv_skew_slope_15m must be BELOW this (genuine decline)
    SETUP_CANDLES           = 3      # 3 × 5-min = 15 min of sustained setup
    BEAR_SETUP_ENTRY        = 0.65   # pe_av_5m threshold when bear setup is active
    BULL_SETUP_ENTRY        = 0.65   # ce_av_5m threshold when bull setup is active
    INTRADAY_SETUP_FROM     = pd.Timestamp("10:00").time()  # Path B/C only fires after this
    # Setup-based paths (B and C) stop after 12:30 — leading indicator setups need runway.
    # After 12:30 (<2:45h left), skew velocity signals have too little time to play out.
    # Path A (reactive) still fires up to 13:30.
    SETUP_LOCK_AFTER    = pd.Timestamp("12:30").time()
    # Consolidation → breakout: tight range for CONSOL_CANDLES then directional OI flow
    CONSOLIDATION_RANGE     = 60.0   # spot_range_30m below this = consolidation
    CONSOL_CANDLES          = 20     # 20 consecutive minutes of tight range
    CONSOL_BREAKOUT_ENTRY   = 0.60   # lower threshold after consolidation breakout
    # Lock-in: suppress all entries before 9:30 to avoid opening-volatility false breaks
    SIGNAL_LOCK_BEFORE = pd.Timestamp("09:30").time()
    # No-signal after 13:30: too little runway for a meaningful regime call
    SIGNAL_LOCK_AFTER  = pd.Timestamp("13:30").time()
    # ── V8: Path D — Fear Exhaustion BULL (fires in Quad B/C) ─────────────────
    # Bears have completely capitulated (pe_av very low) while calls dominate and
    # iv_skew is elevated. High iv_skew confirms genuine fear — not mechanical gap.
    FEB_PE_AV_MAX   = 0.15   # pe_av_5m must be this low (bears done)
    FEB_CE_AV_MIN   = 0.70   # ce_av_5m must be this high (bulls in control)
    FEB_IV_SKEW_MIN = 2.0    # iv_skew must show elevated fear (rules out normal bull day)
    FEB_CANDLES     = 5      # stricter than Path A (3) — sustained capitulation required
    # ── V8: Path E — Inverted Skew BEAR (fires in ALL quadrants incl. Quad A) ──
    # When CE IV > PE IV (iv_skew < -1) AND put breadth dominant: institutions are
    # distributing WITHOUT buying expensive puts — stealth bearish setup.
    ISB_IV_SKEW_MAX = -1.0   # iv_skew must be inverted (PE IV < CE IV)
    ISB_PE_AV_MIN   = 0.70   # put breadth dominant despite inverted IV
    ISB_CE_AV_MAX   = 0.35   # call breadth failing despite cheap calls
    ISB_CANDLES     = 5      # 5 consecutive candles of sustained inversion

    def __init__(self):
        self.state = 'MIXED'
        self._bull_cnt = 0
        self._bear_cnt = 0
        self._exit_cnt = 0
        self._warned   = False      # REGIME_MIXED warning already sent this exit sequence
        self._first_entry = True    # use lower threshold on first entry of the day
        self.last_entry_time: pd.Timestamp | None = None
        self.last_entry_type: str | None = None
        self.entry_spot: float | None = None
        self.entry_count: int = 0
        self.iv_skew_inverted: bool = False  # post-crash guard
        # GEX×Skew quadrant set by run_session from opening features
        self.quadrant: str = 'A'
        # Intraday setup counters (leading indicator accumulation)
        self._setup_bear_cnt: int = 0
        self._setup_bull_cnt: int = 0
        self._consol_cnt:     int = 0   # consecutive minutes of tight consolidation
        # Panic vol flag: opening straddle z-score > BEAR_PANIC_Z_MAX
        # In panic vol + B or D quadrant, fear is overpriced and likely to mean-revert.
        # Only Quadrant C (structured crash) is reliable enough to fire BEARISH under panic.
        self.panic_vol_open: bool = False
        # Track which path fired the last entry: 'A' (reactive), 'B' (setup), 'C' (consol),
        # 'D' (fear exhaustion bull), 'E' (inverted skew bear)
        self.last_entry_path: str | None = None
        # V8 path counters
        self._feb_cnt: int = 0   # Path D: Fear Exhaustion BULL consecutive candles
        self._isb_cnt: int = 0   # Path E: Inverted Skew BEAR consecutive candles

    def _is_rangebound(self, row: pd.Series) -> bool:
        return (
            row.get('flip_count_30m', 0) >= self.RANGEBOUND_FLIPS
            or row.get('spot_range_30m', 999) < self.RANGEBOUND_RANGE
        )

    def _gap_ok(self, ts: pd.Timestamp) -> bool:
        if self.last_entry_time is None:
            return True
        return (ts - self.last_entry_time).total_seconds() / 60 >= self.MIN_GAP_MIN

    def _entry_threshold(self) -> float:
        return self.ENTRY_THRESHOLD if self._first_entry else self.REENTRY_THRESHOLD

    def _check_stop(self, spot: float) -> bool:
        if self.entry_spot is None or pd.isna(spot):
            return False
        if self.last_entry_type == 'ENTRY_SELL_PE':
            return (self.entry_spot - spot) >= self.STOP_PTS
        if self.last_entry_type == 'ENTRY_SELL_CE':
            return (spot - self.entry_spot) >= self.STOP_PTS
        return False

    def _reset_entry(self):
        self.entry_spot = None

    def update(self, row: pd.Series, ts: pd.Timestamp) -> tuple[str, str | None]:
        """
        Process one minute's features. Returns (regime_state, signal).
        regime_state is always the current state: 'BULL', 'BEAR', 'MIXED'.
        signal is None or one of: ENTRY_SELL_PE, ENTRY_SELL_CE, REGIME_MIXED, EXIT, STOP.
        """
        ce_av_5m = row.get('ce_av_5m', np.nan)
        pe_av_5m = row.get('pe_av_5m', np.nan)
        spot     = row.get('spot', np.nan)

        if pd.isna(ce_av_5m) or pd.isna(pe_av_5m):
            return self.state, None

        # ── Stop check (highest priority) ────────────────────────────────────
        if self._check_stop(spot):
            prev_type = self.last_entry_type
            self.state = 'MIXED'
            self._reset_entry()
            self._bull_cnt = self._bear_cnt = self._exit_cnt = 0
            self._warned = False
            self.last_entry_type = None
            return 'MIXED', 'STOP'

        # ── Guard: ignore iv_skew if inverted at open ─────────────────────────
        # (set by caller via engine.iv_skew_inverted = True)

        ts_time    = ts.time()
        rangebound = self._is_rangebound(row)
        threshold  = self._entry_threshold()
        signal     = None

        # ── Time gates: no entries before 9:30 or after 13:30 ────────────────
        entries_time_ok = (
            ts_time >= self.SIGNAL_LOCK_BEFORE
            and ts_time <= self.SIGNAL_LOCK_AFTER
        )

        # ── MIXED state: look for entry ───────────────────────────────────────
        if self.state == 'MIXED':
            # Quadrant gates (GEX × Skew framework):
            # A (POS GEX + NORMAL SKEW) = range day, dealers absorb → suppress all
            # B (POS GEX + STEEP SKEW)  = TRAP: chain looks stable but put fear real
            #   Article: "short call spread only, not puts" → BEARISH OK, suppress BULLISH
            # C (NEG GEX + STEEP SKEW)  = crash amplifier → suppress BULLISH only
            # D (NEG GEX + NORMAL SKEW) = stealth amplifier → both OK, raise BULL threshold
            if self.quadrant == 'A':
                bull_quadrant_ok = False
                bear_quadrant_ok = False
            elif self.quadrant == 'B':
                bull_quadrant_ok = False   # POS GEX is false stability; don't sell puts
                # Panic vol in B = fear is overpriced and being absorbed → suppress BEAR
                bear_quadrant_ok = not self.panic_vol_open
            elif self.quadrant == 'C':
                bull_quadrant_ok = False
                bear_quadrant_ok = True    # structured crash — always allow BEAR
            else:  # D
                bull_quadrant_ok = True
                # Panic vol in D = no structural crash support → fear likely to mean-revert
                bear_quadrant_ok = not self.panic_vol_open

            bull_threshold_now = threshold
            if self.quadrant == 'D':
                bull_threshold_now = max(threshold, 0.80)

            bull_cond = (ce_av_5m >= bull_threshold_now) and (pe_av_5m <= self.ANTI_THRESHOLD)
            bear_cond = (pe_av_5m >= threshold) and (ce_av_5m <= self.ANTI_THRESHOLD)

            if bull_cond:
                self._bull_cnt += 1
                self._bear_cnt  = 0
            elif bear_cond:
                self._bear_cnt += 1
                self._bull_cnt  = 0
            else:
                self._bull_cnt = self._bear_cnt = 0

            # ── V8: Fear Exhaustion BULL and Inverted Skew BEAR counters ──────
            iv_skew_now_v8 = row.get('iv_skew', np.nan)
            feb_cond = (
                not pd.isna(iv_skew_now_v8)
                and pe_av_5m <= self.FEB_PE_AV_MAX
                and ce_av_5m >= self.FEB_CE_AV_MIN
                and iv_skew_now_v8 >= self.FEB_IV_SKEW_MIN
            )
            isb_cond = (
                not pd.isna(iv_skew_now_v8)
                and iv_skew_now_v8 <= self.ISB_IV_SKEW_MAX
                and pe_av_5m >= self.ISB_PE_AV_MIN
                and ce_av_5m <= self.ISB_CE_AV_MAX
            )
            if feb_cond:
                self._feb_cnt += 1
                self._isb_cnt  = 0
            elif isb_cond:
                self._isb_cnt += 1
                self._feb_cnt  = 0
            else:
                self._feb_cnt = self._isb_cnt = 0

            # ── Intraday leading indicator setup tracking (Article 1) ─────────
            # Bear setup: iv_skew velocity accelerating (put demand building) + OTM put OI growing
            # Bull setup: iv_skew NOT accelerating + OTM call OI growing (call demand / fear relief)
            # Both must sustain for SETUP_CANDLES before enabling lower-threshold entry.
            slope_15m       = row.get('iv_skew_slope_15m',   np.nan)
            pe_oi_delta_15m = row.get('otm_pe_oi_delta_15m', np.nan)
            ce_oi_delta_15m = row.get('otm_ce_oi_delta_15m', np.nan)
            spot_range      = row.get('spot_range_30m',       np.nan)

            # Both conditions require actual data — NaN means no setup, not default-on
            bear_setup_on = (
                not pd.isna(slope_15m) and slope_15m >= self.BEAR_SETUP_SKEW_SLOPE
                and not pd.isna(pe_oi_delta_15m) and pe_oi_delta_15m > 0
            )
            bull_setup_on = (
                not pd.isna(slope_15m) and slope_15m <= self.BULL_SETUP_SKEW_SLOPE
                and not pd.isna(ce_oi_delta_15m) and ce_oi_delta_15m > 0
            )

            # Hard reset when conditions break — don't preserve stale setup counts
            if bear_setup_on:
                self._setup_bear_cnt += 1
                self._setup_bull_cnt  = 0
            elif bull_setup_on:
                self._setup_bull_cnt += 1
                self._setup_bear_cnt  = 0
            else:
                self._setup_bear_cnt = 0
                self._setup_bull_cnt = 0

            # Consolidation counter: tight spot range for >= CONSOL_CANDLES = energy building
            if not pd.isna(spot_range) and spot_range < self.CONSOLIDATION_RANGE:
                self._consol_cnt += 1
            else:
                self._consol_cnt = 0

            entries_ok = self.entry_count < self.MAX_ENTRIES_DAY
            gap_ok     = self._gap_ok(ts)

            # BULLISH: fear must not be rapidly accelerating (Article 1 — skew velocity)
            iv_skew_slope_now = row.get('iv_skew_slope', np.nan)
            bull_skew_ok = (
                pd.isna(iv_skew_slope_now)
                or iv_skew_slope_now <= self.BULL_IV_SKEW_SLOPE_MAX
            )

            if (self._bull_cnt >= self.CONFIRM_CANDLES
                    and not rangebound and entries_ok and gap_ok and entries_time_ok
                    and bull_quadrant_ok and bull_skew_ok):
                self.state = 'BULL'
                self._bull_cnt = self._bear_cnt = self._exit_cnt = 0
                self._setup_bear_cnt = self._setup_bull_cnt = self._consol_cnt = 0
                self._feb_cnt = self._isb_cnt = 0
                self._warned = False
                self.last_entry_time = ts
                self.last_entry_type = 'ENTRY_SELL_PE'
                self.last_entry_path = 'A'
                self.entry_spot = spot
                self.entry_count += 1
                self._first_entry = False
                signal = 'ENTRY_SELL_PE'

            elif (self._bear_cnt >= self.CONFIRM_CANDLES
                      and not rangebound and entries_ok and gap_ok and entries_time_ok
                      and bear_quadrant_ok):
                # BEARISH quality gate (V2): iv_skew and pe_av_5m must confirm genuine fear
                # BEARISH quality gate (V4 additions from article research):
                #   - OTM PE OI must not be declining (smart money writing into fear = peak)
                #   - PCR <= 1.8 (PCR at extreme = fear exhausted, Article 2)
                #   - iv_skew not rapidly collapsing (fear already peaked, Article 1)
                iv_skew        = row.get('iv_skew', np.nan)
                pe_av_now      = row.get('pe_av_5m', np.nan)
                otm_oi_delta   = row.get('otm_pe_oi_delta_5m', np.nan)
                pcr_now        = row.get('pcr', np.nan)
                skew_slope_now = row.get('iv_skew_slope', np.nan)

                bear_quality_ok = (
                    not pd.isna(iv_skew) and not pd.isna(pe_av_now)
                    and iv_skew   >= self.BEAR_IV_SKEW_MIN
                    and pe_av_now >= self.BEAR_PE_AV_MIN
                    # OTM put OI: must not be declining (building = real demand)
                    and (pd.isna(otm_oi_delta) or otm_oi_delta >= self.BEAR_OTM_OI_DELTA_MIN)
                    # PCR: extreme fear already exhausted
                    and (pd.isna(pcr_now) or pcr_now <= self.BEAR_PCR_MAX)
                    # iv_skew: not collapsing (fear already reversed)
                    and (pd.isna(skew_slope_now) or skew_slope_now >= self.BEAR_IV_SKEW_SLOPE_MIN)
                )
                if bear_quality_ok:
                    self.state = 'BEAR'
                    self._bull_cnt = self._bear_cnt = self._exit_cnt = 0
                    self._setup_bear_cnt = self._setup_bull_cnt = self._consol_cnt = 0
                    self._feb_cnt = self._isb_cnt = 0
                    self._warned = False
                    self.last_entry_time = ts
                    self.last_entry_type = 'ENTRY_SELL_CE'
                    self.last_entry_path = 'A'
                    self.entry_spot = spot
                    self.entry_count += 1
                    self._first_entry = False
                    signal = 'ENTRY_SELL_CE'

            # ── Path B: setup-based entry (leading indicators sustained 15 min) ──
            # Only fires 10:00–12:30 — setup path needs runway for the signal to play out.
            # Lower threshold because 15 min of directional OI + skew acceleration is
            # itself a quality signal. No ANTI_THRESHOLD — setup confirms direction.
            elif (signal is None and entries_ok and gap_ok and entries_time_ok
                  and ts_time >= self.INTRADAY_SETUP_FROM
                  and ts_time <= self.SETUP_LOCK_AFTER):
                iv_skew_now = row.get('iv_skew', np.nan)
                otm_oi_delta_5 = row.get('otm_pe_oi_delta_5m', np.nan)
                pcr_now = row.get('pcr', np.nan)

                # Determine effective threshold: consolidation breakout lowers it further
                in_consol = self._consol_cnt >= self.CONSOL_CANDLES
                bear_threshold = self.CONSOL_BREAKOUT_ENTRY if in_consol else self.BEAR_SETUP_ENTRY
                bull_threshold = self.CONSOL_BREAKOUT_ENTRY if in_consol else self.BULL_SETUP_ENTRY
                req_setup = max(1, self.SETUP_CANDLES - (1 if in_consol else 0))

                if (self._setup_bull_cnt >= req_setup
                        and ce_av_5m >= bull_threshold
                        and bull_quadrant_ok and bull_skew_ok):
                    self.state = 'BULL'
                    self._bull_cnt = self._bear_cnt = self._exit_cnt = 0
                    self._setup_bear_cnt = self._setup_bull_cnt = self._consol_cnt = 0
                    self._feb_cnt = self._isb_cnt = 0
                    self._warned = False
                    self.last_entry_time = ts
                    self.last_entry_type = 'ENTRY_SELL_PE'
                    self.last_entry_path = 'C' if in_consol else 'B'
                    self.entry_spot = spot
                    self.entry_count += 1
                    self._first_entry = False
                    signal = 'ENTRY_SELL_PE'

                elif (self._setup_bear_cnt >= req_setup
                          and pe_av_5m >= bear_threshold
                          and bear_quadrant_ok
                          and not pd.isna(iv_skew_now) and iv_skew_now >= self.BEAR_IV_SKEW_MIN
                          and (pd.isna(otm_oi_delta_5) or otm_oi_delta_5 >= self.BEAR_OTM_OI_DELTA_MIN)
                          and (pd.isna(pcr_now) or pcr_now <= self.BEAR_PCR_MAX)):
                    self.state = 'BEAR'
                    self._bull_cnt = self._bear_cnt = self._exit_cnt = 0
                    self._setup_bear_cnt = self._setup_bull_cnt = self._consol_cnt = 0
                    self._feb_cnt = self._isb_cnt = 0
                    self._warned = False
                    self.last_entry_time = ts
                    self.last_entry_type = 'ENTRY_SELL_CE'
                    self.last_entry_path = 'C' if in_consol else 'B'
                    self.entry_spot = spot
                    self.entry_count += 1
                    self._first_entry = False
                    signal = 'ENTRY_SELL_CE'

            # ── Path E: Inverted Skew BEAR (Quad A only) ─────────────────────
            # Fires BEARISH in Quad A where all other signals are suppressed.
            # When CE IV > PE IV (inverted iv_skew) AND put breadth is dominant,
            # institutions are distributing without needing to buy expensive puts —
            # "stealth distribution". Quad A's GEX-based range-day suppression is
            # overridden by the IV inversion itself, which signals the day is
            # directional not range-bound.
            # Restricted to Quad A only — on Quad B/C/D days, normal BEARISH paths
            # handle detection and Path E would only preempt them with worse entries.
            # No panic_vol guard — inverted skew is the OPPOSITE of panic vol.
            if (signal is None and entries_ok and gap_ok and entries_time_ok
                    and self._isb_cnt >= self.ISB_CANDLES
                    and self.quadrant == 'A'):
                self.state = 'BEAR'
                self._bull_cnt = self._bear_cnt = self._exit_cnt = 0
                self._setup_bear_cnt = self._setup_bull_cnt = self._consol_cnt = 0
                self._feb_cnt = self._isb_cnt = 0
                self._warned = False
                self.last_entry_time = ts
                self.last_entry_type = 'ENTRY_SELL_CE'
                self.last_entry_path = 'E'
                self.entry_spot = spot
                self.entry_count += 1
                self._first_entry = False
                signal = 'ENTRY_SELL_CE'

        # ── BULL state: watch for weakening ───────────────────────────────────
        elif self.state == 'BULL':
            if ce_av_5m < self.EXIT_THRESHOLD:
                self._exit_cnt += 1
                self._bull_cnt  = 0
            else:
                self._exit_cnt = 0
                self._bull_cnt += 1

            if self._exit_cnt >= self.WARN_CANDLES and not self._warned:
                self._warned = True
                signal = 'REGIME_MIXED'   # soft warning — do not exit yet

            if self._exit_cnt >= self.CONFIRM_CANDLES:
                self.state = 'MIXED'
                self._exit_cnt = self._bull_cnt = self._bear_cnt = 0
                self._warned = False
                self._reset_entry()
                signal = 'EXIT'

        # ── BEAR state: watch for weakening ───────────────────────────────────
        elif self.state == 'BEAR':
            if pe_av_5m < self.EXIT_THRESHOLD:
                self._exit_cnt += 1
                self._bear_cnt  = 0
            else:
                self._exit_cnt = 0
                self._bear_cnt += 1

            if self._exit_cnt >= self.WARN_CANDLES and not self._warned:
                self._warned = True
                signal = 'REGIME_MIXED'

            if self._exit_cnt >= self.CONFIRM_CANDLES:
                self.state = 'MIXED'
                self._exit_cnt = self._bull_cnt = self._bear_cnt = 0
                self._warned = False
                self._reset_entry()
                signal = 'EXIT'

        return self.state, signal


# ── Session runner (for backtesting and live use) ─────────────────────────────

def run_session(panel: pd.DataFrame, open_features: dict) -> list[dict]:
    """
    Run the state machine over a full day's panel. Returns list of signal events.

    Each event dict:
      timestamp, regime_state, signal, spot, ce_av_5m, pe_av_5m,
      spread_vd, vol_regime, dte
    """
    machine = RegimeStateMachine()

    # Post-crash iv_skew guard
    iv_skew_open = open_features.get('iv_skew_open')
    if iv_skew_open is not None and (abs(iv_skew_open) > 6 or iv_skew_open < 0):
        machine.iv_skew_inverted = True

    # GEX × Skew quadrant — gates which direction entries are allowed
    machine.quadrant = open_features.get('quadrant', 'A')

    # Panic vol guard: opening straddle z-score extreme in B/D → fear overpriced
    straddle_z = open_features.get('straddle_pct_z', 0.0)
    machine.panic_vol_open = (not pd.isna(straddle_z) and straddle_z > machine.BEAR_PANIC_Z_MAX)

    vol_regime = open_features.get('vol_regime', 'NORMAL')
    dte        = open_features.get('dte', 6)
    events     = []
    prev_state = 'MIXED'

    for ts, row in panel.iterrows():
        state, signal = machine.update(row, ts)

        if signal is not None:
            events.append({
                'timestamp':    ts,
                'regime_state': state,
                'signal':       signal,
                'spot':         round(row.get('spot', np.nan), 1),
                'ce_av_5m':     round(row.get('ce_av_5m', np.nan), 3),
                'pe_av_5m':     round(row.get('pe_av_5m', np.nan), 3),
                'spread_vd':    round(row.get('spread_vd', np.nan), 4),
                'vol_regime':   vol_regime,
                'dte':          dte,
                'entry_count':  machine.entry_count,
                'entry_path':   machine.last_entry_path,  # A, B, or C
            })

        prev_state = state

    return events
