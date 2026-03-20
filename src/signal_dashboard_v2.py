"""
Nifty Options Signal Dashboard V2 (V14 Engine)
===============================================
Streamlit dashboard with:
  - Regime classification (SELLER / BUYER / MIXED)
  - ATM straddle premium tracking vs historical baseline
  - IV analysis with percentile ranking
  - V14 sell signals (SELL PE / SELL CE)
  - Regime history timeline

Fetches live CSV from PythonAnywhere, runs V14 engine, displays results.
"""

import os
import sys
import tempfile
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intraday_engine_v14 import load_artifacts, process_day


# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Nifty V14 Signal Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("Nifty Intraday Signal Dashboard (V14)")


# ============================================================================
# LOAD ARTIFACTS (cached)
# ============================================================================
@st.cache_resource
def _load_artifacts():
    return load_artifacts()


artifacts = _load_artifacts()


# ============================================================================
# FETCH LIVE CSV
# ============================================================================
def fetch_live_csv():
    base_url = st.secrets["PYTHONANYWHERE_URL"]
    api_token = st.secrets["API_TOKEN"]
    url = f"{base_url}/live-csv?token={api_token}"

    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to fetch CSV from PythonAnywhere: {e}")
        return None

    today_str = datetime.now().strftime('%Y%m%d')
    tmp_path = os.path.join(
        tempfile.gettempdir(), f'{today_str}_nifty_iv_data.csv',
    )
    with open(tmp_path, 'wb') as f:
        f.write(resp.content)
    return tmp_path


# ============================================================================
# CHARTS
# ============================================================================
def create_spot_chart(df, signals_df):
    fig, ax = plt.subplots(figsize=(10, 4))
    timestamps = pd.to_datetime(df['timestamp'])

    ax.plot(timestamps, df['spot'], color='#1f77b4', linewidth=1.2, label='Spot')

    sell_pe = signals_df[signals_df['v14_signal'] == 'SELL PE']
    sell_ce = signals_df[signals_df['v14_signal'] == 'SELL CE']

    if len(sell_pe) > 0:
        ax.scatter(
            pd.to_datetime(sell_pe['timestamp']), sell_pe['spot'],
            marker='^', color='#2e7d32', s=100, zorder=5, label='SELL PE',
        )
    if len(sell_ce) > 0:
        ax.scatter(
            pd.to_datetime(sell_ce['timestamp']), sell_ce['spot'],
            marker='v', color='#c62828', s=100, zorder=5, label='SELL CE',
        )

    ax.set_ylabel('Spot Price')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    plt.xticks(rotation=45, fontsize=8)
    ax.set_title('Spot Price + Sell Signals', fontsize=11)
    fig.tight_layout()
    return fig


def create_straddle_chart(df, baseline_curve):
    fig, ax = plt.subplots(figsize=(10, 4))
    timestamps = pd.to_datetime(df['timestamp'])

    ax.plot(
        timestamps, df['atm_straddle_pct'],
        color='#e65100', linewidth=1.4, label='Actual Straddle %',
    )

    if baseline_curve is not None and len(baseline_curve) > 0:
        bucket_times = []
        bucket_vals = []
        day = timestamps.iloc[0].date()
        for bucket_str, val in baseline_curve.items():
            h, m = map(int, bucket_str.split(':'))
            bucket_times.append(pd.Timestamp(day).replace(hour=h, minute=m))
            bucket_vals.append(val)
        ax.plot(
            bucket_times, bucket_vals,
            color='#616161', linewidth=1.2, linestyle='--',
            label='Baseline (median for DTE)',
        )

    ax.set_ylabel('Straddle Premium (% of spot)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    plt.xticks(rotation=45, fontsize=8)
    ax.set_title('ATM Straddle Premium vs Historical Norm', fontsize=11)
    fig.tight_layout()
    return fig


def create_iv_chart(df, baseline):
    fig, ax = plt.subplots(figsize=(10, 4))
    timestamps = pd.to_datetime(df['timestamp'])

    ax.plot(
        timestamps, df['avg_iv'],
        color='#6a1b9a', linewidth=1.4, label='Avg IV',
    )

    dte = int(df['dte'].iloc[0]) if 'dte' in df.columns else None
    if baseline is not None and dte is not None:
        dist = baseline.get('iv_distributions', {})
        dte_key = int(dte)
        if dte_key not in dist:
            candidates = sorted(dist.keys())
            if candidates:
                dte_key = min(candidates, key=lambda x: abs(x - dte))
        if dte_key in dist:
            d = dist[dte_key]
            ax.axhline(d['p50'], color='#9e9e9e', linestyle='--',
                       linewidth=0.8, label=f'P50 ({d["p50"]:.1f})')
            ax.axhline(d['p75'], color='#ff9800', linestyle='--',
                       linewidth=0.8, label=f'P75 ({d["p75"]:.1f})')
            ax.axhline(d['p90'], color='#f44336', linestyle='--',
                       linewidth=0.8, label=f'P90 ({d["p90"]:.1f})')

    ax.set_ylabel('Implied Volatility')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    plt.xticks(rotation=45, fontsize=8)
    ax.set_title('IV Trend + Historical Percentiles', fontsize=11)
    fig.tight_layout()
    return fig


# ============================================================================
# SIGNAL TABLE HIGHLIGHTING
# ============================================================================
def _highlight_signals(row):
    sig = row.get('v14_signal', 'NO TRADE')
    n = len(row)
    if sig == 'SELL PE':
        return ['background-color: #c8e6c9'] * n
    elif sig == 'SELL CE':
        return ['background-color: #ffcdd2'] * n
    return [''] * n


# ============================================================================
# REGIME BADGE HELPER
# ============================================================================
_REGIME_COLORS = {
    'SELLER': ('#2e7d32', '#e8f5e9', 'Conditions favor option selling'),
    'BUYER': ('#c62828', '#ffebee', 'Premiums expanding — avoid selling'),
    'MIXED': ('#f57f17', '#fff8e1', 'Caution — only high-confidence sells'),
}


def _regime_badge(regime, score):
    color, bg, desc = _REGIME_COLORS.get(regime, ('#757575', '#f5f5f5', ''))
    st.markdown(
        f"""
        <div style="background-color:{bg}; border-left: 6px solid {color};
                    padding: 16px 24px; border-radius: 6px; margin-bottom: 12px;">
            <span style="font-size: 28px; font-weight: 700; color: {color};">
                {regime}'S DAY
            </span>
            <span style="font-size: 16px; color: #616161; margin-left: 16px;">
                Score: {score:+.0f}
            </span>
            <br>
            <span style="font-size: 14px; color: #757575;">{desc}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# MAIN UI
# ============================================================================

col_btn, col_time = st.columns([1, 5])
with col_btn:
    refresh_clicked = st.button("Refresh Data")
with col_time:
    if 'last_refresh' in st.session_state:
        st.caption(f"Last refreshed: {st.session_state['last_refresh']}")

if refresh_clicked or 'v14_result' not in st.session_state:
    with st.spinner("Fetching live data & running V14 engine ..."):
        csv_path = fetch_live_csv()
        if csv_path is not None:
            result = process_day(csv_path, artifacts, verbose=False)
            if result is not None:
                st.session_state['v14_result'] = result
                st.session_state['last_refresh'] = (
                    datetime.now().strftime('%H:%M:%S')
                )
            else:
                st.error("Could not process CSV — check data.")

if 'v14_result' in st.session_state:
    res = st.session_state['v14_result']
    df = res['result_df']
    signals_df = res['signals']
    baseline = artifacts.get('baseline')

    # ── Row 1: Regime Banner ──
    _regime_badge(res['regime'], res['regime_score'])

    # ── Row 2: Key Metrics ──
    m1, m2, m3, m4 = st.columns(4)
    straddle_val = res['atm_straddle_premium']
    straddle_bl = res['straddle_vs_baseline']
    bl_str = f"{straddle_bl:+.1%}" if not np.isnan(straddle_bl) else "N/A"
    m1.metric("ATM Straddle", f"{straddle_val:.2f} Rs", bl_str)

    iv_val = res['current_iv']
    iv_pct = res['iv_percentile']
    pct_str = f"P{iv_pct:.0f}" if not np.isnan(iv_pct) else "N/A"
    m2.metric("IV Level", f"{iv_val:.2f}", pct_str)

    m3.metric("DTE", str(res['dte']))
    m4.metric("Regime Score", f"{res['regime_score']:+.0f}")

    # ── Row 3: Three Charts ──
    c1, c2, c3 = st.columns(3)

    with c1:
        fig1 = create_spot_chart(df, signals_df)
        st.pyplot(fig1)
        plt.close(fig1)

    with c2:
        fig2 = create_straddle_chart(df, res.get('baseline_straddle_curve'))
        st.pyplot(fig2)
        plt.close(fig2)

    with c3:
        fig3 = create_iv_chart(df, baseline)
        st.pyplot(fig3)
        plt.close(fig3)

    # ── Row 4: Signal Alerts ──
    st.subheader("Sell Signal Alerts")

    if len(signals_df) > 0:
        display_cols = [
            'timestamp', 'v14_signal', 'spot', 'final_signal',
            'signal_confidence', 'regime', 'regime_score',
            'bull_prob', 'bear_prob',
        ]
        available = [c for c in display_cols if c in signals_df.columns]
        display_df = signals_df[available].copy()

        if pd.api.types.is_datetime64_any_dtype(display_df['timestamp']):
            display_df['timestamp'] = (
                display_df['timestamp'].dt.strftime('%H:%M:%S')
            )
        for pc in ['bull_prob', 'bear_prob']:
            if pc in display_df.columns:
                display_df[pc] = display_df[pc].round(4)
        if 'spot' in display_df.columns:
            display_df['spot'] = display_df['spot'].round(2)
        display_df = display_df.reset_index(drop=True)

        styled = display_df.style.apply(_highlight_signals, axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True)
    else:
        st.info("No sell signals generated yet.")

    # ── Signal Summary ──
    sm1, sm2, sm3, sm4 = st.columns(4)
    n_sell_pe = (signals_df['v14_signal'] == 'SELL PE').sum() if len(signals_df) > 0 else 0
    n_sell_ce = (signals_df['v14_signal'] == 'SELL CE').sum() if len(signals_df) > 0 else 0
    sm1.metric("Total V14 Signals", len(signals_df))
    sm2.metric("SELL PE", n_sell_pe)
    sm3.metric("SELL CE", n_sell_ce)

    v13_all = df[df['final_signal'] != 'NEUTRAL']
    sm4.metric("V13 Signals (pre-filter)", len(v13_all))

    # ── Row 5: Regime History ──
    st.subheader("Regime History")
    rh = res.get('regime_history', [])
    if rh:
        rh_rows = []
        for phase in rh:
            s = pd.to_datetime(phase['start']).strftime('%H:%M')
            e = pd.to_datetime(phase['end']).strftime('%H:%M')
            rh_rows.append({
                'Start': s,
                'End': e,
                'Regime': phase['regime'],
                'Duration': f"{(pd.to_datetime(phase['end']) - pd.to_datetime(phase['start'])).total_seconds() / 60:.0f} min",
            })
        st.dataframe(
            pd.DataFrame(rh_rows), use_container_width=True, hide_index=True,
        )
    else:
        st.info("No regime data available.")

    # ── Row 6: Regime Detail (expandable) ──
    with st.expander("Regime Component Details"):
        det = res.get('regime_details', {})
        d1, d2, d3, d4 = st.columns(4)
        d1.metric(
            "Straddle Trend (15m)",
            f"{det.get('straddle_trend_15', 0):.4f}",
        )
        d2.metric(
            "Straddle vs Norm",
            f"{det.get('straddle_vs_norm', 0):+.1%}",
        )
        d3.metric(
            "IV Trend (15m)",
            f"{det.get('iv_trend_15', 0):.2f}",
        )
        d4.metric(
            "Straddle/Spot Ratio",
            f"{det.get('straddle_spot_ratio', 0):.3f}",
        )

    # ── Row 7: Full Data (expandable) ──
    with st.expander("Full Data (All Timestamps)"):
        full_cols = [
            'timestamp', 'spot', 'atm_straddle_premium', 'atm_straddle_pct',
            'avg_iv', 'regime', 'regime_score', 'v14_signal',
            'final_signal', 'bull_prob', 'bear_prob',
        ]
        available_full = [c for c in full_cols if c in df.columns]
        full_df = df[available_full].copy()

        if pd.api.types.is_datetime64_any_dtype(full_df['timestamp']):
            full_df['timestamp'] = full_df['timestamp'].dt.strftime('%H:%M:%S')
        for pc in ['bull_prob', 'bear_prob', 'atm_straddle_pct']:
            if pc in full_df.columns:
                full_df[pc] = full_df[pc].round(4)
        if 'spot' in full_df.columns:
            full_df['spot'] = full_df['spot'].round(2)
        if 'atm_straddle_premium' in full_df.columns:
            full_df['atm_straddle_premium'] = (
                full_df['atm_straddle_premium'].round(2)
            )
        full_df = full_df.reset_index(drop=True)

        st.dataframe(full_df, use_container_width=True, hide_index=True,
                      height=400)

else:
    st.info("Click **Refresh Data** to fetch the latest signals.")
