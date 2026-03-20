"""
Nifty Options Signal Dashboard (V10)
=====================================
Streamlit app that fetches live IV data from PythonAnywhere,
runs the V10 signal generator, and displays results with
a dual-subplot chart and color-coded signal table.
"""

import os
import sys
import tempfile
from datetime import datetime

import joblib
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- Import signal generator (lives in the same repo directory) ---
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from options_signal_generator import process_new_day


# ============================================================================
# CONFIG
# ============================================================================
DISPLAY_COLS = [
    'timestamp', 'spot', 'bull_prob', 'bear_prob',
    'final_signal', 'signal_confidence'
]


# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(page_title="Nifty Signal Dashboard", layout="wide")
st.title("📊 Nifty Momentum Signal Dashboard")


# ============================================================================
# LOAD MODEL (cached — loads only once, survives reruns)
# ============================================================================
@st.cache_resource
def load_artifacts():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v10_model.pkl')
    return joblib.load(model_path)


artifacts = load_artifacts()


# ============================================================================
# FETCH LIVE CSV FROM PYTHONANYWHERE
# ============================================================================
def fetch_live_csv():
    """
    Fetches today's CSV from PythonAnywhere Flask endpoint.
    Returns temp file path, or None on failure.
    """
    base_url = st.secrets["PYTHONANYWHERE_URL"]
    api_token = st.secrets["API_TOKEN"]
    url = f"{base_url}/live-csv?token={api_token}"

    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        st.error(f"❌ Failed to fetch CSV from PythonAnywhere: {e}")
        return None

    today_str = datetime.now().strftime('%Y%m%d')
    tmp_path = os.path.join(tempfile.gettempdir(), f'{today_str}_nifty_iv_data.csv')
    with open(tmp_path, 'wb') as f:
        f.write(resp.content)
    return tmp_path


# ============================================================================
# CHART: Spot Price + Bull/Bear Probabilities (Matplotlib, mobile-friendly)
# ============================================================================
def create_chart(result_df):
    """
    Dual-subplot Matplotlib chart — clean on mobile.
    Top subplot: Spot price with signal markers.
    Bottom subplot: Bull & Bear probabilities.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                    gridspec_kw={'height_ratios': [2, 1]})

    timestamps = result_df['timestamp']

    # ── Top: Spot Price ──
    ax1.plot(timestamps, result_df['spot'], color='#1f77b4', linewidth=1.2, label='Spot')

    bull_signals = result_df[result_df['final_signal'] == 'BULLISH']
    bear_signals = result_df[result_df['final_signal'] == 'BEARISH']

    if len(bull_signals) > 0:
        ax1.scatter(bull_signals['timestamp'], bull_signals['spot'],
                    marker='^', color='#2e7d32', s=80, zorder=5, label='BULLISH')
    if len(bear_signals) > 0:
        ax1.scatter(bear_signals['timestamp'], bear_signals['spot'],
                    marker='v', color='#c62828', s=80, zorder=5, label='BEARISH')

    ax1.set_ylabel('Spot Price')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))

    # ── Bottom: Probabilities ──
    ax2.plot(timestamps, result_df['bull_prob'], color='#2e7d32',
             linewidth=1.2, label='Bull Prob')
    ax2.plot(timestamps, result_df['bear_prob'], color='#c62828',
             linewidth=1.2, label='Bear Prob')
    ax2.set_ylabel('Probability')
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('Time')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)

    # ── Format x-axis ──
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax2.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    plt.xticks(rotation=45, fontsize=8)

    fig.suptitle('Nifty Spot Price & Signal Probabilities', fontsize=12, y=0.98)
    fig.tight_layout()
    ax2.set_xlim(result_df['timestamp'].min(), result_df['timestamp'].max())
    return fig


# ============================================================================
# ROW HIGHLIGHTING LOGIC
# ============================================================================
def highlight_signals(row):
    """
    CSS styles per row:
      Deep green/red   → strongest signals
      Light green/red  → regular strong signals
      Empty            → normal rows
    """
    signal = row['final_signal']
    confidence = row['signal_confidence']
    bull_prob = row.get('bull_prob', 0.5)
    bear_prob = row.get('bear_prob', 0.5)
    n_cols = len(row)

    # Deep condition (strongest)
    is_deep = False
    if signal == 'BULLISH':
        if confidence == 'high' or (bear_prob <= 0.1 and bull_prob >= 0.6):
            is_deep = True
    elif signal == 'BEARISH':
        if confidence == 'high' or (bull_prob <= 0.1 and bear_prob >= 0.6):
            is_deep = True

    # Light condition
    is_light = False
    if signal == 'BULLISH':
        if confidence == 'high' or bear_prob <= 0.1:
            is_light = True
    elif signal == 'BEARISH':
        if confidence == 'high' or bull_prob <= 0.1:
            is_light = True

    # Deep takes priority over light
    if is_deep and signal == 'BULLISH':
        return ['background-color: #2e7d32; color: white'] * n_cols
    elif is_deep and signal == 'BEARISH':
        return ['background-color: #c62828; color: white'] * n_cols
    elif is_light and signal == 'BULLISH':
        return ['background-color: #c8e6c9'] * n_cols
    elif is_light and signal == 'BEARISH':
        return ['background-color: #ffcdd2'] * n_cols
    else:
        return [''] * n_cols


# ============================================================================
# MAIN UI
# ============================================================================

# --- Refresh button + last-refresh time ---
col_btn, col_time = st.columns([1, 5])
with col_btn:
    refresh_clicked = st.button("🔄 Refresh Data")
with col_time:
    if 'last_refresh' in st.session_state:
        st.caption(f"Last refreshed: {st.session_state['last_refresh']}")

# --- Fetch & process on first load OR button click ---
if refresh_clicked or 'result_df' not in st.session_state:
    with st.spinner("⏳ Fetching live data & running signal generator..."):
        csv_path = fetch_live_csv()
        if csv_path is not None:
            result_df = process_new_day(csv_path, artifacts, verbose=False)
            if result_df is not None and len(result_df) > 0:
                st.session_state['result_df'] = result_df
                st.session_state['last_refresh'] = datetime.now().strftime('%H:%M:%S')
            else:
                st.error("Could not process CSV — check if sufficient data exists.")

# --- Display everything if data is available ---
if 'result_df' in st.session_state:
    result_df = st.session_state['result_df']
    signals = result_df[result_df['final_signal'] != 'NEUTRAL'].copy()

    # ── Chart ──
    st.pyplot(create_chart(result_df))
    plt.close()

    # ── Filtered signal table (highlighted) ──
    st.subheader("🎯 Signal Alerts")
    if len(signals) > 0:
        display_df = signals[DISPLAY_COLS].copy()

        if pd.api.types.is_datetime64_any_dtype(display_df['timestamp']):
            display_df['timestamp'] = display_df['timestamp'].dt.strftime('%H:%M:%S')

        display_df['bull_prob'] = display_df['bull_prob'].round(4)
        display_df['bear_prob'] = display_df['bear_prob'].round(4)
        display_df['spot'] = display_df['spot'].round(2)
        display_df = display_df.reset_index(drop=True)

        styled = display_df.style.apply(highlight_signals, axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True)
    else:
        st.warning("No non-NEUTRAL signals found yet.")

    # ── Summary metrics ──
    st.markdown("### 📊 Signal Summary")
    n_bull = (signals['final_signal'] == 'BULLISH').sum()
    n_bear = (signals['final_signal'] == 'BEARISH').sum()
    n_hc = (signals['signal_confidence'] == 'high').sum()

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Total Signals", len(signals))
    mc2.metric("Bullish", n_bull)
    mc3.metric("Bearish", n_bear)
    mc4.metric("High Confidence", n_hc)

    # ── Full data table (all timestamps, no filtering) ──
    st.divider()
    st.subheader("📋 Full Data (All Timestamps)")

    full_df = result_df[DISPLAY_COLS].copy()

    if pd.api.types.is_datetime64_any_dtype(full_df['timestamp']):
        full_df['timestamp'] = full_df['timestamp'].dt.strftime('%H:%M:%S')

    full_df['bull_prob'] = full_df['bull_prob'].round(4)
    full_df['bear_prob'] = full_df['bear_prob'].round(4)
    full_df['spot'] = full_df['spot'].round(2)
    full_df = full_df.reset_index(drop=True)

    st.dataframe(full_df, use_container_width=True, hide_index=True, height=400)

else:
    st.info("👆 Click **Refresh Data** to fetch the latest signals.")
