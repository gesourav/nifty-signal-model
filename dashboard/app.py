"""
Layer1 Backtest Dashboard — Flask backend.

Run:
    cd dashboard
    python app.py
Then open http://localhost:5050
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

# ── Make production/layer1_engine importable ─────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "production"))

from layer1_engine import (   # noqa: E402
    build_minute_df, morning_features, snapshot_features,
    greek_features, _add_engineered, predict_day,
)

from flag_engine import compute_flags, summary_score, STOP_PTS  # noqa: E402
from llm_narrator import narrate_signal, narrate_postmortem     # noqa: E402
from feature_glossary import (                                   # noqa: E402
    feat_meta, key_signal_meta,
)

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = ROOT / "models" / "layer1_v1.pkl"
UPLOAD_DIR = Path("/tmp/nifty_dashboard_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

TAU = 0.65

# 15-minute monitoring step grid — 10:30, 10:45, ..., 15:00, 15:05
STEP_TIMES_IST = [
    "10:30", "10:45", "11:00", "11:15", "11:30", "11:45",
    "12:00", "12:15", "12:30", "12:45", "13:00", "13:15",
    "13:30", "13:45", "14:00", "14:15", "14:30", "14:45",
    "15:00", "15:05",
]

app = Flask(__name__, static_folder="static", static_url_path="")

# ── In-memory session cache ──────────────────────────────────────────────────
SESSIONS: dict[str, dict[str, Any]] = {}

if not MODEL_PATH.exists():
    print(f"WARNING: model not found at {MODEL_PATH}")
    ARTIFACT = None
else:
    print(f"Loading model from {MODEL_PATH}")
    ARTIFACT = joblib.load(MODEL_PATH)
    print(f"  Loaded {ARTIFACT['model'].__class__.__name__} "
          f"with {len(ARTIFACT['features'])} features.")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ist_to_ts(date_norm: pd.Timestamp, hhmm: str) -> pd.Timestamp:
    h, m = hhmm.split(":")
    return date_norm + pd.Timedelta(hours=int(h), minutes=int(m))


def _atm_entry_at(df: pd.DataFrame, ts_target: pd.Timestamp) -> dict | None:
    """Find ATM CE/PE prices at the row closest to ts_target (within ±5 min)."""
    valid = df[abs((df["time_min"] - ts_target).dt.total_seconds()) <= 300]
    if valid.empty:
        return None
    best_ts  = valid.loc[(valid["time_min"] - ts_target).dt.total_seconds().abs().idxmin(),
                         "time_min"]
    snap     = valid[valid["time_min"] == best_ts].iloc[0]
    return {
        "ts":         best_ts.isoformat(),
        "spot":       float(snap["spot"]),
        "atm_strike": float(snap["atm_strike"]),
        "ce_last":    float(snap["atm_ce_last"]),
        "pe_last":    float(snap["atm_pe_last"]),
        "straddle":   float(snap["atm_straddle"]),
    }


def _key_signals_at_1030(minute_df: pd.DataFrame, mfeats: dict,
                         sfeats: dict, gfeats: dict) -> list[dict]:
    """
    Curated set of human-readable readings as of 10:30. Returned as a list
    (preserves order) of {key, label, desc, value} dicts.
    """
    raw = [
        ("spot_at_open",      f"{mfeats['open']:.0f}"),
        ("spot_at_1030",      f"{mfeats['spot_1030']:.0f}"),
        ("morning_net_pts",   f"{mfeats['m_net']:+.0f}"),
        ("morning_range_pts", f"{mfeats['m_range']:.0f}"),
        ("OR_high (09:30)",   f"{mfeats['or_hi']:.0f}"),
        ("OR_low (09:30)",    f"{mfeats['or_lo']:.0f}"),
        ("ORB_break_up",      bool(mfeats['m_or_break_up'])),
        ("ORB_break_down",    bool(mfeats['m_or_break_dn'])),
        ("Straddle %_open",   f"{mfeats['str_open']:.2f}%"),
        ("Straddle %_1030",   f"{mfeats['str_1030']:.2f}%"),
        ("Straddle change",   f"{mfeats['m_str_chg_pct']:+.2f}%"),
        ("ATM IV open",       f"{mfeats['iv_open']:.4f}"),
        ("ATM IV 10:30",      f"{mfeats['iv_1030']:.4f}"),
        ("PCR-OI open",       f"{mfeats['pcr_open']:.3f}"),
        ("PCR-OI 10:30",      f"{mfeats['pcr_1030']:.3f}"),
        ("OI imbalance",      f"{mfeats['oi_imb']:+.3f}"),
        ("Net delta change",  f"{gfeats['net_delta_chg']:+.3f}M"),
        ("IV skew change",    f"{gfeats['iv_skew_chg']:+.4f}"),
        ("Vol imbalance",     f"{gfeats['vol_imb']:+.3f}"),
        ("VWAP cross count",  int(mfeats['vwap_cross_count'])),
        ("Chop score (eng)",  f"{(mfeats['vwap_cross_count'] / (abs(mfeats['m_eff']) + 0.1)):.2f}"),
    ]
    out = []
    for k, v in raw:
        meta = key_signal_meta(k)
        out.append({"key": k, "label": meta["label"], "desc": meta["desc"], "value": v})
    return out


def _top_features(artifact: dict, X_row: dict, n: int = 12) -> list[dict]:
    """Return top-n features ranked by global model importance, with their values."""
    importances = artifact["model"].feature_importances_
    feat_names  = artifact["features"]
    order = np.argsort(importances)[::-1]
    out = []
    for rank, idx in enumerate(order[:n], start=1):
        name = feat_names[idx]
        meta = feat_meta(name)
        out.append({
            "rank": rank,
            "name": name,
            "label": meta["label"],
            "desc":  meta["desc"],
            "value": float(X_row.get(name, 0.0)),
            "importance": float(importances[idx]),
        })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def root():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if ARTIFACT is None:
        return jsonify({"error": "Model not loaded on server."}), 500
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "Please upload a .csv file."}), 400

    sid = uuid.uuid4().hex[:12]
    # Keep the original filename so layer1_engine can parse YYYYMMDD prefix.
    session_dir = UPLOAD_DIR / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    csv_path = session_dir / os.path.basename(f.filename)
    f.save(csv_path)

    # Build minute panel + feature rows
    minute_df = build_minute_df(str(csv_path))
    if minute_df is None:
        return jsonify({"error": "Could not parse CSV — check format/columns."}), 400

    mfeats = morning_features(minute_df)
    sfeats = snapshot_features(minute_df)
    gfeats = greek_features(minute_df)
    if mfeats is None or sfeats is None or gfeats is None:
        return jsonify({"error": "Insufficient morning data (need full 09:15–10:30)."}), 400

    merged = {**mfeats, **sfeats, **gfeats}
    row_df = _add_engineered(pd.DataFrame([merged]))
    feat_vals = {f: float(row_df.iloc[0].get(f, 0.0)) for f in ARTIFACT["features"]}

    # Run prediction
    date_norm = pd.Timestamp(minute_df["date"].iloc[0]).normalize()
    pred = predict_day(str(csv_path), date_norm, ARTIFACT, tau=TAU)
    if pred is None:
        return jsonify({"error": "predict_day returned None."}), 400

    # Entry snapshot at 10:30
    ts_1030 = _ist_to_ts(date_norm, "10:30")
    entry   = _atm_entry_at(minute_df, ts_1030)

    # Key signals + top features for the narrative
    key_signals  = _key_signals_at_1030(minute_df, mfeats, sfeats, gfeats)
    top_feats    = _top_features(ARTIFACT, feat_vals, n=12)

    # LLM narrative (best-effort)
    try:
        narrative = narrate_signal(pred, key_signals, top_feats)
    except Exception as e:
        narrative = f"(Narrator unavailable: {e})"

    SESSIONS[sid] = {
        "csv_path":   str(csv_path),
        "date":       str(date_norm.date()),
        "minute_df":  minute_df,
        "mfeats":     mfeats,
        "sfeats":     sfeats,
        "gfeats":     gfeats,
        "feat_vals":  feat_vals,
        "pred":       pred,
        "entry":      entry,
        "ts_1030":    ts_1030,
        "key_signals": key_signals,
        "top_feats":  top_feats,
        "narrative":  narrative,
        "flag_history": [],     # appended as user advances
        "exit":       None,     # set on stop or EOD reach
        "postmortem": None,
    }

    return jsonify({
        "session_id": sid,
        "date":       str(date_norm.date()),
        "prediction": pred,
        "entry":      entry,
        "key_signals": key_signals,
        "top_features": top_feats,
        "narrative":  narrative,
        "step_times": STEP_TIMES_IST,
    })


@app.route("/api/session/<sid>/spot")
def spot_series(sid):
    s = SESSIONS.get(sid)
    if not s:
        return jsonify({"error": "Unknown session."}), 404
    df = s["minute_df"]
    return jsonify({
        "ts":       df["time_min"].dt.strftime("%H:%M").tolist(),
        "spot":     df["spot"].astype(float).tolist(),
        "or_hi":    float(s["mfeats"]["or_hi"]),
        "or_lo":    float(s["mfeats"]["or_lo"]),
        "spot_open":float(s["mfeats"]["open"]),
        "spot_1030":float(s["mfeats"]["spot_1030"]),
        "ts_1030":  s["ts_1030"].strftime("%H:%M"),
    })


@app.route("/api/session/<sid>/options_flow")
def options_flow(sid):
    s = SESSIONS.get(sid)
    if not s:
        return jsonify({"error": "Unknown session."}), 404
    df = s["minute_df"].copy()
    df["oi_imb_running"] = (df["total_pe_oi"] - df["total_ce_oi"]) / (
        df["total_pe_oi"] + df["total_ce_oi"]).replace(0, np.nan)
    return jsonify({
        "ts":         df["time_min"].dt.strftime("%H:%M").tolist(),
        "straddle_pct": df["atm_straddle_pct_spot"].astype(float).tolist(),
        "iv_avg":     df["atm_iv_avg"].fillna(0).astype(float).tolist(),
        "pcr_oi":     df["pcr_oi"].fillna(0).astype(float).tolist(),
        "oi_imb":     df["oi_imb_running"].fillna(0).astype(float).tolist(),
        "ts_1030":    s["ts_1030"].strftime("%H:%M"),
    })


@app.route("/api/session/<sid>/strikes")
def strikes(sid):
    """Available strike list for the Straddle Builder."""
    s = SESSIONS.get(sid)
    if not s:
        return jsonify({"error": "Unknown session."}), 404
    df = pd.read_csv(s["csv_path"], usecols=["strike"])
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    sks = sorted(int(x) for x in df["strike"].dropna().unique())
    return jsonify({
        "strikes": sks,
        "atm_at_1030": int(s["entry"]["atm_strike"]) if s["entry"] else None,
    })


@app.route("/api/session/<sid>/straddle/<int:strike>")
def straddle_for_strike(sid, strike):
    s = SESSIONS.get(sid)
    if not s:
        return jsonify({"error": "Unknown session."}), 404

    raw = pd.read_csv(s["csv_path"], low_memory=False,
                      usecols=["Timestamp", "strike", "type", "last_price",
                               "underlying_price", "expiry_date"])
    raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], errors="coerce")
    raw["strike"]    = pd.to_numeric(raw["strike"], errors="coerce")
    raw["expiry_date"] = pd.to_datetime(raw["expiry_date"], errors="coerce")
    raw = raw.dropna(subset=["Timestamp", "strike"])
    raw["time_min"]  = raw["Timestamp"].dt.floor("min")

    today = raw["time_min"].dt.normalize().min()
    future_exps = raw[raw["expiry_date"] >= today]["expiry_date"].dropna().unique()
    if len(future_exps) == 0:
        return jsonify({"error": "No future expiry found."}), 400
    nearest = min(future_exps)
    raw = raw[raw["expiry_date"] == nearest]

    sel = raw[raw["strike"] == strike]
    if sel.empty:
        return jsonify({"error": f"Strike {strike} not found in CSV."}), 404

    sel = sel.sort_values("Timestamp").drop_duplicates(
        subset=["time_min", "type"], keep="last")

    ce = sel[sel["type"] == "CE"][["time_min", "last_price"]].rename(
        columns={"last_price": "ce"})
    pe = sel[sel["type"] == "PE"][["time_min", "last_price"]].rename(
        columns={"last_price": "pe"})
    merged = pd.merge(ce, pe, on="time_min", how="inner").sort_values("time_min")
    merged["straddle"] = merged["ce"] + merged["pe"]

    spot = sel.groupby("time_min")["underlying_price"].first()
    merged["spot"] = merged["time_min"].map(spot)

    # Entry at 10:30 row (closest)
    ts_1030 = s["ts_1030"]
    if not merged.empty:
        idx_entry = (merged["time_min"] - ts_1030).abs().idxmin()
        entry_row = merged.loc[idx_entry]
        entry_ce  = float(entry_row["ce"])
        entry_pe  = float(entry_row["pe"])
        entry_str = float(entry_row["straddle"])
        merged["sell_pnl_ce"]  = entry_ce - merged["ce"]
        merged["sell_pnl_pe"]  = entry_pe - merged["pe"]
        merged["sell_pnl_str"] = entry_str - merged["straddle"]
    else:
        entry_ce = entry_pe = entry_str = 0.0

    return jsonify({
        "strike":   strike,
        "ts":       merged["time_min"].dt.strftime("%H:%M").tolist(),
        "ce":       merged["ce"].astype(float).tolist(),
        "pe":       merged["pe"].astype(float).tolist(),
        "straddle": merged["straddle"].astype(float).tolist(),
        "spot":     merged["spot"].astype(float).tolist(),
        "pnl_ce":   merged["sell_pnl_ce"].astype(float).tolist(),
        "pnl_pe":   merged["sell_pnl_pe"].astype(float).tolist(),
        "pnl_str":  merged["sell_pnl_str"].astype(float).tolist(),
        "entry": {
            "ts": ts_1030.strftime("%H:%M"),
            "ce": entry_ce, "pe": entry_pe, "straddle": entry_str,
        },
    })


@app.route("/api/session/<sid>/step/<int:step>")
def monitor_step(sid, step):
    """
    Returns the trade-monitor state at step index `step` (0 = 10:30, 1 = 10:45,
    ..., last = 15:05). Recomputes flags from scratch each call so the user can
    jump around freely.
    """
    s = SESSIONS.get(sid)
    if not s:
        return jsonify({"error": "Unknown session."}), 404
    if step < 0 or step >= len(STEP_TIMES_IST):
        return jsonify({"error": "Step out of range."}), 400

    pred = s["pred"]
    if pred["signal"] == "SKIP":
        return jsonify({"error": "Prediction was SKIP — no trade to monitor."}), 400

    minute_df = s["minute_df"]
    date_norm = pd.Timestamp(minute_df["date"].iloc[0]).normalize()
    ts_now    = _ist_to_ts(date_norm, STEP_TIMES_IST[step])
    ts_1030   = s["ts_1030"]

    # If the live data hasn't reached ts_now yet (e.g. partial day), clip to last row.
    last_ts = minute_df["time_min"].max()
    capped  = min(ts_now, last_ts)

    flags = compute_flags(
        minute_df=minute_df, ts_now=capped, ts_1030=ts_1030,
        signal=pred["pred_class"], entry_spot=float(s["entry"]["spot"]),
    )
    summary = summary_score(flags)

    # Spot at this step
    spot_now = float(minute_df[minute_df["time_min"] <= capped]["spot"].iloc[-1])

    # Live premiums at this step — pull the ATM-at-10:30 strike's current
    # CE / PE / straddle, then compute seller P&L.
    current = _atm_entry_at(minute_df, capped) or {}
    entry_e = s["entry"]
    pos = pred["pred_class"]
    if pos == "UP":
        leg, entry_prem, curr_prem = "ATM PE", entry_e["pe_last"], current.get("pe_last", entry_e["pe_last"])
    elif pos == "DOWN":
        leg, entry_prem, curr_prem = "ATM CE", entry_e["ce_last"], current.get("ce_last", entry_e["ce_last"])
    else:  # RANGE
        leg, entry_prem, curr_prem = "ATM Straddle", entry_e["straddle"], current.get("straddle", entry_e["straddle"])
    # Seller P&L: entry − current (positive = favourable)
    pnl_pts = entry_prem - curr_prem
    pnl_pct = (pnl_pts / entry_prem * 100) if entry_prem else 0.0
    action = {
        "leg": leg,
        "strike": entry_e["atm_strike"],
        "entry_premium": entry_prem,
        "current_premium": curr_prem,
        "pnl_pts": pnl_pts,
        "pnl_pct": pnl_pct,
    }

    # Detect exit conditions (stop or EOD)
    adverse = next((f for f in flags if f["name"] == "Adverse Spot Move"), None)
    is_eod  = step >= len(STEP_TIMES_IST) - 1
    exit_reason = None
    if adverse and adverse["status"] == "red" and adverse["delta"] >= STOP_PTS:
        exit_reason = "stop"
    elif is_eod:
        exit_reason = "eod"

    # Maintain flag history snapshot
    snap = {"step_label": STEP_TIMES_IST[step], "flags": flags, "spot": spot_now}
    # Replace existing entry for this label or append
    s["flag_history"] = [h for h in s["flag_history"]
                         if h["step_label"] != STEP_TIMES_IST[step]]
    s["flag_history"].append(snap)
    s["flag_history"].sort(key=lambda x: STEP_TIMES_IST.index(x["step_label"]))

    payload = {
        "step":       step,
        "ts":         STEP_TIMES_IST[step],
        "spot":       spot_now,
        "entry_spot": float(s["entry"]["spot"]),
        "stop_pts":   STOP_PTS,
        "action":     action,
        "flags":      flags,
        "summary":    summary,
        "exit_reason": exit_reason,
        "history":    s["flag_history"],
    }

    # If just exited, generate post-mortem (cached)
    if exit_reason and not s["postmortem"]:
        try:
            s["postmortem"] = narrate_postmortem(
                prediction=pred, exit_reason=exit_reason,
                exit_spot=spot_now, entry_spot=float(s["entry"]["spot"]),
                flag_history=s["flag_history"],
            )
        except Exception as e:
            s["postmortem"] = f"(Post-mortem unavailable: {e})"
        s["exit"] = {"reason": exit_reason, "ts": STEP_TIMES_IST[step], "spot": spot_now}

    payload["postmortem"] = s["postmortem"]
    payload["exit"] = s["exit"]
    return jsonify(payload)


@app.route("/api/session/<sid>/full_session")
def full_session(sid):
    """Compact session info for sanity / debug."""
    s = SESSIONS.get(sid)
    if not s:
        return jsonify({"error": "Unknown session."}), 404
    return jsonify({
        "date": s["date"], "prediction": s["pred"], "entry": s["entry"],
    })


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)
