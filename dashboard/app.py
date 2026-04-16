"""
NIFTY Options Interactive Dashboard — Flask Backend
Serves option chain CSV data via REST API endpoints.
"""

from flask import Flask, jsonify, send_file, request
import pandas as pd
import numpy as np
import os
import glob
from collections import OrderedDict

app = Flask(__name__)

DATA_DIR = os.environ.get(
    "NIFTY_DATA_DIR",
    "/Users/souravsmacbook/Desktop/python_projects/fin/algo_trading/daily_data/all_intraday_data",
)


class LRUCache:
    def __init__(self, capacity=5):
        self._store = OrderedDict()
        self._cap = capacity

    def get(self, key):
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key, value):
        if key in self._store:
            self._store.move_to_end(key)
        elif len(self._store) >= self._cap:
            self._store.popitem(last=False)
        self._store[key] = value


_cache = LRUCache()


def _load(date: str):
    cached = _cache.get(date)
    if cached is not None:
        return cached
    fname = date.replace("-", "") + "_nifty_iv_data.csv"
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["time_str"] = df["Timestamp"].dt.floor("min").dt.strftime("%H:%M")
    df["strike"] = df["strike"].astype(float)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.sort_values("Timestamp", inplace=True)
    df.drop_duplicates(
        subset=["time_str", "strike", "type", "expiry_date"], keep="last", inplace=True
    )
    _cache.put(date, df)
    return df


def _sj(v):
    """Make a float JSON-safe (NaN → None)."""
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return round(float(v), 4)


def _calc_max_pain(df):
    if df.empty:
        return None
    oi_tbl = df.groupby(["strike", "type"])["oi"].sum().unstack(fill_value=0)
    strikes = np.array(sorted(df["strike"].unique()))
    if "CE" not in oi_tbl.columns or "PE" not in oi_tbl.columns:
        return None
    ce_oi = oi_tbl["CE"].reindex(strikes, fill_value=0).values
    pe_oi = oi_tbl["PE"].reindex(strikes, fill_value=0).values
    best, best_s = np.inf, strikes[0]
    for s in strikes:
        pain = np.sum(np.maximum(0, s - strikes) * ce_oi) + np.sum(
            np.maximum(0, strikes - s) * pe_oi
        )
        if pain < best:
            best, best_s = pain, s
    return float(best_s)


# ── Routes ───────────────────────────────────────────────────────────────────


@app.route("/")
def index():
    return send_file("index.html")


@app.route("/api/dates")
def api_dates():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_nifty_iv_data.csv")))
    dates = []
    for f in files:
        d = os.path.basename(f)[:8]
        dates.append(f"{d[:4]}-{d[4:6]}-{d[6:8]}")
    return jsonify(dates)


@app.route("/api/metadata/<date>")
def api_metadata(date):
    df = _load(date)
    if df is None:
        return jsonify({"error": "No data for this date"}), 404
    expiries = sorted(df["expiry_date"].unique().tolist())
    strikes = sorted(df["strike"].unique().tolist())
    timestamps = sorted(df["time_str"].unique().tolist())
    spot_series = df.drop_duplicates("time_str", keep="first")["underlying_price"]
    return jsonify(
        {
            "expiries": expiries,
            "strikes": [float(s) for s in strikes],
            "timestamps": timestamps,
            "spot": {
                "open": _sj(spot_series.iloc[0]),
                "close": _sj(spot_series.iloc[-1]),
                "high": _sj(spot_series.max()),
                "low": _sj(spot_series.min()),
            },
        }
    )


@app.route("/api/spot/<date>")
def api_spot(date):
    df = _load(date)
    if df is None:
        return jsonify({"error": "No data"}), 404
    spot = df.drop_duplicates("time_str", keep="first")[
        ["time_str", "underlying_price"]
    ]
    return jsonify(
        {
            "times": spot["time_str"].tolist(),
            "prices": [_sj(p) for p in spot["underlying_price"]],
        }
    )


@app.route("/api/pcr/<date>")
def api_pcr(date):
    df = _load(date)
    if df is None:
        return jsonify({"error": "No data"}), 404
    expiry = request.args.get("expiry")
    if expiry and expiry != "all":
        df = df[df["expiry_date"] == expiry]
    agg = (
        df.groupby(["time_str", "type"])
        .agg(total_oi=("oi", "sum"), total_vol=("volume", "sum"))
        .reset_index()
    )
    times = sorted(agg["time_str"].unique())
    oi_pcr, vol_pcr = [], []
    for t in times:
        g = agg[agg["time_str"] == t]
        ce_oi = float(g.loc[g["type"] == "CE", "total_oi"].sum())
        pe_oi = float(g.loc[g["type"] == "PE", "total_oi"].sum())
        ce_vol = float(g.loc[g["type"] == "CE", "total_vol"].sum())
        pe_vol = float(g.loc[g["type"] == "PE", "total_vol"].sum())
        oi_pcr.append(_sj(pe_oi / ce_oi) if ce_oi > 0 else None)
        vol_pcr.append(_sj(pe_vol / ce_vol) if ce_vol > 0 else None)
    return jsonify({"times": times, "oi_pcr": oi_pcr, "vol_pcr": vol_pcr})


@app.route("/api/oi_dist/<date>")
def api_oi_dist(date):
    df = _load(date)
    if df is None:
        return jsonify({"error": "No data"}), 404
    expiry = request.args.get("expiry")
    time = request.args.get("time")
    if not time:
        return jsonify({"error": "time parameter required"}), 400
    mask = df["time_str"] == time
    if expiry and expiry != "all":
        mask &= df["expiry_date"] == expiry
    sub = df[mask]
    strikes = sorted(sub["strike"].unique())
    ce_oi, pe_oi, ce_chg, pe_chg = [], [], [], []
    for s in strikes:
        ce = sub[(sub["strike"] == s) & (sub["type"] == "CE")]
        pe = sub[(sub["strike"] == s) & (sub["type"] == "PE")]
        if len(ce):
            ce_oi.append(float(ce["oi"].iloc[0]))
            ce_chg.append(float(ce["oi"].iloc[0] - ce["previous_oi"].iloc[0]))
        else:
            ce_oi.append(0)
            ce_chg.append(0)
        if len(pe):
            pe_oi.append(float(pe["oi"].iloc[0]))
            pe_chg.append(float(pe["oi"].iloc[0] - pe["previous_oi"].iloc[0]))
        else:
            pe_oi.append(0)
            pe_chg.append(0)
    max_pain = _calc_max_pain(sub)
    spot = _sj(sub["underlying_price"].iloc[0]) if len(sub) else None
    return jsonify(
        {
            "strikes": [float(s) for s in strikes],
            "ce_oi": ce_oi,
            "pe_oi": pe_oi,
            "ce_oi_change": ce_chg,
            "pe_oi_change": pe_chg,
            "max_pain": max_pain,
            "spot": spot,
        }
    )


@app.route("/api/option_ts/<date>")
def api_option_ts(date):
    df = _load(date)
    if df is None:
        return jsonify({"error": "No data"}), 404
    expiry = request.args.get("expiry")
    raw_strikes = request.args.get("strikes", "")
    types = request.args.get("types", "CE,PE").split(",")
    metric = request.args.get("metric", "last_price")
    valid = [
        "last_price",
        "implied_volatility",
        "oi",
        "volume",
        "delta",
        "gamma",
        "theta",
        "vega",
        "average_price",
        "top_bid_price",
        "top_ask_price",
    ]
    if metric not in valid:
        return jsonify({"error": f"Invalid metric. Choose from: {valid}"}), 400
    result = {}
    for raw_s in raw_strikes.split(","):
        try:
            s = float(raw_s.strip())
        except ValueError:
            continue
        for typ in types:
            typ = typ.strip()
            m = (df["strike"] == s) & (df["type"] == typ)
            if expiry and expiry != "all":
                m &= df["expiry_date"] == expiry
            sub = df[m].drop_duplicates("time_str", keep="last")
            if sub.empty:
                continue
            key = f"{int(s)}_{typ}"
            vals = [_sj(v) for v in sub[metric]]
            result[key] = {"times": sub["time_str"].tolist(), "values": vals}
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5050)
