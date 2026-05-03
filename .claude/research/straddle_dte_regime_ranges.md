# ATM Straddle Regime Ranges by DTE
**Source:** 145 trading days, Jul 2025 – Apr 2026  
**Computed from:** Opening ATM straddle (9:15–9:25 IST), nearest expiry only  
**Key insight:** straddle_pct (straddle / spot × 100) is the right normalization — it removes spot level effects. But it does NOT remove DTE effects — a 0DTE straddle at 0.44% and a 6DTE straddle at 1.05% can both represent "normal" vol for that DTE. Use DTE-specific thresholds below.

---

## Vol Regime Classification Thresholds (by DTE)

Classification: **LOW** = below P25, **NORMAL** = P25–P67, **HIGH** = above P67

| DTE | n days | LOW (<P25) | NORMAL (P25–P67) | HIGH (>P67) | Max seen |
|-----|--------|-----------|-----------------|-------------|----------|
| 0   | 33     | < 0.38%   | 0.38% – 0.50%   | > 0.50%     | 1.18%    |
| 1   | 23     | < 0.58%   | 0.58% – 0.71%   | > 0.71%     | 2.05%    |
| 2   | 6      | < 0.67%   | 0.67% – 0.81%   | > 0.81%     | 1.58%    |
| 3   | 8      | < 0.85%   | 0.85% – 1.07%   | > 1.07%     | 2.21%    |
| 4   | 23     | < 0.80%   | 0.80% – 1.03%   | > 1.03%     | 2.06%    |
| 5   | 25     | < 0.89%   | 0.89% – 1.23%   | > 1.23%     | 2.73%    |
| 6   | 27     | < 0.96%   | 0.96% – 1.17%   | > 1.17%     | 2.57%    |

---

## In Rupees (for intuition only — do NOT use Rs for classification)

| DTE | Median Rs | LOW (<P25 Rs) | NORMAL (P25–P67 Rs) | HIGH (>P67 Rs) |
|-----|-----------|--------------|---------------------|----------------|
| 0   | 112       | < 97         | 97 – 126            | > 126          |
| 1   | 169       | < 151        | 151 – 183           | > 183          |
| 2   | 191       | < 165        | 165 – 208           | > 208          |
| 3   | 236       | < 212        | 212 – 270           | > 270          |
| 4   | 232       | < 206        | 206 – 259           | > 259          |
| 5   | 267       | < 231        | 231 – 310           | > 310          |
| 6   | 268       | < 242        | 242 – 295           | > 295          |

---

## Regime Shift: Market Character Changed in Mar–Apr 2026

The data shows a clear structural break. Straddle_pct roughly doubled across all DTEs:

| DTE | Jul–Dec 2025 (median) | Jan–Feb 2026 (median) | Mar–Apr 2026 (median) | Multiplier |
|-----|-----------------------|-----------------------|-----------------------|------------|
| 0   | 0.40%                 | 0.45%                 | 0.75%                 | ~1.9×      |
| 1   | 0.60%                 | 0.69%                 | 1.90%                 | ~3.2×      |
| 3   | 0.88%                 | 0.87%                 | 1.77%                 | ~2.0×      |
| 4   | 0.79%                 | 1.00%                 | 1.69%                 | ~2.1×      |
| 5   | 0.89%                 | 1.06%                 | 2.05%                 | ~2.3×      |
| 6   | 0.98%                 | 1.10%                 | 1.88%                 | ~1.9×      |

**Implication:** Any model trained only on Jul–Feb data will see Mar–Apr straddle_pct values as "HIGH" anomalies. This is why we must sample from both periods during development, and why we use DTE-normalized straddle_pct (not absolute Rs) as the vol regime label.

---

## How to Use This in the Model

### Step 1: Classify day's vol regime at open (9:15–9:20 IST)
```python
def classify_vol_regime(straddle_pct: float, dte: int) -> str:
    thresholds = {
        0: (0.38, 0.50),
        1: (0.58, 0.71),
        2: (0.67, 0.81),
        3: (0.85, 1.07),
        4: (0.80, 1.03),
        5: (0.89, 1.23),
        6: (0.96, 1.17),
    }
    dte_key = min(dte, 6)  # cap at 6; anything > 6 treated as 6
    low_thresh, high_thresh = thresholds[dte_key]
    if straddle_pct < low_thresh:
        return 'LOW'
    elif straddle_pct > high_thresh:
        return 'HIGH'
    else:
        return 'NORMAL'
```

### Step 2: Compute DTE-normalized straddle_pct_z (for continuous monitoring)
To track whether straddle is compressing or expanding relative to what's normal for that DTE:
```python
# Per-DTE median and std from the table above
dte_stats = {
    0: (0.439, 0.229), 1: (0.661, 0.484), 2: (0.773, 0.360),
    3: (0.954, 0.487), 4: (0.897, 0.436), 5: (1.025, 0.608),
    6: (1.055, 0.440),
}
def straddle_z(straddle_pct: float, dte: int) -> float:
    mu, sigma = dte_stats.get(min(dte, 6), (1.0, 0.5))
    return (straddle_pct - mu) / sigma
```
- z < -0.5: straddle compressing → market taking directional conviction → supports entry
- z > +1.0: straddle expanding → fear/uncertainty → be cautious about selling premium

### Step 3: Validate regime engine separately for each vol bucket
When reporting backtest results, always break down by `vol_regime` (LOW/NORMAL/HIGH):
- If accuracy is HIGH in LOW vol but poor in HIGH vol → thresholds need tightening in high-vol days
- If signals are slower in HIGH vol → widen 3-candle confirmation window to 5 candles

---

## Notes
- DTE 2 has only 6 samples — thresholds are tentative, treat as "similar to DTE 1 but slightly higher"
- Weekend gaps: Nifty options use calendar DTE. Friday is typically DTE 6 (next Thursday expiry)
- Post-March 2026 "HIGH vol" days should be well-represented in training — do NOT exclude them
- straddle_pct can exceed the "max seen" in truly extreme events — the thresholds are guides, not hard caps

*Last updated: 2026-04-29. Based on 145 days across 7 DTE buckets.*
