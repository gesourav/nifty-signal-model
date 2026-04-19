# Data Audit

- Days available: **51**
- Date range: **2026-01-22 → 2026-04-16**
- Total minutes: **19,033**
- Mean minutes/day: **373** (min 293, max 376)
- Missing business days in range: **11**
  - sample: 2026-01-26, 2026-02-02, 2026-03-03, 2026-03-05, 2026-03-18, 2026-03-26, 2026-03-30, 2026-03-31, 2026-04-01, 2026-04-03
- VIX coverage on minute rows: **12.0%**
- Days with majority VIX coverage: **0/51**

## DTE distribution (weekly expiry)
- DTE=0: 11 days
- DTE=1: 7 days
- DTE=2: 1 days
- DTE=3: 3 days
- DTE=4: 10 days
- DTE=5: 12 days
- DTE=6: 7 days

## Day-of-week counts
- Thursday: 11
- Friday: 11
- Wednesday: 10
- Tuesday: 9
- Monday: 9
- Sunday: 1

## Cadence sanity: days with <300 minutes: **1**, <350: **1**

## OLAP baselines
- Cells: **56**
- Saved: `/Users/souravsmacbook/Desktop/python_projects/fin/nifty-signal-model/research/outputs/baselines_olap.parquet`

## Straddle % of spot by DTE × time_bucket (p50)

| dte_bucket   |   aft_core |   close |   early_aft |   late_aft |   late_morn |   morn_45 |   morn_mid |   noon |   open_15 |
|:-------------|-----------:|--------:|------------:|-----------:|------------:|----------:|-----------:|-------:|----------:|
| 0_expiry     |      0.295 |   0.105 |       0.404 |      0.133 |       0.541 |     0.699 |      0.616 |  0.475 |     0.764 |
| 1_day        |      1.41  |   1.313 |       1.469 |      1.481 |       1.545 |     1.521 |      1.565 |  1.503 |     1.761 |
| 2-3_days     |      1.261 |   1.218 |       1.271 |      1.258 |       1.378 |     1.447 |      1.425 |  1.289 |     1.368 |
| 4-6_days     |      1.563 |   1.536 |       1.596 |      1.511 |       1.56  |     1.583 |      1.577 |  1.588 |     1.574 |

## Spot 30-min realized vol (pts) by DTE × time_bucket (p50)

| dte_bucket   |   aft_core |   close |   early_aft |   late_aft |   late_morn |   morn_45 |   morn_mid |   noon |   open_15 |
|:-------------|-----------:|--------:|------------:|-----------:|------------:|----------:|-----------:|-------:|----------:|
| 0_expiry     |       9.79 |    9.82 |        7.41 |      10.53 |        7.88 |     16.14 |      10.59 |   7.56 |     20.15 |
| 1_day        |       8.81 |   12.35 |        7.93 |      13    |        9.77 |     13.4  |       9.77 |   7.71 |     20.8  |
| 2-3_days     |       7.71 |   10.49 |        6.9  |       8.97 |        7.07 |      9.06 |       6.59 |   7.53 |     17.9  |
| 4-6_days     |       7.6  |    9.48 |        7.26 |       8.63 |        6.87 |     11.85 |       8.55 |   6.84 |     14.7  |

## Straddle p90/p50 ratio by DTE × time_bucket (tail thickness)

| dte_bucket   |   aft_core |   close |   early_aft |   late_aft |   late_morn |   morn_45 |   morn_mid |   noon |   open_15 |
|:-------------|-----------:|--------:|------------:|-----------:|------------:|----------:|-----------:|-------:|----------:|
| 0_expiry     |       1.41 |    1.56 |        1.28 |       1.86 |        1.28 |      1.33 |       1.33 |   1.3  |      1.34 |
| 1_day        |       1.31 |    1.32 |        1.37 |       1.2  |        1.29 |      1.27 |       1.3  |   1.34 |      1.12 |
| 2-3_days     |       1.52 |    1.51 |        1.53 |       1.53 |        1.5  |      1.52 |       1.5  |   1.56 |      1.6  |
| 4-6_days     |       1.59 |    1.54 |        1.56 |       1.59 |        1.62 |      1.59 |       1.58 |   1.57 |      1.6  |
