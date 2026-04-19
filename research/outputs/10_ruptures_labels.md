# Ruptures-based Regime Labels

- Days labelled: **131**
- Pelt penalty: 50.0, min segment length: 20 min

## Label distribution

| label            |   n |   pct |
|:-----------------|----:|------:|
| TREND_DOWN       |  40 |  30.5 |
| CHOPPY           |  27 |  20.6 |
| TREND_UP         |  26 |  19.8 |
| FLAT             |  19 |  14.5 |
| LATE_TREND_UP    |   7 |   5.3 |
| EARLY_TREND_DOWN |   3 |   2.3 |
| EARLY_TREND_UP   |   3 |   2.3 |
| LATE_TREND_DOWN  |   3 |   2.3 |
| REVERSAL_UP      |   2 |   1.5 |
| REVERSAL_DOWN    |   1 |   0.8 |

## Family distribution

| family   |   n |   pct |
|:---------|----:|------:|
| TREND    |  82 |  62.6 |
| CHOPPY   |  27 |  20.6 |
| FLAT     |  19 |  14.5 |
| REVERSAL |   3 |   2.3 |

## Trusted-days sanity check

| date       | expected    | got           | family_match   |
|:-----------|:------------|:--------------|:---------------|
| 2026-03-16 | TREND_UP    | LATE_TREND_UP | True           |
| 2026-04-13 | TREND_UP    | TREND_UP      | True           |
| 2026-04-16 | REVERSAL_UP | CHOPPY        | False          |

## Per-label day stats

| label            |   n |   med_net |   med_range |   med_eff |   med_nseg |   med_first_trend |
|:-----------------|----:|----------:|------------:|----------:|-----------:|------------------:|
| CHOPPY           |  27 |      4.85 |      161.4  |      0.04 |          2 |             167.5 |
| EARLY_TREND_DOWN |   3 |   -190.5  |      247.2  |     -0.93 |          1 |               0   |
| EARLY_TREND_UP   |   3 |    218.9  |      242.9  |      0.9  |          2 |               0   |
| FLAT             |  19 |     -5.95 |      104.8  |     -0.09 |          1 |               0   |
| LATE_TREND_DOWN  |   3 |   -375    |      423.75 |     -0.65 |          2 |             240   |
| LATE_TREND_UP    |   7 |    140.6  |      194.05 |      0.65 |          2 |             230   |
| REVERSAL_DOWN    |   1 |    -38.9  |      128.85 |     -0.3  |          2 |             200   |
| REVERSAL_UP      |   2 |    -62.07 |      318.2  |     -0.23 |          2 |               0   |
| TREND_DOWN       |  40 |   -124.85 |      208.77 |     -0.67 |          1 |               0   |
| TREND_UP         |  26 |    115.17 |      194.98 |      0.59 |          2 |               0   |

## All days (first 60)

| date_str   | label            | family   |   n_segments |   net_pts |   range_pts |   efficiency |   first_trend_start_min |
|:-----------|:-----------------|:---------|-------------:|----------:|------------:|-------------:|------------------------:|
| 2025-07-25 | FLAT             | FLAT     |            1 |     -5.75 |       27.1  |        -0.21 |                     nan |
| 2025-07-28 | FLAT             | FLAT     |            1 |    -17.9  |       28.75 |        -0.62 |                     nan |
| 2025-07-29 | FLAT             | FLAT     |            1 |     33.45 |       70.45 |         0.47 |                       0 |
| 2025-07-30 | FLAT             | FLAT     |            1 |    -23.55 |       29.95 |        -0.79 |                     nan |
| 2025-07-31 | EARLY_TREND_DOWN | TREND    |            1 |   -118.15 |      126.3  |        -0.94 |                       0 |
| 2025-08-01 | TREND_DOWN       | TREND    |            2 |   -179.55 |      245.45 |        -0.73 |                     nan |
| 2025-08-05 | TREND_DOWN       | TREND    |            1 |    -41.45 |      112.25 |        -0.37 |                     nan |
| 2025-08-06 | TREND_DOWN       | TREND    |            1 |    -66.9  |      122.75 |        -0.55 |                     nan |
| 2025-08-07 | TREND_UP         | TREND    |            1 |    104.8  |      257.1  |         0.41 |                     nan |
| 2025-08-08 | TREND_DOWN       | TREND    |            1 |   -204.55 |      239.9  |        -0.85 |                     nan |
| 2025-08-11 | EARLY_TREND_UP   | TREND    |            2 |    218.9  |      242.9  |         0.9  |                       0 |
| 2025-08-12 | TREND_DOWN       | TREND    |            1 |    -51.95 |      224.5  |        -0.23 |                       0 |
| 2025-08-13 | CHOPPY           | CHOPPY   |            2 |     29.8  |      116.15 |         0.26 |                     nan |
| 2025-08-14 | FLAT             | FLAT     |            1 |    -27.45 |       68.75 |        -0.4  |                     nan |
| 2025-08-18 | CHOPPY           | CHOPPY   |            2 |    -68.15 |      159.8  |        -0.43 |                     nan |
| 2025-08-19 | CHOPPY           | CHOPPY   |            2 |     70.25 |      132.1  |         0.53 |                     nan |
| 2025-08-20 | TREND_UP         | TREND    |            2 |     93.75 |      150.7  |         0.62 |                       0 |
| 2025-08-21 | FLAT             | FLAT     |            1 |    -14.65 |       94.05 |        -0.16 |                     nan |
| 2025-08-22 | TREND_DOWN       | TREND    |            1 |   -175.45 |      180.3  |        -0.97 |                     nan |
| 2025-08-25 | CHOPPY           | CHOPPY   |            2 |     22.75 |      117.55 |         0.19 |                     nan |
| 2025-08-26 | TREND_DOWN       | TREND    |            1 |   -188.35 |      200.45 |        -0.94 |                     nan |
| 2025-08-28 | CHOPPY           | CHOPPY   |            2 |    -99.05 |      192.05 |        -0.52 |                     225 |
| 2025-08-29 | TREND_DOWN       | TREND    |            1 |   -128.05 |      164.25 |        -0.78 |                     nan |
| 2025-09-01 | LATE_TREND_UP    | TREND    |            2 |    121.5  |      127.6  |         0.95 |                     230 |
| 2025-09-02 | TREND_DOWN       | TREND    |            2 |    -87.35 |      214.15 |        -0.41 |                     nan |
| 2025-09-03 | LATE_TREND_UP    | TREND    |            2 |    126.2  |      194.05 |         0.65 |                     170 |
| 2025-09-04 | TREND_DOWN       | TREND    |            3 |   -169.4  |      212.75 |        -0.8  |                       0 |
| 2025-09-05 | CHOPPY           | CHOPPY   |            3 |    -86.5  |      204.1  |        -0.42 |                       0 |
| 2025-09-08 | REVERSAL_DOWN    | REVERSAL |            2 |    -38.9  |      128.85 |        -0.3  |                     200 |
| 2025-09-09 | CHOPPY           | CHOPPY   |            2 |     11.05 |       72.45 |         0.15 |                     nan |
| 2025-09-10 | CHOPPY           | CHOPPY   |            2 |      4.85 |      112.25 |         0.04 |                     nan |
| 2025-09-11 | CHOPPY           | CHOPPY   |            2 |     47.95 |       67.2  |         0.71 |                     nan |
| 2025-09-12 | CHOPPY           | CHOPPY   |            2 |     46.35 |       96.15 |         0.48 |                       0 |
| 2025-09-15 | TREND_DOWN       | TREND    |            1 |    -53.8  |       67.3  |        -0.8  |                     nan |
| 2025-09-16 | TREND_UP         | TREND    |            1 |    147.5  |      174.95 |         0.84 |                     nan |
| 2025-09-18 | CHOPPY           | CHOPPY   |            2 |      3.65 |      104.85 |         0.03 |                     nan |
| 2025-09-24 | FLAT             | FLAT     |            1 |    -37.8  |      106.05 |        -0.36 |                     nan |
| 2025-09-25 | CHOPPY           | CHOPPY   |            2 |   -116.25 |      207.8  |        -0.56 |                     145 |
| 2025-09-26 | TREND_DOWN       | TREND    |            2 |   -179.9  |      204.8  |        -0.88 |                     nan |
| 2025-09-30 | TREND_DOWN       | TREND    |            1 |    -90.65 |      136.5  |        -0.66 |                     nan |
| 2025-10-01 | TREND_UP         | TREND    |            2 |    188.35 |      248.3  |         0.76 |                       0 |
| 2025-10-07 | FLAT             | FLAT     |            1 |    -23.4  |      138.6  |        -0.17 |                     nan |
| 2025-10-08 | TREND_DOWN       | TREND    |            2 |    -77.3  |      174.95 |        -0.44 |                     nan |
| 2025-10-09 | TREND_UP         | TREND    |            2 |    118.75 |      169.8  |         0.7  |                     nan |
| 2025-10-10 | TREND_UP         | TREND    |            2 |    129.05 |      168.6  |         0.77 |                     nan |
| 2025-10-13 | FLAT             | FLAT     |            1 |     32.6  |      104.8  |         0.31 |                     nan |
| 2025-10-14 | TREND_DOWN       | TREND    |            2 |   -156.5  |      240.35 |        -0.65 |                       0 |
| 2025-10-15 | TREND_UP         | TREND    |            3 |     98.1  |      149.75 |         0.66 |                     nan |
| 2025-10-16 | LATE_TREND_UP    | TREND    |            2 |    166.95 |      218.5  |         0.76 |                     185 |
| 2025-10-17 | TREND_UP         | TREND    |            1 |    150.6  |      233.35 |         0.65 |                     nan |
| 2025-10-20 | TREND_DOWN       | TREND    |            1 |    -53.3  |      123.15 |        -0.43 |                     nan |
| 2025-10-23 | LATE_TREND_DOWN  | TREND    |            2 |   -153.6  |      236.75 |        -0.65 |                     255 |
| 2025-10-24 | CHOPPY           | CHOPPY   |            3 |    -84.7  |      188.5  |        -0.45 |                     nan |
| 2025-10-27 | TREND_UP         | TREND    |            1 |     84.95 |      141.5  |         0.6  |                     nan |
| 2025-10-28 | TREND_DOWN       | TREND    |            1 |    -47.4  |      221.4  |        -0.21 |                     nan |
| 2025-10-30 | TREND_DOWN       | TREND    |            2 |    -98.2  |      143.3  |        -0.69 |                     nan |
| 2025-10-31 | TREND_DOWN       | TREND    |            1 |   -116.2  |      233.6  |        -0.5  |                       0 |
| 2025-11-03 | TREND_UP         | TREND    |            1 |     80.1  |      155.1  |         0.52 |                     nan |
| 2025-11-04 | TREND_DOWN       | TREND    |            2 |   -103.15 |      124.35 |        -0.83 |                       0 |
| 2025-11-05 | FLAT             | FLAT     |            1 |      0    |        0    |         0    |                     nan |
