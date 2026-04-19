# Morning → Full-Day Forecast

- Days: **50**

## Regime distribution (from Phase C auto-labels)

| label         |   n |
|:--------------|----:|
| CHOPPY        |  17 |
| TREND_DOWN    |  12 |
| TREND_UP      |   9 |
| REVERSAL_DOWN |   7 |
| REVERSAL_UP   |   5 |


## Q1: Does morning range (09:15–10:30) predict day range?

- Pearson(m_range, day_range) = **0.41**
- Pearson(m_range, day_abs_net) = **0.16**

| m_range_q   |   n |   med_day_range |   med_day_abs_net |   p_trend |   p_flat |   p_choppy |   p_reversal |
|:------------|----:|----------------:|------------------:|----------:|---------:|-----------:|-------------:|
| Q1          |  10 |          150.25 |             63.3  |       0.3 |        0 |        0.5 |          0.2 |
| Q2          |  10 |          242.9  |            113.87 |       0.5 |        0 |        0.4 |          0.1 |
| Q3          |  10 |          275.4  |             90.5  |       0.3 |        0 |        0.4 |          0.3 |
| Q4          |  10 |          304.38 |            181.68 |       0.8 |        0 |        0   |          0.2 |
| Q5          |  10 |          320.78 |            157.55 |       0.2 |        0 |        0.4 |          0.4 |


## Q2: Does morning net (at 10:30) predict day close direction?

- Same-sign prob: **64.0%** (n=50)

- When |m_net| ≥ 40 pts (n=35): same-sign prob = **62.9%**
- When |m_net| ≥ 80 pts (n=20): same-sign prob = **65.0%**


## Q3: Opening-range break-out by 10:30 → day-end?

- Broken above OR at 10:30 (n=15): median day_net = **55.1**, P(day_net>0) = **80.0%**
- Broken below OR at 10:30 (n=19): median day_net = **-90.3**, P(day_net<0) = **63.2%**
- Still inside OR (n=16): median |day_net| = **97.0**, P(FLAT) = **0.0%**, P(CHOPPY) = **43.8%**


## Q4: Straddle % change 09:15→10:30 → day regime

| str_chg_bin   |   n |   med_day_range |   med_day_abs_net |   p_trend |   p_flat |   p_choppy |
|:--------------|----:|----------------:|------------------:|----------:|---------:|-----------:|
| Contract+     |  13 |          232.65 |             88    |      0.31 |        0 |       0.38 |
| Contract-     |  12 |          173.35 |            109.22 |      0.5  |        0 |       0.42 |
| Expand-       |  12 |          284.23 |            171.18 |      0.42 |        0 |       0.33 |
| Expand+       |  13 |          278.25 |            121.65 |      0.46 |        0 |       0.23 |


## Q5: Day range by DTE

|   dte |   n |   med_day_range |   med_open_straddle_pct |   med_abs_net |   p_trend |   p_flat |
|------:|----:|----------------:|------------------------:|--------------:|----------:|---------:|
|     0 |  11 |          284.2  |                    0.8  |         88    |      0.36 |        0 |
|     1 |   6 |          311.85 |                    1.78 |        170.08 |      0.33 |        0 |
|     2 |   1 |          717.3  |                    1.58 |        442.35 |      0    |        0 |
|     3 |   3 |          271.3  |                    1.45 |        230.65 |      1    |        0 |
|     4 |  10 |          257.72 |                    1.28 |        116.67 |      0.4  |        0 |
|     5 |  12 |          276.42 |                    1.63 |        127.75 |      0.42 |        0 |
|     6 |   7 |          171.65 |                    1.81 |         55.1  |      0.43 |        0 |


## Q6: Big morning move — does the afternoon reverse or extend?

- Morning UP ≥80pts (n=8): median afternoon ret = **15.6**, P(aft_ret<0) = **37.5%**
- Morning DOWN ≤−80pts (n=12): median afternoon ret = **56.3**, P(aft_ret>0) = **50.0%**


## Q7: OI imbalance at 10:30 → day direction

| oi_bin   |   n |   med_day_net |   p_up |   p_trend |
|:---------|----:|--------------:|-------:|----------:|
| CE_heavy |  13 |       -128.1  |   0.31 |      0.69 |
| CE_tilt  |  12 |        -39.05 |   0.42 |      0.42 |
| PE_tilt  |  12 |         82.27 |   0.83 |      0.42 |
| PE_heavy |  13 |         24.3  |   0.54 |      0.15 |


## Q8: Combined — morning trend (m_eff) + OR break direction

- Strong UP setup (OR break UP + m_eff ≥ 0.5) (n=9): median day_net = **118.6**, P(day_net>0) = **77.8%**, P(TREND_UP) = **44.4%**
- Strong DOWN setup (OR break DN + m_eff ≤ -0.5) (n=12): median day_net = **-183.4**, P(day_net<0) = **58.3%**, P(TREND_DOWN) = **58.3%**
- Inside-range narrow setup (n=8): median |day_net| = **84.8**, P(FLAT+CHOPPY) = **50.0%**


## Q9: Late-afternoon move size (14:00 → close)

- Days: 51
- Median late-aft range (14:00→close): **113.8 pts**
- P(|aft_net| ≥ 50 pts): **52.9%**

By morning |move|:

| m_abs_bin   |   n |   med_aft_range |   med_aft_abs |   p_aft_big |
|:------------|----:|----------------:|--------------:|------------:|
| Q1_quiet    |  13 |           95.95 |         60.45 |        0.54 |
| Q2          |  13 |          110.6  |         48.65 |        0.46 |
| Q3          |  12 |          114.43 |         31.93 |        0.42 |
| Q4_wild     |  13 |          143.5  |        121.05 |        0.69 |
