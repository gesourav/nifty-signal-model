# Hypothesis: Sudden CE OI drop + PE writer build-up → wild UP move

- Jan 22 – Apr 16, 2026 dataset: 51 days, 15,319 rows (09:45–14:45)

## Reference: baseline (all rows)

| cohort              |     n |   med_fwd_ret |   mean_fwd_ret |   p_up |   p_wild |   p_wild_up |   p_wild_dn |   p_sharp_up |
|:--------------------|------:|--------------:|---------------:|-------:|---------:|------------:|------------:|-------------:|
| BASELINE (all rows) | 15289 |           0.4 |            0.9 |   50.4 |     31.4 |          16 |        15.5 |          8.8 |


## Window = 15 min

- Freq(CE drop ≥10%): **617**
- Freq(PE build ≥5%): **3033**
- Freq(BOTH combined): **146**

| cohort                                     |    n |   med_fwd_ret |   mean_fwd_ret |   p_up |   p_wild |   p_wild_up |   p_wild_dn |   p_sharp_up |
|:-------------------------------------------|-----:|--------------:|---------------:|-------:|---------:|------------:|------------:|-------------:|
| A: ce_drop≤-10% & pe_build≥+5%             |  146 |           8.9 |            9.8 |   54.8 |     32.9 |        20.5 |        12.3 |         13   |
| B: ce_drop≤-10% (alone)                    |  617 |           9.2 |           15.8 |   57.9 |     32.1 |        22.2 |         9.9 |         15.2 |
| C: pe_build≥+5% (alone)                    | 3033 |           0.9 |            2.1 |   51.1 |     35.5 |        18.9 |        16.6 |         11.3 |
| D: ce_drop≤-3% & pe_build≥+2%              | 1622 |           0.3 |            2.3 |   50.4 |     29.6 |        15.1 |        14.5 |          9.3 |
| E: ce_drop≤-10% & pe_build top-5% (≥10.6%) |   32 |          -8.5 |           10   |   37.5 |     25   |        18.8 |         6.2 |         12.5 |
| CONTRA: ce_build≥+10% & pe_drop≤-5%        |  244 |           4.9 |            5.4 |   54.5 |     43   |        24.2 |        18.9 |         14.8 |


### Strict combo (A) across horizons, window=15

| cohort   |   n |   med_fwd_ret |   mean_fwd_ret |   p_up |   p_wild |   p_wild_up |   p_wild_dn |   p_sharp_up |
|:---------|----:|--------------:|---------------:|-------:|---------:|------------:|------------:|-------------:|
| h=15     | 146 |           8   |            7.8 |   61   |     30.8 |        20.5 |        10.3 |         11   |
| h=30     | 146 |           8.9 |            9.8 |   54.8 |     32.9 |        20.5 |        12.3 |         13   |
| h=60     | 139 |         -10.9 |           -1.4 |   45.3 |     47.5 |        24.5 |        23   |         21.6 |


## Window = 30 min

- Freq(CE drop ≥10%): **774**
- Freq(PE build ≥5%): **4844**
- Freq(BOTH combined): **293**

| cohort                                     |    n |   med_fwd_ret |   mean_fwd_ret |   p_up |   p_wild |   p_wild_up |   p_wild_dn |   p_sharp_up | note    |
|:-------------------------------------------|-----:|--------------:|---------------:|-------:|---------:|------------:|------------:|-------------:|:--------|
| A: ce_drop≤-10% & pe_build≥+5%             |  293 |          -1.5 |           -0.4 |   48.1 |     29.4 |        14.7 |        14.7 |          9.6 | nan     |
| B: ce_drop≤-10% (alone)                    |  774 |           4   |           12.6 |   54.4 |     34.5 |        23.9 |        10.6 |         16.8 | nan     |
| C: pe_build≥+5% (alone)                    | 4844 |           1.6 |            1.6 |   51.8 |     33.8 |        18.2 |        15.6 |          9.5 | nan     |
| D: ce_drop≤-3% & pe_build≥+2%              | 1844 |           0.5 |            2.6 |   50.7 |     29.8 |        15   |        14.8 |          8.6 | nan     |
| E: ce_drop≤-10% & pe_build top-5% (≥21.2%) |   18 |         nan   |          nan   |  nan   |    nan   |       nan   |       nan   |        nan   | too few |
| CONTRA: ce_build≥+10% & pe_drop≤-5%        |  492 |          -4.1 |           -0.8 |   45.9 |     30.3 |        15.4 |        14.8 |          9.3 | nan     |


### Strict combo (A) across horizons, window=30

| cohort   |   n |   med_fwd_ret |   mean_fwd_ret |   p_up |   p_wild |   p_wild_up |   p_wild_dn |   p_sharp_up |
|:---------|----:|--------------:|---------------:|-------:|---------:|------------:|------------:|-------------:|
| h=15     | 293 |          -2   |            1.5 |   47.1 |     18.1 |         8.5 |         9.6 |          4.8 |
| h=30     | 293 |          -1.5 |           -0.4 |   48.1 |     29.4 |        14.7 |        14.7 |          9.6 |
| h=60     | 259 |         -23.1 |          -14.3 |   33.6 |     47.9 |        18.1 |        29.7 |         11.6 |


## Window = 60 min

- Freq(CE drop ≥10%): **806**
- Freq(PE build ≥5%): **5617**
- Freq(BOTH combined): **373**

| cohort                                     |    n |   med_fwd_ret |   mean_fwd_ret |   p_up |   p_wild |   p_wild_up |   p_wild_dn |   p_sharp_up |
|:-------------------------------------------|-----:|--------------:|---------------:|-------:|---------:|------------:|------------:|-------------:|
| A: ce_drop≤-10% & pe_build≥+5%             |  373 |          -8.6 |           -3.6 |   41   |     35.7 |        14.5 |        21.2 |          8.8 |
| B: ce_drop≤-10% (alone)                    |  806 |          -0.9 |            8.2 |   48.8 |     36.7 |        21.7 |        15   |         15.4 |
| C: pe_build≥+5% (alone)                    | 5617 |          -1.7 |           -1.7 |   48.1 |     32   |        15.2 |        16.8 |          8.7 |
| D: ce_drop≤-3% & pe_build≥+2%              | 1769 |           0.5 |            0.3 |   50.8 |     30.4 |        14.3 |        16.1 |          8.3 |
| E: ce_drop≤-10% & pe_build top-5% (≥30.8%) |   25 |         -10.2 |           -8.1 |   20   |     52   |        12   |        40   |         12   |
| CONTRA: ce_build≥+10% & pe_drop≤-5%        |  701 |           5.9 |            6.5 |   56.3 |     28.8 |        15.8 |        13   |         10   |


### Strict combo (A) across horizons, window=60

| cohort   |   n |   med_fwd_ret |   mean_fwd_ret |   p_up |   p_wild |   p_wild_up |   p_wild_dn |   p_sharp_up |
|:---------|----:|--------------:|---------------:|-------:|---------:|------------:|------------:|-------------:|
| h=15     | 373 |           0.8 |            1.2 |   52.3 |     16.9 |         8.6 |         8.3 |          4.8 |
| h=30     | 373 |          -8.6 |           -3.6 |   41   |     35.7 |        14.5 |        21.2 |          8.8 |
| h=60     | 335 |         -16   |          -13.4 |   36.1 |     51.9 |        22.1 |        29.9 |         17   |


## Empirical distribution of rolling CE OI change (%)

|   window |    p01 |    p05 |   p25 |   p50 |   p75 |   p95 |   p99 |   max_drop |
|---------:|-------:|-------:|------:|------:|------:|------:|------:|-----------:|
|       15 | -14.82 |  -9.15 | -2.08 |  1.08 |  4.45 | 13.36 | 20.89 |     -75.48 |
|       30 | -15.81 | -10.05 | -2.23 |  2.34 |  7.61 | 23.07 | 61.53 |     -73.4  |
|       60 | -17.15 | -10.79 | -1.78 |  4    | 11.06 | 32.17 | 79.1  |     -73.03 |


**Interpretation:** a 10% CE-OI drop in a 15-min rolling window is itself a rare event — likely beyond the 99th percentile of the empirical distribution. A more realistic 'sudden unwind' threshold is the p05 row shown above.


## Empirical distribution of rolling PE OI change (%)

|   window |    p01 |    p05 |   p50 |   p95 |   p99 |   max_build |
|---------:|-------:|-------:|------:|------:|------:|------------:|
|       15 | -14.19 |  -8.38 |  1    | 10.59 | 17.2  |       46.94 |
|       30 | -15.3  |  -9.53 |  1.76 | 21.22 | 56.67 |     1502.77 |
|       60 | -17.74 | -11.7  |  3.03 | 30.79 | 73.03 |     1841.56 |


## Tail-driven realistic setup — combo of percentile thresholds

| cohort                                     |   n |   med_fwd_ret |   mean_fwd_ret |   p_up |   p_wild |   p_wild_up |   p_wild_dn |   p_sharp_up | note    |
|:-------------------------------------------|----:|--------------:|---------------:|-------:|---------:|------------:|------------:|-------------:|:--------|
| W=15: ce≤p05 (-9.15%) AND pe≥p95 (10.59%)  |  44 |          -4.3 |            5.1 |   43.2 |     27.3 |        15.9 |        11.4 |         11.4 | nan     |
| W=30: ce≤p05 (-10.05%) AND pe≥p95 (21.22%) |  18 |         nan   |          nan   |  nan   |    nan   |       nan   |       nan   |        nan   | too few |
| W=60: ce≤p05 (-10.79%) AND pe≥p95 (30.79%) |  21 |         -11.2 |          -16.8 |   19   |     57.1 |         9.5 |        47.6 |          9.5 | nan     |
