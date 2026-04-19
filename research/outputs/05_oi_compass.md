# OI Compass analysis

- Minute rows: 15,319  (09:45–14:45 only)

## Baseline (all rows): P(fwd_ret_30 > 0) = **50.3%**, median |fwd_ret_30| = **24.9 pts**

## Rolling net-flow (dPE − dCE) → forward direction

|   window |   horizon |   n_signif |   median_abs_net |   hit_rate |   med_fwd_abs |
|---------:|----------:|-----------:|-----------------:|-----------:|--------------:|
|       15 |        15 |       4590 |      1.10588e+07 |       50.5 |        18.675 |
|       15 |        30 |       4586 |      1.10588e+07 |       53.1 |        25.75  |
|       15 |        60 |       4339 |      1.10885e+07 |       49.9 |        36.95  |
|       30 |        15 |       4587 |      1.38367e+07 |       51.4 |        17.85  |
|       30 |        30 |       4581 |      1.38466e+07 |       50.9 |        24.55  |
|       30 |        60 |       4333 |      1.37413e+07 |       49.3 |        36.4   |
|       60 |        15 |       4126 |      1.74249e+07 |       49   |        17.55  |
|       60 |        30 |       4121 |      1.74739e+07 |       50.3 |        22.15  |
|       60 |        60 |       3875 |      1.74806e+07 |       47.9 |        34.85  |


## Compass flags → forward 30-min return

| flag               | expected   |    n |   med_fwd_ret |   med_fwd_abs |   p_expected_dir |
|:-------------------|:-----------|-----:|--------------:|--------------:|-----------------:|
| fresh_pe_write_15  | up         | 3242 |           1.9 |          25.8 |             52.3 |
| fresh_ce_write_15  | down       | 4218 |          -0   |          24.8 |             50   |
| fresh_pe_unwind_15 | down       | 4277 |          -1.1 |          25.1 |             51.2 |
| fresh_ce_unwind_15 | up         | 4064 |          -0   |          23.2 |             49.9 |
| fresh_pe_write_30  | up         | 3206 |           1.4 |          24.9 |             51.4 |
| fresh_ce_write_30  | down       | 4650 |          -1.1 |          24.4 |             51.4 |
| fresh_pe_unwind_30 | down       | 3871 |          -0.2 |          24.7 |             50.1 |
| fresh_ce_unwind_30 | up         | 3622 |          -0   |          23.1 |             49.9 |
| fresh_pe_write_60  | up         | 3077 |           0.3 |          21.7 |             50.2 |
| fresh_ce_write_60  | down       | 4448 |          -0.1 |          24.4 |             50   |
| fresh_pe_unwind_60 | down       | 3480 |           0.6 |          22.6 |             49.3 |
| fresh_ce_unwind_60 | up         | 2943 |          -0.2 |          22.8 |             49.6 |


## High-conviction Compass flags (flag=1 AND |net_W| in top decile of day)

| flag              | expected   |    n |   med_fwd_ret |   med_fwd_abs |   p_expected_dir |
|:------------------|:-----------|-----:|--------------:|--------------:|-----------------:|
| fresh_pe_write_15 | up         | 1015 |           3   |          29.3 |             54.1 |
| fresh_ce_write_15 | down       | 1266 |          -3.1 |          28.2 |             52.8 |
| fresh_pe_write_30 | up         |  770 |          -0.1 |          26.5 |             49.7 |
| fresh_ce_write_30 | down       | 1048 |           1.6 |          28.6 |             48.7 |
| fresh_pe_write_60 | up         |  694 |          -5.5 |          21   |             41.8 |
| fresh_ce_write_60 | down       |  902 |          -4.1 |          22.9 |             54.5 |


## 'Concentrated late writing' — share of day's build in last 15 min ≥ 50%

| side   | expected   |   n |   med_fwd_ret |   p_expected_dir |
|:-------|:-----------|----:|--------------:|-----------------:|
| CE     | down       | 143 |           5.1 |             45.5 |


## Combined: Compass flag + Opening-Range break (context)

| setup                                   | expected   |    n |   med_fwd_ret |   p_expected_dir |
|:----------------------------------------|:-----------|-----:|--------------:|-----------------:|
| fresh_PE_write_15 + above_OR            | up         | 1140 |           4.6 |             54.8 |
| fresh_CE_write_15 + below_OR            | down       | 1837 |          -6.1 |             55.8 |
| fresh_PE_write_15 + below_OR (conflict) | up         | 1068 |          -3.2 |             46.1 |
| fresh_PE_write_30 + above_OR            | up         | 1211 |           6.2 |             57.1 |
| fresh_CE_write_30 + below_OR            | down       | 2085 |          -4.7 |             55.1 |
| fresh_PE_write_30 + below_OR (conflict) | up         |  940 |          -4.9 |             45.1 |
| fresh_PE_write_60 + above_OR            | up         | 1247 |           3   |             54.2 |
| fresh_CE_write_60 + below_OR            | down       | 1977 |          -2.4 |             53.4 |
| fresh_PE_write_60 + below_OR (conflict) | up         |  818 |          -9.2 |             39.6 |


## Compass signal quality by day regime (auto-label)

| regime        |   n_days |   pe_write_n |   pe_write_p_up |   ce_write_n |   ce_write_p_dn |
|:--------------|---------:|-------------:|----------------:|-------------:|----------------:|
| CHOPPY        |       18 |         1106 |            49.2 |         1549 |            48.2 |
| REVERSAL_DOWN |        7 |          471 |            58.4 |          632 |            52.8 |
| REVERSAL_UP   |        5 |          395 |            39   |          437 |            54.9 |
| TREND_DOWN    |       12 |          601 |            37.4 |         1199 |            66.1 |
| TREND_UP      |        9 |          633 |            71.1 |          833 |            33   |
