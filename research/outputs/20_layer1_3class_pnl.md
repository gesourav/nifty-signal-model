# Layer 1 v7 — 3-class (UP/DOWN/RANGE) with pnl-based labels + greek features

- Total days: **122**
- Label rule: UP if day_net > +40, DOWN if day_net < -40, else RANGE
- Counts: UP 38, DOWN 46, RANGE 38
- Features: 86

## Per-fold accuracy (argmax, no threshold)

|   fold |   acc |   f1_macro |   n_test |
|-------:|------:|-----------:|---------:|
|      1 |  0.48 |      0.462 |       25 |
|      2 |  0.48 |      0.469 |       25 |
|      3 |  0.5  |      0.496 |       24 |
|      4 |  0.5  |      0.487 |       24 |
|      5 |  0.5  |      0.5   |       24 |

- Mean acc: **0.492** ± 0.011
- Macro-F1: **0.483**

## Pooled confusion matrix (argmax)

|            |   pred_DOWN |   pred_RANGE |   pred_UP |
|:-----------|------------:|-------------:|----------:|
| true_DOWN  |          23 |           13 |        10 |
| true_RANGE |          11 |           17 |        10 |
| true_UP    |           9 |            9 |        20 |

## Threshold sweep (confidence floor `tau`)

|   tau |   n |   coverage_pct |   acc |   UP_n |   UP_acc |   DOWN_n |   DOWN_acc |   RANGE_n |   RANGE_acc |
|------:|----:|---------------:|------:|-------:|---------:|---------:|-----------:|----------:|------------:|
|  0.4  | 119 |           97.5 | 0.496 |     40 |    0.5   |       42 |      0.548 |        37 |       0.432 |
|  0.45 | 116 |           95.1 | 0.509 |     40 |    0.5   |       39 |      0.59  |        37 |       0.432 |
|  0.5  | 103 |           84.4 | 0.515 |     35 |    0.514 |       35 |      0.6   |        33 |       0.424 |
|  0.55 |  92 |           75.4 | 0.522 |     29 |    0.483 |       35 |      0.6   |        28 |       0.464 |
|  0.6  |  80 |           65.6 | 0.538 |     23 |    0.565 |       33 |      0.606 |        24 |       0.417 |
|  0.65 |  72 |           59   | 0.514 |     20 |    0.55  |       30 |      0.6   |        22 |       0.364 |
|  0.7  |  58 |           47.5 | 0.569 |     17 |    0.647 |       26 |      0.654 |        15 |       0.333 |
|  0.75 |  55 |           45.1 | 0.564 |     17 |    0.647 |       23 |      0.652 |        15 |       0.333 |
|  0.8  |  44 |           36.1 | 0.614 |     14 |    0.714 |       21 |      0.619 |         9 |       0.444 |

## Top 25 features by importance

| feature              |   importance |
|:---------------------|-------------:|
| m_net                |    0.0375903 |
| m_eff                |    0.0269392 |
| net_1015             |    0.0213971 |
| hi_lo_imb            |    0.0210943 |
| vol_dir_confirm      |    0.0208675 |
| vol_imb              |    0.0206488 |
| new_low_count        |    0.0204964 |
| spot_slope_morn      |    0.0201539 |
| oi_imb               |    0.0188638 |
| open_ce_vs_vwap_1030 |    0.0160883 |
| straddle_vwap_slope  |    0.0158761 |
| max_pain_drift       |    0.0157859 |
| net_monotonicity     |    0.0154785 |
| ba_spread_mean_morn  |    0.0154745 |
| abs_oi_imb           |    0.01467   |
| ce_pe_vol_ratio      |    0.0135431 |
| pe_oi_d              |    0.0135147 |
| range_0945           |    0.0134247 |
| str_1030             |    0.0134147 |
| dte                  |    0.0132737 |
| pcr_1030             |    0.013155  |
| net_delta_chg        |    0.0130884 |
| net_delta_open       |    0.01299   |
| abs_m_eff            |    0.0129319 |
| straddle_comp        |    0.0126491 |