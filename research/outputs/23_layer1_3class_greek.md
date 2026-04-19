# Layer 1 v8 — 3-class + greek ratios (Θ/Δ, Θ/ν, γ concentration)

- Total days: **122**
- Counts: UP 44, DOWN 56, RANGE 22
- Features: 124 (base 86 + v5 38)

## Per-fold accuracy (argmax)

|   fold |   acc |   f1_macro |   n_test |
|-------:|------:|-----------:|---------:|
|      1 | 0.48  |      0.413 |       25 |
|      2 | 0.6   |      0.53  |       25 |
|      3 | 0.583 |      0.571 |       24 |
|      4 | 0.458 |      0.441 |       24 |
|      5 | 0.5   |      0.443 |       24 |

- Mean acc: **0.524** ± 0.063
- Macro-F1: **0.480**

## Pooled confusion matrix (argmax)

|            |   pred_DOWN |   pred_RANGE |   pred_UP |
|:-----------|------------:|-------------:|----------:|
| true_DOWN  |          34 |            4 |        18 |
| true_RANGE |           6 |            7 |         9 |
| true_UP    |          13 |            8 |        23 |

## Threshold sweep

|   tau |   n |   coverage_pct |   acc |   UP_n |   UP_acc |   DOWN_n |   DOWN_acc |   RANGE_n |   RANGE_acc |
|------:|----:|---------------:|------:|-------:|---------:|---------:|-----------:|----------:|------------:|
|  0.4  | 118 |           96.7 | 0.517 |     49 |    0.449 |       50 |      0.64  |        19 |       0.368 |
|  0.45 | 117 |           95.9 | 0.513 |     49 |    0.449 |       50 |      0.64  |        18 |       0.333 |
|  0.5  | 105 |           86.1 | 0.552 |     45 |    0.467 |       47 |      0.681 |        13 |       0.385 |
|  0.55 |  97 |           79.5 | 0.567 |     40 |    0.475 |       45 |      0.689 |        12 |       0.417 |
|  0.6  |  85 |           69.7 | 0.612 |     34 |    0.529 |       42 |      0.714 |         9 |       0.444 |
|  0.65 |  76 |           62.3 | 0.605 |     31 |    0.516 |       39 |      0.718 |         6 |       0.333 |
|  0.7  |  62 |           50.8 | 0.645 |     24 |    0.542 |       34 |      0.765 |         4 |       0.25  |
|  0.75 |  53 |           43.4 | 0.642 |     21 |    0.524 |       30 |      0.767 |         2 |       0     |
|  0.8  |  46 |           37.7 | 0.696 |     16 |    0.562 |       29 |      0.793 |         1 |       0     |

## Top 25 features by importance

| feature              |   importance |
|:---------------------|-------------:|
| m_net                |   0.0211119  |
| spot_slope_morn      |   0.0200544  |
| m_eff                |   0.0178007  |
| net_1015             |   0.0165739  |
| open_pe_vs_vwap_1030 |   0.0155323  |
| oi_imb               |   0.0152088  |
| range_1015           |   0.0139089  |
| new_low_count        |   0.0138542  |
| range_0945           |   0.0132368  |
| range_per_iv         |   0.0126317  |
| m_range              |   0.0125594  |
| hi_lo_imb            |   0.0122116  |
| straddle_vwap_slope  |   0.0121645  |
| open_ce_vs_vwap_1030 |   0.0115809  |
| net_delta_open       |   0.0111587  |
| abs_oi_imb           |   0.0110492  |
| net_1000             |   0.0104011  |
| vol_dir_confirm      |   0.0103164  |
| straddle_comp        |   0.0103006  |
| otm_pe_iv_1030       |   0.0102278  |
| net_delta_chg        |   0.0101967  |
| iv_spot_div          |   0.0101022  |
| range_growth_ratio   |   0.0100821  |
| ba_spread_ce_1030    |   0.00992007 |
| straddle_vs_range    |   0.00986292 |

## Greek feature ranks

| feature                         |   rank |
|:--------------------------------|-------:|
| atm_ce_theta_vega_1030          |     28 |
| chain_theta_total_1030          |     29 |
| atm_iv_expansion                |     33 |
| otm1_pe_theta_vega_1030         |     35 |
| otm1_iv_skew_chg                |     36 |
| chain_vega_theta_abs_ratio_1030 |     40 |
| gamma_conc_near_chg             |     42 |
| chain_gamma_total_chg           |     44 |
| atm_pe_theta_vega_chg           |     45 |
| atm_gamma_vega_1030             |     46 |
| chain_gamma_total_1030          |     56 |
| otm1_ce_theta_delta_1030        |     58 |
| itm_otm_vega_imb_1030           |     65 |
| otm1_pe_theta_delta_chg         |     66 |
| gamma_conc_atm_1030             |     67 |
| gamma_conc_atm_chg              |     69 |
| atm_ce_theta_vega_chg           |     72 |
| otm2_gamma_skew_chg             |     74 |
| gamma_conc_near_1030            |     75 |
| otm2_ce_theta_delta_1030        |     76 |
| atm_ce_theta_delta_chg          |     78 |
| otm1_gamma_skew_1030            |     80 |
| atm_pe_theta_delta_chg          |     85 |
| chain_vega_total_1030           |     86 |
| otm2_gamma_skew_1030            |     89 |
| atm_ce_theta_delta_1030         |     90 |
| otm1_iv_skew_1030               |     92 |
| otm1_vega_skew_chg              |     97 |
| otm1_ce_theta_delta_chg         |     98 |
| otm1_vega_skew_1030             |     99 |
| chain_vega_total_chg            |    100 |
| otm1_pe_theta_delta_1030        |    104 |
| chain_theta_total_chg           |    105 |
| atm_pe_theta_delta_1030         |    106 |
| otm2_pe_theta_delta_1030        |    117 |
| otm1_gamma_skew_chg             |    118 |
| otm1_ce_theta_vega_1030         |    119 |
| atm_pe_theta_vega_1030          |    123 |