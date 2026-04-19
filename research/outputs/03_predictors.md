# Predictor discovery

- Rows evaluated (per-horizon after dropna): see `n` column
- Horizons: [15, 30, 60] min

## Top 20 features by |rho_signed| (each horizon)


### Horizon = 15 min

| feature            |     n |   rho_signed |   rho_abs |   hit_rate |   top_vs_base |
|:-------------------|------:|-------------:|----------:|-----------:|--------------:|
| spot_rv_30         | 16046 |        0.054 |     0.295 |      0.502 |         1.986 |
| or_low_dist        | 15787 |        0.052 |     0.101 |      0.519 |         1.316 |
| straddle_mom_60    | 13751 |        0.043 |     0.136 |      0.517 |         1.5   |
| or_high_dist       | 15787 |        0.042 |     0.086 |      0.513 |         1.196 |
| iv_skew_mom_60     | 13751 |        0.042 |     0.117 |      0.511 |         1.35  |
| spot_rv_15         | 16058 |        0.04  |     0.267 |      0.502 |         1.816 |
| iv_mom_60          | 13751 |        0.039 |     0.136 |      0.529 |         1.451 |
| net_delta_mom_30   | 15281 |       -0.035 |     0.021 |      0.489 |         1.102 |
| spot_rv_10         | 16060 |        0.034 |     0.243 |      0.502 |         1.786 |
| pcr_oi_mom_30      | 15281 |        0.03  |     0.058 |      0.501 |         1.184 |
| straddle_mom_15    | 16046 |        0.029 |     0.12  |      0.505 |         1.395 |
| net_delta_level    | 16065 |       -0.027 |    -0.087 |      0.492 |         1.032 |
| oi_flow_imb_10     | 16055 |       -0.026 |    -0.063 |      0.488 |         0.923 |
| spot_mom_15        | 16046 |       -0.025 |     0.148 |      0.49  |         1.435 |
| straddle_mom_10    | 16055 |        0.025 |     0.107 |      0.507 |         1.342 |
| pcr_oi_mom_60      | 13751 |       -0.024 |     0.042 |      0.487 |         1.242 |
| oi_flow_imb_15     | 16046 |       -0.023 |    -0.071 |      0.491 |         0.908 |
| straddle_pct_level | 16065 |       -0.022 |     0.105 |      0.502 |         1.289 |
| straddle_mom_5     | 16060 |        0.022 |     0.109 |      0.506 |         1.176 |
| iv_skew_mom_30     | 15281 |        0.022 |     0.088 |      0.509 |         1.22  |


### Horizon = 30 min

| feature            |     n |   rho_signed |   rho_abs |   hit_rate |   top_vs_base |
|:-------------------|------:|-------------:|----------:|-----------:|--------------:|
| or_low_dist        | 15787 |        0.087 |     0.12  |      0.537 |         1.247 |
| spot_rv_30         | 16031 |        0.076 |     0.292 |      0.5   |         1.804 |
| or_high_dist       | 15787 |        0.07  |     0.087 |      0.521 |         1.245 |
| spot_rv_15         | 16043 |        0.064 |     0.279 |      0.5   |         1.706 |
| spot_rv_10         | 16045 |        0.053 |     0.254 |      0.501 |         1.646 |
| pcr_oi_mom_30      | 15266 |        0.046 |     0.063 |      0.51  |         1.175 |
| pcr_oi_level       | 16050 |        0.039 |     0.099 |      0.501 |         1.289 |
| iv_skew_mom_60     | 13736 |        0.034 |     0.087 |      0.508 |         1.34  |
| straddle_pct_level | 16050 |       -0.034 |     0.111 |      0.501 |         1.34  |
| net_delta_level    | 16050 |       -0.031 |    -0.077 |      0.491 |         1.099 |
| straddle_mom_60    | 13736 |        0.03  |     0.131 |      0.513 |         1.433 |
| pcr_oi_mom_15      | 16031 |        0.029 |     0.091 |      0.503 |         1.384 |
| straddle_mom_15    | 16031 |        0.028 |     0.115 |      0.506 |         1.35  |
| straddle_mom_30    | 15266 |        0.024 |     0.101 |      0.505 |         1.312 |
| oi_flow_imb_30     | 15266 |        0.024 |    -0.033 |      0.511 |         0.873 |
| iv_mom_60          | 13736 |        0.023 |     0.12  |      0.52  |         1.422 |
| iv_skew_level      | 16050 |       -0.022 |     0.105 |      0.499 |         1.391 |
| net_delta_mom_30   | 15266 |       -0.02  |     0.015 |      0.486 |         1.141 |
| pcr_oi_mom_10      | 16040 |        0.019 |     0.087 |      0.505 |         1.289 |
| straddle_mom_10    | 16040 |        0.019 |     0.114 |      0.505 |         1.345 |


### Horizon = 60 min

| feature            |     n |   rho_signed |   rho_abs |   hit_rate |   top_vs_base |
|:-------------------|------:|-------------:|----------:|-----------:|--------------:|
| spot_rv_30         | 15208 |        0.122 |     0.29  |      0.503 |         1.799 |
| spot_rv_15         | 15220 |        0.113 |     0.269 |      0.504 |         1.832 |
| spot_rv_10         | 15222 |        0.105 |     0.253 |      0.504 |         1.681 |
| or_low_dist        | 14994 |        0.098 |     0.104 |      0.536 |         1.188 |
| or_high_dist       | 14994 |        0.076 |     0.084 |      0.519 |         1.25  |
| pcr_oi_level       | 15227 |        0.061 |     0.116 |      0.504 |         1.327 |
| net_delta_level    | 15227 |       -0.049 |    -0.046 |      0.483 |         1.192 |
| straddle_mom_30    | 14443 |        0.031 |     0.115 |      0.517 |         1.307 |
| straddle_mom_60    | 12913 |        0.03  |     0.149 |      0.513 |         1.354 |
| iv_skew_level      | 15227 |       -0.03  |     0.134 |      0.501 |         1.49  |
| iv_mom_60          | 12913 |        0.028 |     0.153 |      0.526 |         1.349 |
| straddle_pct_level | 15227 |       -0.027 |     0.117 |      0.504 |         1.349 |
| pcr_oi_mom_60      | 12913 |       -0.024 |     0.036 |      0.491 |         1.107 |
| straddle_mom_15    | 15208 |        0.023 |     0.12  |      0.512 |         1.405 |
| iv_skew_mom_15     | 15208 |        0.022 |     0.092 |      0.507 |         1.252 |
| spot_mom_60        | 12913 |        0.022 |     0.121 |      0.501 |         1.344 |
| iv_mom_30          | 14443 |        0.019 |     0.13  |      0.522 |         1.459 |
| spot_mom_30        | 14443 |        0.017 |     0.117 |      0.5   |         1.459 |
| straddle_mom_5     | 15222 |        0.015 |     0.14  |      0.506 |         1.28  |
| straddle_mom_10    | 15217 |        0.013 |     0.128 |      0.509 |         1.404 |


## Top 10 features by |rho_abs| (volatility prediction, horizon=30)

| feature         |     n |   rho_abs |   rho_signed |   top_vs_base |
|:----------------|------:|----------:|-------------:|--------------:|
| spot_rv_30      | 16031 |     0.292 |        0.076 |         1.804 |
| spot_rv_15      | 16043 |     0.279 |        0.064 |         1.706 |
| spot_rv_10      | 16045 |     0.254 |        0.053 |         1.646 |
| iv_mom_5        | 16045 |     0.134 |        0.009 |         1.457 |
| spot_mom_5      | 16045 |     0.132 |       -0.015 |         1.402 |
| straddle_mom_60 | 13736 |     0.131 |        0.03  |         1.433 |
| iv_mom_10       | 16040 |     0.13  |        0.008 |         1.511 |
| spot_mom_10     | 16040 |     0.13  |       -0.014 |         1.476 |
| iv_mom_15       | 16031 |     0.122 |        0.013 |         1.477 |
| or_low_dist     | 15787 |     0.12  |        0.087 |         1.247 |

## Targeted hypothesis tests

### H1: Straddle expanding → bigger forward move?
- Top-25% straddle_mom_30: median fwd_range_30 = **54.8 pts**, median fwd_abs_30 = **25.2 pts**
- Rest: median fwd_range_30 = **53.5 pts**, median fwd_abs_30 = **24.7 pts**

### H2: Straddle contracting → smaller forward move?
- Bot-25% straddle_mom_30: median fwd_range_30 = **64.1 pts**, median fwd_abs_30 = **30.3 pts**

### H3: Agreement signal (spot↑ + straddle↑ + IV↑ → trend UP)
- Agree UP rows (n=1539): median fwd_ret_30 = **0.3**, mean fwd_ret_30 = **3.7**, P(fwd_ret_30>0) = **50.6%**
- Agree DOWN rows (spot↓ + straddle↑ + IV↑) (n=3429): median fwd_ret_30 = **1.3**, P(fwd_ret_30<0) = **48.5%**

### H4: OI asymmetry → directional?
- PE build + CE quiet (n=1625): median fwd_ret_30 = **-0.7**, P(fwd_ret_30>0) = **49.2%**
- CE build + PE quiet (n=1621): median fwd_ret_30 = **-2.0**, P(fwd_ret_30<0) = **52.3%**

### H5: Time of day — probability of big move (|fwd_ret_30| ≥ 40 pts)

| tb        |   median |   mean |   p_big |
|:----------|---------:|-------:|--------:|
| aft_core  |   31     | 43.246 |   0.408 |
| early_aft |   23     | 32.719 |   0.292 |
| late_aft  |   40.95  | 49.99  |   0.52  |
| late_morn |   24.65  | 32.282 |   0.298 |
| morn_45   |   34.075 | 41.589 |   0.427 |
| morn_mid  |   24.625 | 32.187 |   0.3   |
| noon      |   22.25  | 33.132 |   0.275 |

### H6: Opening-range breakout persistence (> 20 pts beyond OR)
- Above-OR breakout (n=3828): median fwd_ret_30 = **3.2**, P(fwd_ret_30>0) = **53.8%**
- Below-OR breakdown (n=5228): median fwd_ret_30 = **-5.6**, P(fwd_ret_30<0) = **55.8%**
