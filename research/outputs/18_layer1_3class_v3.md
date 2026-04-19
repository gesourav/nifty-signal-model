# Layer 1 v6 — 3-class XGB with trajectory features

- Total days: **122**
- Targets: UP 29  DOWN 41  NO_TRADE 52
- Features: 63

## Per-fold accuracy (argmax)

|   fold |   acc |   f1_macro |
|-------:|------:|-----------:|
|      1 | 0.64  |      0.468 |
|      2 | 0.36  |      0.37  |
|      3 | 0.542 |      0.566 |
|      4 | 0.583 |      0.521 |
|      5 | 0.5   |      0.522 |

- Mean: **0.525** ± 0.106

## Argmax confusion (pooled)

|           |   pred_DOWN |   pred_NT |   pred_UP |
|:----------|------------:|----------:|----------:|
| true_DOWN |          27 |        13 |         1 |
| true_NT   |          14 |        25 |        13 |
| true_UP   |           2 |        15 |        12 |

## Top operating points by accuracy (threshold sweep)

|   tau | above_nt   |   n |   coverage_pct |   acc |   n_correct |   n_nt_fired |   trend_dir_acc |
|------:|:-----------|----:|---------------:|------:|------------:|-------------:|----------------:|
|  0.65 | False      |  48 |           39.3 | 0.667 |          32 |           15 |           0.97  |
|  0.65 | True       |  48 |           39.3 | 0.667 |          32 |           15 |           0.97  |
|  0.55 | False      |  58 |           47.5 | 0.621 |          36 |           21 |           0.973 |
|  0.55 | True       |  58 |           47.5 | 0.621 |          36 |           21 |           0.973 |
|  0.7  | False      |  42 |           34.4 | 0.619 |          26 |           15 |           0.963 |
|  0.7  | True       |  42 |           34.4 | 0.619 |          26 |           15 |           0.963 |
|  0.6  | False      |  57 |           46.7 | 0.614 |          35 |           21 |           0.972 |
|  0.6  | True       |  57 |           46.7 | 0.614 |          35 |           21 |           0.972 |
|  0.8  | True       |  28 |           23   | 0.607 |          17 |           11 |           1     |
|  0.8  | False      |  28 |           23   | 0.607 |          17 |           11 |           1     |
|  0.5  | False      |  64 |           52.5 | 0.594 |          38 |           23 |           0.927 |
|  0.5  | True       |  64 |           52.5 | 0.594 |          38 |           23 |           0.927 |
|  0.75 | True       |  36 |           29.5 | 0.583 |          21 |           15 |           1     |
|  0.75 | False      |  36 |           29.5 | 0.583 |          21 |           15 |           1     |
|  0.45 | True       |  66 |           54.1 | 0.576 |          38 |           25 |           0.927 |

## 55–70 % coverage band

|   tau | above_nt   |   n |   coverage_pct |   acc |   n_correct |   n_nt_fired |   trend_dir_acc |
|------:|:-----------|----:|---------------:|------:|------------:|-------------:|----------------:|
|  0.3  | True       |  69 |           56.6 | 0.565 |          39 |           27 |           0.929 |
|  0.35 | True       |  69 |           56.6 | 0.565 |          39 |           27 |           0.929 |
|  0.4  | True       |  68 |           55.7 | 0.559 |          38 |           27 |           0.927 |
|  0.45 | False      |  68 |           55.7 | 0.559 |          38 |           26 |           0.905 |
|  0.4  | False      |  74 |           60.7 | 0.541 |          40 |           30 |           0.909 |
|  0.35 | False      |  82 |           67.2 | 0.512 |          42 |           34 |           0.875 |

## Operating points with accuracy ≥ 0.70

_None reach ≥ 0.70 accuracy._

## Top 25 features

| feature                  |   importance |
|:-------------------------|-------------:|
| spot_slope_morn          |    0.0524408 |
| open_pe_vs_vwap_1030     |    0.0362596 |
| m_eff                    |    0.0348649 |
| open_ce_minus_pe_vs_vwap |    0.0292742 |
| open_ce_vs_vwap_1030     |    0.0247437 |
| m_net                    |    0.0230332 |
| net_1015                 |    0.0219126 |
| new_low_count            |    0.0214171 |
| straddle_vwap_slope      |    0.0205746 |
| hi_lo_imb                |    0.01899   |
| ce_vs_vwap_1030          |    0.0188288 |
| pcr_chg                  |    0.0182775 |
| oi_imb                   |    0.0178029 |
| abs_m_eff                |    0.017784  |
| str_open                 |    0.0173996 |
| range_1015               |    0.0173805 |
| range_0945               |    0.0173178 |
| net_0945                 |    0.017049  |
| pcr_monotonicity         |    0.0163926 |
| net_monotonicity         |    0.0162437 |
| iv_slope_morn            |    0.0162127 |
| pcr_total_drift          |    0.0157981 |
| m_range                  |    0.0157632 |
| iv_monotonicity          |    0.0156661 |
| pe_vs_vwap_1030          |    0.0154909 |