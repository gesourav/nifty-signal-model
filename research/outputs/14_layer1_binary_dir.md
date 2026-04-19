# Layer 1 v3 — Binary UP/DOWN Model (trained on TREND days only)

- Total days: **125**
- TREND days (train): **71**
  - UP: 29  DOWN: 42
- NO_TRADE days (only in test): **54**

## Confidence threshold sweep — BASE features (30)

|   tau |   n |   coverage_pct |   acc |   n_correct |   n_nt_fired |
|------:|----:|---------------:|------:|------------:|-------------:|
|  0.5  | 125 |          100   | 0.44  |          55 |           54 |
|  0.55 | 122 |           97.6 | 0.443 |          54 |           52 |
|  0.6  | 113 |           90.4 | 0.46  |          52 |           48 |
|  0.65 | 111 |           88.8 | 0.468 |          52 |           47 |
|  0.7  | 104 |           83.2 | 0.471 |          49 |           44 |
|  0.75 |  97 |           77.6 | 0.485 |          47 |           41 |
|  0.8  |  82 |           65.6 | 0.549 |          45 |           30 |

## Confidence threshold sweep — ALL features (30 + 9 engineered)

|   tau |   n |   coverage_pct |   acc |   n_correct |   n_nt_fired |
|------:|----:|---------------:|------:|------------:|-------------:|
|  0.5  | 125 |          100   | 0.432 |          54 |           54 |
|  0.55 | 121 |           96.8 | 0.438 |          53 |           53 |
|  0.6  | 114 |           91.2 | 0.456 |          52 |           51 |
|  0.65 | 108 |           86.4 | 0.481 |          52 |           46 |
|  0.7  | 101 |           80.8 | 0.505 |          51 |           40 |
|  0.75 |  92 |           73.6 | 0.5   |          46 |           37 |
|  0.8  |  84 |           67.2 | 0.524 |          44 |           32 |

## Best points in 55–70% coverage (all features)

|   tau |   n |   coverage_pct |   acc |   n_correct |   n_nt_fired |
|------:|----:|---------------:|------:|------------:|-------------:|
|   0.8 |  84 |           67.2 | 0.524 |          44 |           32 |

## Feature importance (UP/DOWN model, all features)

| feature                  |   importance |
|:-------------------------|-------------:|
| spot_slope_morn          |    0.0943687 |
| open_pe_vs_vwap_1030     |    0.0767783 |
| open_ce_vs_vwap_1030     |    0.0699371 |
| open_ce_minus_pe_vs_vwap |    0.06768   |
| m_eff                    |    0.0533578 |
| oi_imb                   |    0.0500315 |
| m_iv_chg                 |    0.0478091 |
| m_net                    |    0.0448543 |
| straddle_vwap_slope      |    0.038384  |
| m_or_break_up            |    0.038191  |
| range_per_iv             |    0.0304692 |
| iv_slope_morn            |    0.0243047 |
| m_str_chg_pct            |    0.0205306 |
| trend_conviction         |    0.0200381 |
| spot_rv_morn             |    0.0197443 |
| abs_oi_imb               |    0.0191494 |
| abs_m_eff                |    0.0188481 |
| time_to_first_vwap_touch |    0.0188079 |
| iv_spot_div              |    0.0187556 |
| pcr_chg                  |    0.0186525 |
| straddle_comp            |    0.0180618 |
| vwap_cross_count         |    0.0170162 |
| pe_oi_d                  |    0.0165183 |
| pe_vs_vwap_1030          |    0.0154646 |
| pcr_open                 |    0.0149778 |
