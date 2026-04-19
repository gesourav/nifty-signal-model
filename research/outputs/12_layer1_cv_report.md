# Layer 1 — Day-Type Classifier (5-fold stratified CV)

- Days: **125**
- Features: **30**
- Target classes: ['UP', 'DOWN', 'NO_TRADE']
- Stratification axes: IV regime × DTE bucket

## Target distribution

| target   |   n |
|:---------|----:|
| DOWN     |  45 |
| NO_TRADE |  44 |
| UP       |  36 |


## Stratum distribution (IV × DTE)

| stratum     |   n |
|:------------|----:|
| LOW_IV|D46  |  41 |
| HIGH_IV|D46 |  24 |
| HIGH_IV|D0  |  16 |
| HIGH_IV|D1  |  14 |
| LOW_IV|D0   |  13 |
| HIGH_IV|D23 |   8 |
| LOW_IV|D1   |   5 |
| LOW_IV|D23  |   4 |


## Per-fold results

|   fold |   n_train |   n_test |   accuracy |   macro_f1 |   UP_p |   UP_r |   DOWN_p |   DOWN_r |   NT_p |   NT_r |
|-------:|----------:|---------:|-----------:|-----------:|-------:|-------:|---------:|---------:|-------:|-------:|
|      1 |       100 |       25 |       0.64 |      0.599 |  0.429 |  1     |    0.769 |    0.769 |  0.6   |  0.333 |
|      2 |       100 |       25 |       0.6  |      0.608 |  0.714 |  0.455 |    0.714 |    0.714 |  0.455 |  0.714 |
|      3 |       100 |       25 |       0.52 |      0.514 |  0.625 |  0.556 |    0.333 |    0.6   |  0.625 |  0.455 |
|      4 |       100 |       25 |       0.48 |      0.451 |  0.333 |  0.333 |    0.538 |    0.875 |  0.5   |  0.273 |
|      5 |       100 |       25 |       0.52 |      0.515 |  0.6   |  0.429 |    0.75  |    0.5   |  0.333 |  0.667 |


## Aggregate CV metrics

- Mean accuracy: **0.552** ± 0.066
- Mean macro-F1: **0.537** ± 0.066


## Per-class accuracy (pooled across folds)

|          |   precision |   recall |    f1 |
|:---------|------------:|---------:|------:|
| UP       |       0.545 |    0.5   | 0.522 |
| DOWN     |       0.62  |    0.689 | 0.653 |
| NO_TRADE |       0.476 |    0.455 | 0.465 |


## Confidence-threshold analysis (full — incl. NO_TRADE)

|   threshold |   n |   coverage_pct |   acc |
|------------:|----:|---------------:|------:|
|        0.45 | 115 |           92   | 0.6   |
|        0.5  | 106 |           84.8 | 0.594 |
|        0.55 |  92 |           73.6 | 0.609 |
|        0.6  |  86 |           68.8 | 0.605 |
|        0.65 |  72 |           57.6 | 0.611 |
|        0.7  |  62 |           49.6 | 0.645 |
|        0.75 |  47 |           37.6 | 0.638 |


## Trade-signal subset (only UP/DOWN predictions) by confidence

|   threshold |   n_trades |   coverage_pct |   acc |
|------------:|-----------:|---------------:|------:|
|        0.45 |         79 |           63.2 | 0.62  |
|        0.5  |         73 |           58.4 | 0.63  |
|        0.55 |         63 |           50.4 | 0.651 |
|        0.6  |         60 |           48   | 0.65  |
|        0.65 |         53 |           42.4 | 0.679 |
|        0.7  |         46 |           36.8 | 0.717 |


## Confusion matrix (pooled across folds)

Rows = true, columns = predicted

|          |   UP |   DOWN |   NO_TRADE |
|:---------|-----:|-------:|-----------:|
| UP       |   18 |      4 |         14 |
| DOWN     |    6 |     31 |          8 |
| NO_TRADE |    9 |     15 |         20 |


## Feature importance (mean across 5 folds)

| feature                  |   mean_importance |   std_importance |
|:-------------------------|------------------:|-----------------:|
| m_eff                    |            0.0608 |           0.0073 |
| m_net                    |            0.0553 |           0.014  |
| spot_slope_morn          |            0.0519 |           0.0092 |
| oi_imb                   |            0.0476 |           0.0111 |
| open_ce_minus_pe_vs_vwap |            0.042  |           0.0104 |
| pcr_chg                  |            0.0401 |           0.0089 |
| open_ce_vs_vwap_1030     |            0.0388 |           0.0092 |
| straddle_vwap_slope      |            0.0372 |           0.0075 |
| open_pe_vs_vwap_1030     |            0.0336 |           0.0076 |
| m_str_chg_pct            |            0.0331 |           0.0039 |
| vwap_cross_count         |            0.033  |           0.0054 |
| spot_rv_morn             |            0.0324 |           0.0029 |
| m_range                  |            0.0323 |           0.0022 |
| dte                      |            0.032  |           0.0067 |
| str_1030                 |            0.032  |           0.0045 |
| pe_oi_d                  |            0.0315 |           0.0029 |
| pcr_open                 |            0.0313 |           0.0021 |
| pcr_1030                 |            0.0307 |           0.0023 |
| str_open                 |            0.0306 |           0.0062 |
| iv_slope_morn            |            0.0302 |           0.0045 |
