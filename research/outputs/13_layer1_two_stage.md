# Layer 1 v2 — Two-Stage Classifier

- Days: **125**
- Stage 1 positive (TREND): 81 / 125 (64.8%)
- Stage 2 positive (UP within TREND): 36

## Stage-1 per-fold (TREND vs NON_TREND)

|   fold |   n_test |   s1_acc |   s1_f1 |   s1_precision |   s1_recall |
|-------:|---------:|---------:|--------:|---------------:|------------:|
|      1 |       25 |     0.6  |   0.722 |          0.65  |       0.812 |
|      2 |       25 |     0.8  |   0.857 |          0.882 |       0.833 |
|      3 |       25 |     0.68 |   0.75  |          0.667 |       0.857 |
|      4 |       25 |     0.6  |   0.706 |          0.6   |       0.857 |
|      5 |       25 |     0.56 |   0.686 |          0.75  |       0.632 |


- Mean accuracy: **0.648** ± 0.095
- Mean F1 (TREND class): **0.744**

## Combined trade-signal grid (τ_trend × τ_dir)

For each threshold combo: n=days fired, coverage_pct, acc=fraction where trade direction was correct.


### Accuracy

|   tau_trend |   0.5 |   0.55 |   0.6 |   0.65 |   0.7 |
|------------:|------:|-------:|------:|-------:|------:|
|        0.4  | 0.549 |  0.573 | 0.57  |  0.605 | 0.627 |
|        0.45 | 0.547 |  0.573 | 0.57  |  0.6   | 0.62  |
|        0.5  | 0.571 |  0.586 | 0.583 |  0.615 | 0.638 |
|        0.55 | 0.576 |  0.593 | 0.59  |  0.625 | 0.651 |
|        0.6  | 0.568 |  0.584 | 0.587 |  0.623 | 0.65  |
|        0.65 | 0.571 |  0.589 | 0.592 |  0.636 | 0.667 |
|        0.7  | 0.576 |  0.587 | 0.59  |  0.632 | 0.667 |


### Coverage %

|   tau_trend |   0.5 |   0.55 |   0.6 |   0.65 |   0.7 |
|------------:|------:|-------:|------:|-------:|------:|
|        0.4  |  81.6 |   76.8 |  74.4 |   68.8 |  60   |
|        0.45 |  76   |   71.2 |  68.8 |   64   |  56.8 |
|        0.5  |  72.8 |   69.6 |  67.2 |   62.4 |  55.2 |
|        0.55 |  68   |   64.8 |  62.4 |   57.6 |  50.4 |
|        0.6  |  64.8 |   61.6 |  60   |   55.2 |  48   |
|        0.65 |  61.6 |   58.4 |  56.8 |   52.8 |  45.6 |
|        0.7  |  52.8 |   50.4 |  48.8 |   45.6 |  38.4 |


## Best operating points by accuracy

|   tau_trend |   tau_dir |   n |   coverage_pct |   acc |
|------------:|----------:|----:|---------------:|------:|
|        0.7  |       0.7 |  48 |           38.4 | 0.667 |
|        0.65 |       0.7 |  57 |           45.6 | 0.667 |
|        0.55 |       0.7 |  63 |           50.4 | 0.651 |
|        0.6  |       0.7 |  60 |           48   | 0.65  |
|        0.5  |       0.7 |  69 |           55.2 | 0.638 |


## Best operating points in 55–70% coverage band

|   tau_trend |   tau_dir |   n |   coverage_pct |   acc |
|------------:|----------:|----:|---------------:|------:|
|        0.5  |      0.7  |  69 |           55.2 | 0.638 |
|        0.4  |      0.7  |  75 |           60   | 0.627 |
|        0.55 |      0.65 |  72 |           57.6 | 0.625 |


## Confusion at τ_trend=0.5, τ_dir=0.6

| true     |   DOWN |   UP |
|:---------|-------:|-----:|
| DOWN     |     33 |    4 |
| NO_TRADE |     12 |   12 |
| UP       |      7 |   16 |


## Stage-1 feature importance

| feature               |   mean_importance |
|:----------------------|------------------:|
| m_range               |            0.0575 |
| oi_imb                |            0.0483 |
| m_eff                 |            0.0453 |
| m_net                 |            0.0443 |
| pcr_chg               |            0.0383 |
| vwap_cross_count      |            0.0376 |
| spot_rv_morn          |            0.0358 |
| str_1030              |            0.0352 |
| open_ce_vs_vwap_1030  |            0.0349 |
| iv_slope_morn         |            0.0347 |
| dte                   |            0.0343 |
| ce_oi_d               |            0.0341 |
| straddle_vwap_slope   |            0.0341 |
| ce_vs_vwap_1030       |            0.0341 |
| straddle_vs_vwap_1030 |            0.0338 |


## Stage-2 feature importance (direction on TREND days)

| feature                  |   mean_importance |
|:-------------------------|------------------:|
| spot_slope_morn          |            0.1177 |
| m_net                    |            0.0966 |
| oi_imb                   |            0.0707 |
| m_eff                    |            0.061  |
| open_ce_minus_pe_vs_vwap |            0.0553 |
| pcr_chg                  |            0.0497 |
| pcr_1030                 |            0.048  |
| open_ce_vs_vwap_1030     |            0.0472 |
| open_pe_vs_vwap_1030     |            0.0406 |
| straddle_vwap_slope      |            0.0359 |
| iv_slope_morn            |            0.0355 |
| pe_vs_vwap_1030          |            0.034  |
| m_iv_chg                 |            0.0316 |
| pe_oi_d                  |            0.0293 |
| ce_vs_vwap_1030          |            0.0233 |
