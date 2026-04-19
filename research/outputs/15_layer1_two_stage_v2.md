# Layer 1 v4 — Two-Stage with Fixed Labels & Purpose-Built Features

- Total days: **125**
- TREND (UP/DOWN morning-visible): **71**
  - UP: 29  DOWN: 42
- NO_TRADE (incl. LATE_TREND, REVERSAL, CHOPPY, FLAT): **54**
- Max possible coverage at 100% trend acc: **56.8%**

## Stage 1 — TREND vs NON_TREND (per fold)

|   fold |   s1_acc |   s1_f1 |
|-------:|---------:|--------:|
|      1 |     0.52 |   0.625 |
|      2 |     0.6  |   0.583 |
|      3 |     0.56 |   0.56  |
|      4 |     0.44 |   0.462 |
|      5 |     0.52 |   0.625 |

- Mean S1 accuracy: **0.528**
- Mean S1 F1:       **0.571**

## Stage 2 — UP vs DOWN on TREND days (per fold)

|   fold |   n_trend_test |   s2_acc |
|-------:|---------------:|---------:|
|      1 |             16 |    0.812 |
|      2 |             16 |    0.688 |
|      3 |             11 |    0.909 |
|      4 |             10 |    0.9   |
|      5 |             18 |    0.778 |

- Mean S2 accuracy: **0.817**

## Top operating points by accuracy

|   tau_trend |   tau_dir |   n |   coverage_pct |   acc |   n_correct |   n_nt_fired |   n_trend_fired |   trend_dir_acc |
|------------:|----------:|----:|---------------:|------:|------------:|-------------:|----------------:|----------------:|
|        0.6  |      0.75 |  41 |           32.8 | 0.659 |          27 |           13 |              28 |           0.964 |
|        0.6  |      0.8  |  35 |           28   | 0.657 |          23 |           11 |              24 |           0.958 |
|        0.75 |      0.75 |  36 |           28.8 | 0.639 |          23 |           12 |              24 |           0.958 |
|        0.75 |      0.8  |  30 |           24   | 0.633 |          19 |           10 |              20 |           0.95  |
|        0.65 |      0.75 |  38 |           30.4 | 0.632 |          24 |           13 |              25 |           0.96  |
|        0.8  |      0.75 |  27 |           21.6 | 0.63  |          17 |            9 |              18 |           0.944 |
|        0.6  |      0.65 |  46 |           36.8 | 0.63  |          29 |           16 |              30 |           0.967 |
|        0.65 |      0.8  |  32 |           25.6 | 0.625 |          20 |           11 |              21 |           0.952 |
|        0.7  |      0.75 |  37 |           29.6 | 0.622 |          23 |           13 |              24 |           0.958 |
|        0.6  |      0.7  |  44 |           35.2 | 0.614 |          27 |           16 |              28 |           0.964 |

## 55–70 % coverage band (target zone)

|   tau_trend |   tau_dir |   n |   coverage_pct |   acc |   n_correct |   n_nt_fired |   n_trend_fired |   trend_dir_acc |
|------------:|----------:|----:|---------------:|------:|------------:|-------------:|----------------:|----------------:|
|        0.4  |      0.65 |  72 |           57.6 | 0.556 |          40 |           28 |              44 |           0.909 |
|        0.4  |      0.6  |  76 |           60.8 | 0.539 |          41 |           30 |              46 |           0.891 |
|        0.45 |      0.6  |  69 |           55.2 | 0.536 |          37 |           28 |              41 |           0.902 |
|        0.4  |      0.55 |  81 |           64.8 | 0.506 |          41 |           32 |              49 |           0.837 |
|        0.45 |      0.55 |  74 |           59.2 | 0.5   |          37 |           30 |              44 |           0.841 |

## All operating points with accuracy ≥ 0.70

_No points reach 70 % accuracy._

## Confusion at best-band op point (τ_trend=0.4, τ_dir=0.65)

| true     |   UP |   DOWN |   no_signal |
|:---------|-----:|-------:|------------:|
| UP       |   12 |      2 |          15 |
| DOWN     |    2 |     28 |          12 |
| NO_TRADE |   14 |     14 |          26 |
