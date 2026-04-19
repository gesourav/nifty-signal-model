# Data Sanity Report

- Total files scanned: **138**
- Cutoff for 12-sec data: **2026-01-22**

## Summary

| Category | Count |
|---|---|
| Total files | 138 |
| OK | 131 |
| INCOMPLETE (below timestamp threshold) | 7 |
| SUSPECT_FREQ (unexpected gap size) | 0 |
| Early 12-sec (Jan 14-21, pre-cutoff rollout) | 4 |
| READ_ERROR / missing col | 0 |
| Pre-cutoff ~30sec (before 2026-01-22) | 83 |
| Post-cutoff 12sec (from 2026-01-22) | 51 |
| **Estimated usable total** | **135** |

## Pre-cutoff files (1-min, before 2026-01-22)

- Count: 83
- OK: 77
- INCOMPLETE: 6
- Median unique timestamps: 700
- VWAP col present in any: True
- VWAP col present in all: False

## Post-cutoff files (12-sec, from 2026-01-22)

- Count: 51
- OK: 50
- INCOMPLETE: 1
- Median unique timestamps: 1656
- VWAP col present in any: True
- VWAP col present in all: True

## Usable files for modelling

- 1-min OK: **77 days** → can use if 1-min features are sufficient
- 12-sec OK: **50 days** → full intraday tick features available

## INCOMPLETE files

|     date | expected_freq   |   n_unique_ts |   expected_ts |   completeness_pct | ts_start   | ts_end   |
|---------:|:----------------|--------------:|--------------:|-------------------:|:-----------|:---------|
| 20250917 | 1min            |           366 |           700 |               52.3 | 09:16:08   | 12:35:05 |
| 20251210 | 1min            |            85 |           700 |               12.1 | 09:16:09   | 10:01:33 |
| 20251211 | 1min            |           363 |           700 |               51.9 | 09:16:07   | 12:29:54 |
| 20251212 | 1min            |           363 |           700 |               51.9 | 09:16:01   | 12:30:04 |
| 20251215 | 1min            |           361 |           700 |               51.6 | 09:16:19   | 12:29:49 |
| 20251216 | 1min            |           359 |           700 |               51.3 | 09:16:06   | 12:29:55 |
| 20260216 | 12sec           |          1324 |          1875 |               70.6 | 09:34:14   | 14:26:13 |

## SUSPECT_FREQ files

None.


## Full file listing

|     date | expected_freq   |   n_unique_ts |   completeness_pct | has_vwap_col   |   vwap_coverage_pct | vol_is_cumulative   | status     |
|---------:|:----------------|--------------:|-------------------:|:---------------|--------------------:|:--------------------|:-----------|
| 20250725 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20250728 | 1min            |           699 |               99.9 | False          |                   0 | True                | OK         |
| 20250729 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20250730 | 1min            |           699 |               99.9 | False          |                   0 | False               | OK         |
| 20250731 | 1min            |           699 |               99.9 | False          |                   0 | True                | OK         |
| 20250801 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20250805 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20250806 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20250807 | 1min            |           697 |               99.6 | False          |                   0 | True                | OK         |
| 20250808 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20250811 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20250812 | 1min            |           698 |               99.7 | False          |                   0 | True                | OK         |
| 20250813 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20250814 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20250818 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20250819 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20250820 | 1min            |           695 |               99.3 | False          |                   0 | True                | OK         |
| 20250821 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20250822 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20250825 | 1min            |           703 |              100.4 | False          |                   0 | True                | OK         |
| 20250826 | 1min            |           698 |               99.7 | False          |                   0 | True                | OK         |
| 20250828 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20250829 | 1min            |           703 |              100.4 | False          |                   0 | True                | OK         |
| 20250901 | 1min            |           705 |              100.7 | False          |                   0 | True                | OK         |
| 20250902 | 1min            |           704 |              100.6 | False          |                   0 | True                | OK         |
| 20250903 | 1min            |           704 |              100.6 | False          |                   0 | True                | OK         |
| 20250904 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20250905 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20250908 | 1min            |           688 |               98.3 | False          |                   0 | True                | OK         |
| 20250909 | 1min            |           690 |               98.6 | False          |                   0 | True                | OK         |
| 20250910 | 1min            |           689 |               98.4 | False          |                   0 | True                | OK         |
| 20250911 | 1min            |           689 |               98.4 | False          |                   0 | True                | OK         |
| 20250912 | 1min            |           690 |               98.6 | False          |                   0 | True                | OK         |
| 20250915 | 1min            |           690 |               98.6 | False          |                   0 | True                | OK         |
| 20250916 | 1min            |           694 |               99.1 | False          |                   0 | True                | OK         |
| 20250917 | 1min            |           366 |               52.3 | False          |                   0 | True                | INCOMPLETE |
| 20250918 | 1min            |           692 |               98.9 | False          |                   0 | True                | OK         |
| 20250924 | 1min            |           692 |               98.9 | False          |                   0 | True                | OK         |
| 20250925 | 1min            |           698 |               99.7 | False          |                   0 | True                | OK         |
| 20250926 | 1min            |           698 |               99.7 | False          |                   0 | True                | OK         |
| 20250930 | 1min            |           692 |               98.9 | False          |                   0 | True                | OK         |
| 20251001 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251007 | 1min            |           703 |              100.4 | False          |                   0 | True                | OK         |
| 20251008 | 1min            |           705 |              100.7 | False          |                   0 | True                | OK         |
| 20251009 | 1min            |           704 |              100.6 | False          |                   0 | True                | OK         |
| 20251010 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251013 | 1min            |           703 |              100.4 | False          |                   0 | True                | OK         |
| 20251014 | 1min            |           699 |               99.9 | False          |                   0 | True                | OK         |
| 20251015 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20251016 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20251017 | 1min            |           696 |               99.4 | False          |                   0 | True                | OK         |
| 20251020 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20251023 | 1min            |           698 |               99.7 | False          |                   0 | True                | OK         |
| 20251024 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20251027 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251028 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251030 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251031 | 1min            |           685 |               97.9 | False          |                   0 | True                | OK         |
| 20251103 | 1min            |           703 |              100.4 | False          |                   0 | True                | OK         |
| 20251104 | 1min            |           428 |               61.1 | False          |                   0 | True                | OK         |
| 20251105 | 1min            |           703 |              100.4 | False          |                   0 | True                | OK         |
| 20251106 | 1min            |           704 |              100.6 | False          |                   0 | True                | OK         |
| 20251107 | 1min            |           704 |              100.6 | False          |                   0 | True                | OK         |
| 20251110 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251111 | 1min            |           701 |              100.1 | False          |                   0 | True                | OK         |
| 20251201 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251202 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251203 | 1min            |           700 |              100   | False          |                   0 | True                | OK         |
| 20251204 | 1min            |           702 |              100.3 | False          |                   0 | True                | OK         |
| 20251205 | 1min            |           651 |               93   | False          |                   0 | True                | OK         |
| 20251208 | 1min            |           596 |               85.1 | False          |                   0 | True                | OK         |
| 20251210 | 1min            |            85 |               12.1 | True           |                 100 | True                | INCOMPLETE |
| 20251211 | 1min            |           363 |               51.9 | True           |                 100 | True                | INCOMPLETE |
| 20251212 | 1min            |           363 |               51.9 | True           |                 100 | True                | INCOMPLETE |
| 20251215 | 1min            |           361 |               51.6 | True           |                 100 | True                | INCOMPLETE |
| 20251216 | 1min            |           359 |               51.3 | True           |                 100 | True                | INCOMPLETE |
| 20251217 | 1min            |           609 |               87   | True           |                 100 | True                | OK         |
| 20251231 | 1min            |           663 |               94.7 | True           |                 100 | True                | OK         |
| 20260106 | 1min            |           695 |               99.3 | True           |                 100 | True                | OK         |
| 20260107 | 1min            |           699 |               99.9 | True           |                 100 | True                | OK         |
| 20260108 | 1min            |           700 |              100   | True           |                 100 | True                | OK         |
| 20260112 | 1min            |           699 |               99.9 | True           |                 100 | True                | OK         |
| 20260113 | 1min            |           698 |               99.7 | True           |                 100 | True                | OK         |
| 20260114 | early_12sec     |          1004 |              143.4 | True           |                 100 | True                | OK         |
| 20260119 | early_12sec     |           978 |              139.7 | True           |                 100 | True                | OK         |
| 20260120 | early_12sec     |           784 |              112   | True           |                 100 | True                | OK         |
| 20260121 | early_12sec     |           810 |              115.7 | True           |                 100 | True                | OK         |
| 20260122 | 12sec           |          1701 |               90.7 | True           |                 100 | True                | OK         |
| 20260123 | 12sec           |          1681 |               89.7 | True           |                 100 | True                | OK         |
| 20260127 | 12sec           |          1683 |               89.8 | True           |                 100 | True                | OK         |
| 20260128 | 12sec           |          1672 |               89.2 | True           |                 100 | True                | OK         |
| 20260129 | 12sec           |          1674 |               89.3 | True           |                 100 | True                | OK         |
| 20260130 | 12sec           |          1609 |               85.8 | True           |                 100 | True                | OK         |
| 20260201 | 12sec           |          1674 |               89.3 | True           |                 100 | False               | OK         |
| 20260203 | 12sec           |          1663 |               88.7 | True           |                 100 | True                | OK         |
| 20260204 | 12sec           |          1678 |               89.5 | True           |                 100 | True                | OK         |
| 20260205 | 12sec           |          1676 |               89.4 | True           |                 100 | True                | OK         |
| 20260206 | 12sec           |          1676 |               89.4 | True           |                 100 | True                | OK         |
| 20260209 | 12sec           |          1680 |               89.6 | True           |                 100 | True                | OK         |
| 20260210 | 12sec           |          1652 |               88.1 | True           |                 100 | True                | OK         |
| 20260211 | 12sec           |          1657 |               88.4 | True           |                 100 | True                | OK         |
| 20260212 | 12sec           |          1662 |               88.6 | True           |                 100 | True                | OK         |
| 20260213 | 12sec           |          1651 |               88.1 | True           |                 100 | True                | OK         |
| 20260216 | 12sec           |          1324 |               70.6 | True           |                 100 | True                | INCOMPLETE |
| 20260217 | 12sec           |          1658 |               88.4 | True           |                 100 | False               | OK         |
| 20260218 | 12sec           |          1659 |               88.5 | True           |                 100 | True                | OK         |
| 20260219 | 12sec           |          1656 |               88.3 | True           |                 100 | True                | OK         |
| 20260220 | 12sec           |          1660 |               88.5 | True           |                 100 | True                | OK         |
| 20260223 | 12sec           |          1655 |               88.3 | True           |                 100 | True                | OK         |
| 20260224 | 12sec           |          1667 |               88.9 | True           |                 100 | True                | OK         |
| 20260225 | 12sec           |          1659 |               88.5 | True           |                 100 | True                | OK         |
| 20260226 | 12sec           |          1662 |               88.6 | True           |                 100 | True                | OK         |
| 20260227 | 12sec           |          1652 |               88.1 | True           |                 100 | True                | OK         |
| 20260302 | 12sec           |          1662 |               88.6 | True           |                 100 | True                | OK         |
| 20260304 | 12sec           |          1649 |               87.9 | True           |                 100 | True                | OK         |
| 20260306 | 12sec           |          1650 |               88   | True           |                 100 | True                | OK         |
| 20260309 | 12sec           |          1647 |               87.8 | True           |                 100 | True                | OK         |
| 20260310 | 12sec           |          1656 |               88.3 | True           |                 100 | True                | OK         |
| 20260311 | 12sec           |          1647 |               87.8 | True           |                 100 | True                | OK         |
| 20260312 | 12sec           |          1644 |               87.7 | True           |                 100 | True                | OK         |
| 20260313 | 12sec           |          1650 |               88   | True           |                 100 | True                | OK         |
| 20260316 | 12sec           |          1649 |               87.9 | True           |                 100 | True                | OK         |
| 20260317 | 12sec           |          1640 |               87.5 | True           |                 100 | True                | OK         |
| 20260319 | 12sec           |          1632 |               87   | True           |                 100 | True                | OK         |
| 20260320 | 12sec           |          1653 |               88.2 | True           |                 100 | True                | OK         |
| 20260323 | 12sec           |          1657 |               88.4 | True           |                 100 | True                | OK         |
| 20260324 | 12sec           |          1686 |               89.9 | True           |                 100 | True                | OK         |
| 20260325 | 12sec           |          1648 |               87.9 | True           |                 100 | True                | OK         |
| 20260327 | 12sec           |          1630 |               86.9 | True           |                 100 | True                | OK         |
| 20260402 | 12sec           |          1644 |               87.7 | True           |                 100 | True                | OK         |
| 20260406 | 12sec           |          1646 |               87.8 | True           |                 100 | True                | OK         |
| 20260407 | 12sec           |          1649 |               87.9 | True           |                 100 | True                | OK         |
| 20260408 | 12sec           |          1656 |               88.3 | True           |                 100 | True                | OK         |
| 20260409 | 12sec           |          1656 |               88.3 | True           |                 100 | True                | OK         |
| 20260410 | 12sec           |          1656 |               88.3 | True           |                 100 | True                | OK         |
| 20260413 | 12sec           |          1789 |               95.4 | True           |                 100 | True                | OK         |
| 20260415 | 12sec           |          1790 |               95.5 | True           |                 100 | True                | OK         |
| 20260416 | 12sec           |          1788 |               95.4 | True           |                 100 | True                | OK         |

---

# VWAP Proxy Validation

Formula: `vwap_proxy = cumsum(last_price × Δvolume) / cumsum(Δvolume)`

where Δvolume = volume.diff() if cumulative, else volume directly.

## Results across 20 files with average_price

|     date |   n_compared |    mae |   median_abs_err |   mean_rel_err_pct |   corr | vol_cumulative   |
|---------:|-------------:|-------:|-----------------:|-------------------:|-------:|:-----------------|
| 20251210 |         3568 | 0.6127 |           0.3742 |               0.5  | 1      | True             |
| 20251211 |        15246 | 1.5311 |           0.1513 |               0.92 | 0.9991 | True             |
| 20251212 |        15246 | 0.4268 |           0.0583 |               0.25 | 0.9999 | True             |
| 20251215 |        15162 | 0.753  |           0.1575 |               0.69 | 0.9998 | True             |
| 20251216 |        15076 | 0.4035 |           0.1158 |               0.66 | 1      | True             |
| 20251217 |        25578 | 0.7829 |           0.1704 |               0.44 | 0.9998 | True             |
| 20251231 |        27846 | 0.9712 |           0.046  |               0.44 | 0.9995 | True             |
| 20260106 |        29190 | 0.5152 |           0.0349 |               0.7  | 0.9999 | True             |
| 20260107 |        29358 | 0.2815 |           0.0421 |               0.15 | 1      | True             |
| 20260108 |        29400 | 1.3735 |           0.038  |               1.28 | 0.9994 | True             |
| 20260112 |        29358 | 3.9189 |           0.1752 |               1.45 | 0.9949 | True             |
| 20260113 |        29316 | 1.0971 |           0.0804 |               0.97 | 0.9995 | True             |
| 20260114 |        38152 | 3.0117 |           1.4336 |               2.04 | 0.9993 | True             |
| 20260119 |        37163 | 3.2014 |           1.7846 |               2.97 | 0.9994 | True             |
| 20260120 |        29792 | 3.8143 |           0.3989 |               4.16 | 0.9971 | True             |
| 20260121 |        30780 | 4.0952 |           2.1481 |               2.58 | 0.9983 | True             |
| 20260122 |        64638 | 2.3742 |           0.1432 |               0.93 | 0.9983 | True             |
| 20260123 |        63878 | 1.8024 |           0.0768 |               1.08 | 0.9985 | True             |
| 20260127 |        63953 | 1.8457 |           0.0791 |               0.83 | 0.9989 | True             |
| 20260128 |        63535 | 0.898  |           0.0566 |               0.26 | 0.9995 | True             |

## Aggregate statistics

| Metric | Value |
|---|---|
| Mean MAE (pts) | 1.6855 |
| Median MAE (pts) | 1.2353 |
| Mean relative error % | 1.17% |
| Mean correlation (proxy vs actual) | 0.9991 |
| Volume col is cumulative | True |

**Proxy verdict: GOOD**
→ Safe to use proxy VWAP for pre-cutoff files where average_price is missing.