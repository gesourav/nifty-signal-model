# Data Coverage — 2026 (Jan 1 – Apr 30)

## Summary

| Metric | Count |
|---|---|
| NSE trading days (Jan 1 – Apr 30) | 79 |
| Days captured | 68 |
| Days missing | 11 |
| Coverage | 86% |

---

## NSE Holidays (excluded from trading day count)

| Date | Day | Holiday |
|---|---|---|
| Jan 15 | Thursday | Municipal Corporation Election (Maharashtra) |
| Jan 26 | Monday | Republic Day |
| Mar 03 | Tuesday | Holi |
| Mar 26 | Thursday | Shri Ram Navami |
| Mar 31 | Tuesday | Shri Mahavir Jayanti |
| Apr 03 | Friday | Good Friday |
| Apr 14 | Tuesday | Dr. Baba Saheb Ambedkar Jayanti |

---

## Missing Trading Days

| Date | Day | Note |
|---|---|---|
| 2026-01-01 | Thursday | ETL likely not running at start of year |
| 2026-01-02 | Friday | ETL likely not running at start of year |
| 2026-01-05 | Monday | ETL likely not running at start of year |
| 2026-01-09 | Friday | ETL failure |
| 2026-01-16 | Friday | ETL failure (day after Jan 15 holiday) |
| 2026-02-02 | Monday | ETL failure |
| 2026-03-05 | Thursday | ETL failure (day after Mar 3 Holi holiday) |
| 2026-03-18 | Wednesday | ETL failure |
| 2026-03-30 | Monday | ETL failure (day before Mar 31 holiday) |
| 2026-04-01 | Wednesday | ETL failure (day after Mar 31 holiday) |
| 2026-04-27 | Monday | ETL failure |

---

## Monthly Breakdown

### January 2026
| Week | Mon | Tue | Wed | Thu | Fri |
|---|---|---|---|---|---|
| Jan 1–2 | — | — | — | ❌ Jan 1 | ❌ Jan 2 |
| Jan 5–9 | ❌ Jan 5 | ✓ Jan 6 | ✓ Jan 7 | ✓ Jan 8 | ❌ Jan 9 |
| Jan 12–16 | ✓ Jan 12 | ✓ Jan 13 | ✓ Jan 14 | 🔴 Jan 15 (holiday) | ❌ Jan 16 |
| Jan 19–23 | ✓ Jan 19 | ✓ Jan 20 | ✓ Jan 21 | ✓ Jan 22 | ✓ Jan 23 |
| Jan 26–30 | 🔴 Jan 26 (holiday) | ✓ Jan 27 | ✓ Jan 28 | ✓ Jan 29 | ✓ Jan 30 |

**January: 15 trading days, 11 captured, 4 missing** (Jan 1,2,5 = ETL not started; Jan 9,16 = ETL failures)

---

### February 2026
| Week | Mon | Tue | Wed | Thu | Fri |
|---|---|---|---|---|---|
| Feb 2–6 | ❌ Feb 2 | ✓ Feb 3 | ✓ Feb 4 | ✓ Feb 5 | ✓ Feb 6 |
| Feb 9–13 | ✓ Feb 9 | ✓ Feb 10 | ✓ Feb 11 | ✓ Feb 12 | ✓ Feb 13 |
| Feb 16–20 | ✓ Feb 16 | ✓ Feb 17 | ✓ Feb 18 | ✓ Feb 19 | ✓ Feb 20 |
| Feb 23–27 | ✓ Feb 23 | ✓ Feb 24 | ✓ Feb 25 | ✓ Feb 26 | ✓ Feb 27 |

**February: 19 trading days, 18 captured, 1 missing** (Feb 2 = ETL failure)

---

### March 2026
| Week | Mon | Tue | Wed | Thu | Fri |
|---|---|---|---|---|---|
| Mar 2–6 | ✓ Mar 2 | 🔴 Mar 3 (Holi) | ✓ Mar 4 | ❌ Mar 5 | ✓ Mar 6 |
| Mar 9–13 | ✓ Mar 9 | ✓ Mar 10 | ✓ Mar 11 | ✓ Mar 12 | ✓ Mar 13 |
| Mar 16–20 | ✓ Mar 16 | ✓ Mar 17 | ❌ Mar 18 | ✓ Mar 19 | ✓ Mar 20 |
| Mar 23–27 | ✓ Mar 23 | ✓ Mar 24 | ✓ Mar 25 | 🔴 Mar 26 (Ram Navami) | ✓ Mar 27 |
| Mar 30–31 | ❌ Mar 30 | 🔴 Mar 31 (Mahavir Jayanti) | — | — | — |

**March: 19 trading days, 17 captured, 2 missing** (Mar 5, Mar 18, Mar 30 = ETL failures)

---

### April 2026
| Week | Mon | Tue | Wed | Thu | Fri |
|---|---|---|---|---|---|
| Mar 30–Apr 3 | — | — | ❌ Apr 1 | ✓ Apr 2 | 🔴 Apr 3 (Good Friday) |
| Apr 6–10 | ✓ Apr 6 | ✓ Apr 7 | ✓ Apr 8 | ✓ Apr 9 | ✓ Apr 10 |
| Apr 13–17 | ✓ Apr 13 | 🔴 Apr 14 (Ambedkar Jayanti) | ✓ Apr 15 | ✓ Apr 16 | ✓ Apr 17 |
| Apr 20–24 | ✓ Apr 20 | ✓ Apr 21 | ✓ Apr 22 | ✓ Apr 23 | ✓ Apr 24 |
| Apr 27–30 | ❌ Apr 27 | ✓ Apr 28 | ✓ Apr 29 | ✓ Apr 30 | — |

**April: 18 trading days, 16 captured, 2 missing** (Apr 1, Apr 27 = ETL failures)

---

## Pattern in Missing Days

- **Jan 1–5**: ETL pipeline likely not running at year start — expected
- **Around holidays**: 4 of the 11 missing days fall the day before or after a public holiday (Jan 16 after Jan 15, Mar 5 after Mar 3 Holi, Mar 30 before Mar 31, Apr 1 after Mar 31) — possible ETL scheduling issue around holidays
- **No obvious pattern** for Jan 9, Feb 2, Mar 18, Apr 27 — random ETL failures
