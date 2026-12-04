# Phase 5 End-to-End Sensitivity Report (BENCHMARK CSV (Clean vs Perturbed 10% Skills / ±0.2 yrs))

- **Evaluated Pairs:** 125
- **Unique JDs:** 5

| Metric | Value | Exit Gate Target | Status |
|---|---:|---|---|
| Mean Spearman Rank Correlation (rho) | 0.9518 | >= 0.95 | PASS (>= 0.95) |
| Score MAE (0-100 scale) | 1.2663 | < 5.0 | PASS (< 5.0) |
| Label Agreement Rate | 92.80% | - | - |

## Top 5 Pairs with Largest Score Drift (Error Analysis)

| JD ID | CV ID | Clean Score | Noisy Score | |Delta| | Dropped Skills | Exp Delta (yrs) |
|---|---|---:|---:|---:|---|---:|
| jd_9218a47d35 | cv_88f44eaf36 | 63.93 | 41.63 | 22.30 | Communication | +0.20 |
| jd_9218a47d35 | cv_b4d7bc6811 | 57.10 | 42.58 | 14.52 | Communication | -0.20 |
| jd_0669f875fa | cv_78139eefb6 | 51.61 | 40.76 | 10.85 | Tableau | +0.20 |
| jd_9218a47d35 | cv_97d7694bbd | 51.61 | 62.16 | 10.55 | PHP | +0.20 |
| jd_b40661434f | cv_09e2670bd4 | 52.86 | 44.33 | 8.53 | Communication, Git | +0.20 |
