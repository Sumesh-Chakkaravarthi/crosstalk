# ADR 0001: Cross-Fitted AIPW Over TMLE as Primary Doubly Robust Estimator

- **Status:** Accepted (2026-12-28)
- **Context:** Crosstalk estimates policy-level contrasts (`g_on` vs `g_off`) for both pointwise metrics (PPV, Brier, calibration intercept) and pairwise AUROC (a second-order U-statistic).
- **Decision:** Adopt cross-fitted **AIPW** (with Hájek-IPW pairwise U-statistic and AIPW-augmented pairwise U-statistic) paired with **patient-level bootstrap** (primary) and **Hájek influence-function variance** (extension).
- **Consequences:** Transparent closed-form pseudo-outcomes, straightforward compatibility with plug-in ML nuisance models (`LogisticRegression`, `HistGradientBoosting`, optional `TabICL v2` trial), and trivial bootstrapping. Longitudinal LTMLE remains a documented extension for emulated MIMIC trajectories.
