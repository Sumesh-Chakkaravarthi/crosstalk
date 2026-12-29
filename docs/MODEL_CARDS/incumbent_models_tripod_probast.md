# Incumbent Model Cards (TRIPOD+AI Aligned) & PROBAST+AI Self-Assessment

> **Scope:** Documents the three **synthetic incumbent models** trained inside Crosstalk's open simulation benchmark. These models are **NOT** clinically validated and MUST NOT be used on real patients.

## Model Card Summary (TRIPOD+AI Key Items)
| Item | Model A (`aki_alert`) | Model B (`mortality_14d`) | Model C (`sepsis_escalation_48h`) |
|------|----------------------|---------------------------|-----------------------------------|
| **Intended Role** | Upstream binary alert (`G_A = 1{S_A > τ_A}`) simulating KDIGO-style AKI decision support | Downstream evaluated target model (`M(S_B, Y)`) | Second concurrent upstream alert for multi-model Shapley attribution |
| **Algorithm** | Regularized Logistic Regression / `HistGradientBoostingClassifier` (configurable) | Regularized Logistic Regression / `HistGradientBoostingClassifier` (configurable) | Regularized Logistic Regression / `HistGradientBoostingClassifier` |
| **Training Data** | Independent pre-deployment baseline cohort (`g_off, no-treat` world; zero test leakage) | Independent pre-deployment baseline cohort (`g_off, no-treat` world) | Independent pre-deployment baseline cohort (`g_off, no-treat` world) |
| **Input Features** | Age, baseline creatinine, current creatinine, BUN, MAP, lactate, comorbidity index, ICU flag | Same baseline/windowed features (+ optional `S_A` under score-chaining stress scenario, + optional note feature under doc-drift) | Same baseline/windowed features |
| **Target Outcome** | `aki_14d` binary event | `death_14d` binary event (untreated native target) | `sepsis_esc_48h` binary event |
| **Calibration / Threshold** | Default `τ_A = 0.50` (varied across scenario grids) | Default `τ_B = 0.42` (PPV@`τ_B` & calibration tracked) | Default `τ_C = 0.55` |
| **Out-of-Scope Uses** | Clinical care, hospital procurement decisions, diagnostic claims | Clinical triage, mortality prognostication on real patients | Real-world sepsis alert deployment |

## PROBAST+AI Self-Assessment (Synthetic Benchmark Incumbents)
| Domain | Risk of Bias | Rationale |
|--------|-------------|-----------|
| **Participants** | Low (in-silico) / N/A (clinical) | Synthetic generator uses fixed versioned seeds & independent baseline training split; *cannot* represent real hospital heterogeneity. |
| **Predictors** | Low | Pre-alert features strictly precede outcome and treatment timestamp (`t = 0` or window start); ELAIA harness programmatically rejects post-randomization columns. |
| **Outcome** | Low (oracle) | Exact CRN counterfactual outcomes generated without measurement noise or censoring bias; real-world censoring (e.g., ELAIA `time_to_*`) flagged separately. |
| **Analysis** | Low–Moderate | Cross-fitted nuisance models (`K=5`), bootstrap + IF uncertainty, explicit positivity warnings. Residual risk: deterministic threshold scenarios break overlap (handled by RD diagnostic); rare outcomes widen/undercover AUROC CIs. |
