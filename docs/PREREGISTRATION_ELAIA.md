# Pre-Registration: ELAIA-1 & ELAIA-2 Multi-Model Interaction Validation

> **Status:** `FROZEN_PLAN_PENDING_REAL_DRYAD_DATA`
> **SHA-256 Lock (update via `git rev-parse HEAD` prior to running on real Dryad CSVs):** recorded automatically in `artifacts/elaia/real_analysis_manifest.json` on first real run.
> **Governance:** No real patient data are committed to this repository. Synthetic dry-run outputs are explicitly tagged `is_synthetic: true` and MUST NEVER be reported as trial findings.

## 1. Datasets
- **ELAIA-1** (`doi:10.5061/dryad.4f4qrfj95`, NCT02753751; Zenodo mirror CC0 1.0): double-blind multicentre parallel RCT, `n = 6,030` adults with KDIGO-defined AKI across 6 hospitals (EHR pop-up AKI alert + order set vs usual care). Published primary composite (14-day AKI progression, dialysis, or death): 653 (21.4%) alert vs 622 (20.9%) usual care. Published heterogeneity: elevated mortality in alert arm at certain non-teaching centers (15.6% vs 8.6%, p = 0.003).
- **ELAIA-2** (`doi:10.5061/dryad.kh189327p`, NCT02771977): pragmatic open-label RCT, `n = 5,060` adults (medication-targeted AKI alerts vs usual care). Published process outcome: medication discontinued within 24h in 61.1% alert vs 55.9% usual care. **License note:** Verify license directly on Dryad page before redistributing any derived files.

## 2. Design
- **Model A (upstream alert):** Randomized AKI alert assignment (`alert_arm ∈ {0, 1}`).
- **Model B (downstream prediction model):** 14-day inpatient mortality risk model built **strictly from pre-randomization covariates** (demographics, hospital site, baseline creatinine, creatinine/BUN/vitals at randomization, ICU status, CHF, diabetes, hypertension, malignancy, modified SOFA / Elixhauser where available in verified data dictionary).
- **Strict leakage guardrail:** Code explicitly rejects post-randomization or ambiguous-timing variables (cumulative alert counts, AKI duration, post-alert labs/fluids/medications, discharge status, `time_to_*` outcome columns as features).

## 3. Splits & Cross-Trial Replication
1. **Primary (ELAIA-1 internal):** 50/50 stratified split of usual-care arm to train Model B; evaluate frozen Model B on held-out usual-care patients vs alert-arm patients.
2. **Replication (Cross-trial):** Train Model B on ELAIA-2 usual-care arm (using harmonized pre-randomization intersection) and apply to ELAIA-1 (and vice versa if column harmonization passes).

## 4. Pre-Specified Estimands & Analysis
- **Primary estimand:** `Δ_app(AUROC) = AUROC(S_B | alert=1) - AUROC(S_B | alert=0)` with `B = 1,000` patient-level stratified bootstrap 95% CIs.
- **Secondary estimands:** `Δ_app(calibration_slope)`, `Δ_app(calibration_intercept)`, `Δ_app(PPV @ 90% spec)`, `Δ_app(Brier)`.
- **Pre-specified secondary subgroup:** Hospital-site stratification (teaching vs non-teaching heterogeneity noted in primary ELAIA-1 publication).
- **Methods validation check:** Apply Crosstalk's observational AIPW estimator while **ignoring randomization** and test whether its 95% CI recovers the randomized benchmark contrast.

## 5. Pre-Specified Go/No-Go & Fallback Rule
- If the 95% CI half-width on `Δ_app(AUROC)` exceeds `±0.05` (or effect is statistically indistinguishable from 0), switch primary reporting to **Minimum Detectable Effect (MDE) and TOST equivalence framing**: *"With `n = 6,030` and observed mortality prevalence, interactions smaller than `X` AUROC points cannot be excluded."*
- Note known limits: ELAIA alerts are rule-based KDIGO alerts (not ML models); files are single-row-per-patient (no hourly trajectories); primary trial outcome differences were small.
