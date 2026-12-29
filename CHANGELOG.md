# Changelog

All notable changes to Crosstalk (`crosstalk-causal`) are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-28

### Added
- Oracle-exact longitudinal multi-channel causal simulator emitting MEDS-compatible Parquet tables (`subject_id`, `time`, `code`, `numeric_value`, `text_value`) and Common Random Numbers (CRN) ground truth for all five model-to-model interaction channels.
- Typed Pydantic v2 schemas (`InteractionResult`, `OracleContrast`, `RetrainingGateDecision`, `CDSHooksFeedbackPayload`, `ELAIAResult`, `AuditMemo`) ensuring every reported number traces to a computed artifact.
- Estimators: Naive single-model monitor, Hájek-IPW pairwise U-statistic, cross-fitted AIPW doubly robust estimator (pointwise metrics + augmented pairwise AUROC U-statistic), patient-level paired bootstrap CIs, Hájek influence-function variance extension, triangular-kernel Regression Discontinuity (RD) positivity fallback, Power/MDE + TOST equivalence analysis, betting supermartingale e-process always-valid monitoring gate, and exact 2^K Shapley upstream attribution.
- Pre-registered ELAIA-1 / ELAIA-2 validation harness (`src/crosstalk/elaia/`) with strict pre-randomization variable guardrails, hospital-stratified secondary analysis, RCT-vs-observational estimator check, Dryad fetcher script, and clearly flagged synthetic dry-run mode (never represented as real patient data).
- Interoperability: Epic Seismometer v0.6.0-compatible exporter (`predictions.parquet`, `events.parquet`, `usage_config.yml`) with side-by-side comparison, plus HL7 CDS Hooks v2.0.1 feedback contract endpoint (`POST /cds-services/{service_id}/feedback`) with ignored-card missingness tracking.
- ACES 0.8.1 task YAML specifications (`configs/aces/`), retraining gate policy YAML (`configs/policies/`), and versioned simulation scenario grids (`configs/scenarios/`).
- Medtech-grade governance docs: PRD, Architecture, formal Estimand, 5-channel Taxonomy (building on Ding et al. 2026 & Vaid et al. 2023), ELAIA pre-registration, 6 ADRs, TRIPOD+AI model cards, PROBAST+AI self-assessment, regulatory mapping (IEC 62304 / ISO 14971 / FDA PCCP), STRIDE threat model, and CycloneDX SBOM generator.
- Interactive offline-capable 3D WebGL2 Causal Observatory (`web/`) powered by vendored Three.js r170, custom GLSL shaders, 7 synchronized camera acts, live parameter recomputation via FastAPI (with client fallback), Director Tour mode, and live CDS Hooks feedback packet animation.
