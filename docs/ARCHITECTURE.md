# Crosstalk Architecture

```mermaid
flowchart LR
    subgraph Data["Data & Simulation Layer"]
        SIM["Multi-Channel Causal Simulator\n(CRN Oracle + 5 Channels)"]
        MEDS["MEDS-Compatible Parquet\n(subject_id, time, code, value)"]
        ACES["ACES 0.8.1 Task YAML\n(aki_14d, mort_14d, sepsis_48h)"]
        ELAIA["ELAIA-1/2 Dryad Harness\n(Pre-registered, Pre-rand Only)"]
    end

    subgraph Models["Incumbent Model Zoo"]
        MA["Model A: AKI Alert\n(GBDT / Logistic)"]
        MB["Model B: 14-Day Mortality\n(GBDT / Logistic)"]
        MC["Model C: Sepsis Escalation\n(GBDT / Logistic)"]
    end

    subgraph Est["Causal Inference & Monitoring Core"]
        NAIVE["Naive Monitor\n(Single-Model Baseline)"]
        IPW["Hajek-IPW Pairwise\nU-Statistic"]
        AIPW["Cross-Fitted AIPW\n(Pointwise + Pairwise U-Stat)"]
        RD["Local-Linear RD\n(Positivity Fallback)"]
        EPROC["Always-Valid E-Process\n& Retraining Gate"]
        SHAP["Exact 2^K Shapley\nUpstream Attribution"]
        MDE["Power / MDE & TOST\nEquivalence Module"]
    end

    subgraph Interop["Standards & Serving Layer"]
        SEIS["Epic Seismometer v0.6.0\nExport (Parquet + YAML)"]
        CDS["CDS Hooks v2.0.1\nFeedback API (FastAPI + OTel)"]
        MEMO["Template Audit Memo\n(100% Result-Traced)"]
        API["REST API + Live Recompute\n+ SHA-256 Provenance"]
    end

    subgraph UI["Visualization & Artifacts"]
        WEB["3D Causal Observatory\n(Three.js r170 + GLSL, Offline)"]
        FIG["Publication Figures\n(SVG/PNG via make reproduce)"]
        SBOM["CycloneDX SBOM\n& Run Registry"]
    end

    SIM --> MEDS
    ACES -.-> MEDS
    MEDS --> MA & MB & MC
    MA & MB & MC --> NAIVE & IPW & AIPW & RD & SHAP & MDE
    ELAIA --> AIPW & MDE
    AIPW --> EPROC
    EPROC & AIPW & NAIVE --> SEIS & MEMO & API
    CDS --> API
    API --> WEB
    API --> FIG
    API --> SBOM
```

## Module Responsibilities
- `src/crosstalk/schemas.py` — Typed Pydantic v2 contracts (`InteractionResult`, `OracleContrast`, `OverlapDiagnostics`, `RDResult`, `ShapleyAttribution`, `RetrainingGateDecision`, `MDEResult`, `CDSHooksFeedbackRequest`, `ELAIAResult`, `AuditMemo`).
- `src/crosstalk/sim/` — Longitudinal multi-channel simulator (`simulator.py`), scenario loader (`scenarios.py`), and MEDS Parquet emitter (`meds.py`). Generates both `g_on` and `g_off` (and `no-treat` untreated reference) under Common Random Numbers (CRN) so oracle contrasts have minimal Monte Carlo variance.
- `src/crosstalk/models/` — Incumbent predictors (`incumbents.py`) using scikit-learn Histogram GBDT / Logistic / optional XGBoost trained strictly on pre-deployment baseline cohorts.
- `src/crosstalk/estimators/` —
  - `metrics.py`: AUROC, calibration slope/intercept, Brier score, PPV at threshold.
  - `aipw.py`: Naive, Hájek-IPW pairwise U-statistic, cross-fitted AIPW doubly robust pointwise + augmented pairwise AUROC estimator, patient-level paired bootstrap CIs, Hájek influence-function CIs, and positivity/ESS diagnostics.
  - `rd.py`: Local-linear triangular-kernel Regression Discontinuity diagnostic at threshold `τ_A`, McCrary-style density continuity check, and baseline covariate balance check.
  - `power.py`: Analytical + bootstrap Minimum Detectable Effect (MDE), power curves, and TOST equivalence testing.
  - `gate.py`: Versioned policy-driven retraining gate + betting predictable plug-in supermartingale e-process vs fixed-sample repeated-look simulator.
  - `shapley.py`: Exact `2^K` coalition Shapley attribution over upstream models (`A`, `C`) decomposing `Δ_app` and `Δ_true`.
- `src/crosstalk/elaia/` — Frozen pre-registered ELAIA-1/2 runner (`analysis.py`) with strict post-randomization column rejection, hospital-stratified analysis, RCT-vs-observational estimator check, and explicitly flagged synthetic dry-run generator (`synthetic_dry_run.py`).
- `src/crosstalk/interop/` — Epic Seismometer v0.6.0 exporter (`seismometer.py`) and HL7 CDS Hooks v2.0.1 feedback handler (`cds_hooks.py`) with ignored-card missingness tracking.
- `src/crosstalk/reports/` — Template-based deterministic audit memo renderer (`memo.py`) verifying every numeric token traces to a computed `InteractionResult`.
- `src/crosstalk/api/` — FastAPI app (`app.py`) serving REST endpoints, live simulation recomputation, CDS Hooks feedback ingestion, OpenTelemetry span instrumentation (no-op safe when no collector attached), and the static 3D Causal Observatory (`web/`).
