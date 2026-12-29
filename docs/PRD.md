# Crosstalk — Product Requirements Document (PRD)

> **Intended-use statement & disclaimer:** *Crosstalk is open-source research software. It is **not** a medical device and is **not** intended for clinical use, patient diagnosis, triage, or autonomous treatment decisions.*

## 1. One-sentence statement
Crosstalk is open-source research software that estimates, with uncertainty, how one clinical AI model's alerts change the measured and true performance of the other models running on the same patients, so researchers and hospital monitoring teams know when a model's drop in accuracy is real and when it was caused by another model.

## 2. Problem & Context (Verified through December 2026)
- **Scale of concurrent deployment:** In the 2023 AHA survey analyzed by Nong et al. (*Health Affairs* 44(1):90–98, Jan 2025; `n = 2,425` hospitals), **65%** (`n = 1,696`) reported using AI or predictive models integrated into their EHR. Among model users, **61%** (`n = 1,009`) evaluated models for accuracy on local data and **44%** (`n = 711`) evaluated them for bias; **92%** predicted inpatient health trajectories and **79%** obtained models from their EHR vendor.
- **Regulatory landscape:**
  - FDA's AI-Enabled Medical Device List held **1,614** verified devices as of its Sept 4, 2026 update (decisions through June 29, 2026).
  - FDA opened docket **FDA-2025-N-4203** (*Measuring and Evaluating AI-Enabled Medical Device Performance in the Real World*; Request for Public Comment, Sept 30 – Dec 1, 2025) — an RFI, not guidance or rule.
  - Joint Commission and CHAI issued non-binding responsible-use guidance (Sept 17, 2025) and the Joint Commission launched voluntary **RUAIH** certification (June 2, 2026).
  - ONC's **HTI-5** final rule (`91 FR 67916`, published Oct 28, 2026; effective **Dec 28, 2026**) removed predictive-DSI source-attribute ("model card") and risk-management certification criteria (deleting `45 CFR 170.315(b)(11)(iv)–(vi)`). Local hospital-run evaluation therefore carries more of the monitoring burden.
- **Prior-work gap (defensible framing):**
  - *To our knowledge, and based on a search of arXiv, PubMed, medRxiv, and GitHub through December 2026, existing work either simulates multi-model interference (Vaid et al., Ann Intern Med 2023) or corrects monitoring for a single model's feedback loop (Kim, Corbin, Grolleau, Baiocchi, Chen, J Biomed Inform 2025;168:104854). Crosstalk targets the gap between them: estimating pairwise interactions between deployed models, with uncertainty, and validating the estimator against both a ground-truth simulator and randomized trial data.*
  - Note: Vaid et al.'s "1% to 28%" figure is **simulated effective accuracy** in scenario 3, never an observed hospital measurement. Kim et al.'s `0.72 → 0.52` drop (and recovery to `0.67` via Adherence-Weighted / Sampling-Weighted retraining) is from their simulation study.

## 3. Target Users
1. **Clinical AI researchers & MLHC 2027 reviewers** needing a reproducible, oracle-verified multi-model interaction benchmark in MEDS/ACES format.
2. **Hospital AI governance & quality teams** evaluating whether a drop in Model B's AUROC reflects real drift or Model A's alerts (exportable alongside Epic Seismometer v0.6.0).
3. **Medical device developers** documenting evidence under a Predetermined Change Control Plan (PCCP) before retraining.
4. **Pragmatic trial sponsors** assessing contamination from co-deployed EHR alerts.

## 4. Core Requirements & Acceptance Criteria
| ID | Requirement | Acceptance Criterion |
|----|-------------|----------------------|
| R1 | Oracle-exact multi-channel simulator emitting MEDS Parquet + CRN ground truth | With `p_adherence = 0`, true `Δ_app = Δ_true = 0`, and 95% CI covers 0 in `≥ 93%` of 200 seeds. |
| R2 | Cross-fitted AIPW doubly robust estimator + pairwise AUROC U-statistic + bootstrap & IF CIs | Coverage of oracle `Δ` falls in `[0.90, 0.97]` across scenario grids; positivity violations flagged explicitly. |
| R3 | Positivity fallback (Regression Discontinuity at `τ_A`) | Local-linear triangular-kernel RD recovers jump at `τ_A` within tolerance when deterministic threshold breaks overlap. |
| R4 | Retraining gate with always-valid e-process option | Under `false_drift_gate_trap` (drop solely from A), gate **MUST NOT** fire. Under `true_drift_plus_interaction`, gate **MUST** fire. E-process reduces repeated-look false alarms vs fixed-sample testing. |
| R5 | Pre-registered ELAIA-1/2 validation harness | Enforces pre-randomization-only variables, computes AUROC/calibration slope/intercept/PPV by arm + hospital stratification + MDE/TOST fallback. Synthetic dry-run strictly isolated from real-data results. |
| R6 | Standards interoperability | Epic Seismometer v0.6.0 export (`predictions.parquet`, `events.parquet`, `usage_config.yml`) + CDS Hooks v2.0.1 feedback API logging accepted/overridden + ignored-card missingness. |
| R7 | Reproducible engineering & governance | `ruff`, strict `mypy`, `pytest`, `make reproduce`, CycloneDX SBOM, STRIDE threat model, TRIPOD+AI model cards, PROBAST+AI self-assessment, 6 ADRs. |
| R8 | Interactive 3D Causal Observatory | 60 FPS offline-capable Three.js WebGL2 interface visualizing all 5 channels, counterfactual twin trajectories, coverage manifold, retraining aperture, Shapley prism, MDE landscape, and live CDS Hooks feedback. |

## 5. Explicit Non-Goals (v0.1 Scope Control)
- Not a medical device, clinical decision support alert emitter, or FDA submission package.
- No LLM agent wrappers ("interaction investigator"), EHR world models, or time-series foundation models (deferred per architecture review).
- No non-commercial TabPFN `>= 2.5` weights or outputs.
- No credentialed data (MIMIC-IV, eICU) bundled in repo, Docker images, or web assets.
- No invented dollar ROI numbers (formula structure only: `(false triggers avoided × site cost per revalidation) + (earlier true-degradation detection × harm averted)`).
