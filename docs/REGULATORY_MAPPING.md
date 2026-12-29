# Regulatory & Standards Mapping (Research Software Context)

> **Disclaimer:** *Crosstalk is research software, NOT a medical device, NOT cleared/approved by FDA, and NOT certified under ISO 13485, IEC 62304, or ISO/IEC 42001. Do not use Crosstalk outputs for patient-level clinical decisions.*

Note: Exact revision dates for IEC 62304 revisions, FDA QMSR transition specifics, Computer Software Assurance, and EU AI Act enforcement timelines were **not** re-verified at primary sources in this release; confirm dates directly against primary regulatory texts before citing timelines externally.

## Where Crosstalk *Would* Sit Conceptually
| Framework / Touchpoint | Relevant Concept | How Crosstalk Research Artifacts Map |
|------------------------|------------------|--------------------------------------|
| **FDA Predetermined Change Control Plan (PCCP)** | Modification protocol & evidence justifying retraining triggers | Crosstalk's retraining gate separates upstream-model interference (`Δ_app` from Model A) from residual true degradation in Model B — providing *evidence*, never an autonomous approval, against spurious retraining triggers. |
| **IEC 62304 (conceptual alignment only)** | Software traceability, verification & anomaly tracking | Typed Pydantic v2 `InteractionResult` provenance, deterministic `make reproduce`, CI (`ruff`, `mypy --strict`, `pytest` statistical coverage tests), versioned YAML policies, CycloneDX SBOM, and CHANGELOG. |
| **ISO 14971 (conceptual alignment only)** | Risk analysis & residual risk reporting | Explicit diagnostic warnings for positivity violations, rare-outcome CI under-coverage, SUTVA capacity interference, and unmeasured confounding (see `docs/ESTIMAND.md`). |
| **Joint Commission / CHAI Guidance (Sept 2025) & RUAIH (June 2026)** | Ongoing local quality monitoring | Complements single-model monitors (Epic Seismometer v0.6.0 export) with interaction-aware attribution. |
| **ONC HTI-5 Final Rule (91 FR 67916, effective Dec 28, 2026)** | Removal of EHR predictive-DSI source-attribute requirements (`45 CFR 170.315(b)(11)(iv)–(vi)`) | Motivates local, transparent, hospital-run monitoring standards (MEDS/ACES + CDS Hooks feedback + TRIPOD+AI model cards). |
| **FDA-2025-N-4203 (RFI, Sept–Dec 2025)** | Real-world performance measurement request for public comment | Demonstrates concrete estimand-driven methodology (not claimed as compliance with a finalized rule — docket was an RFI). |

## Deliberate Omissions (Avoiding Compliance Theater at Solo Scale)
Full ISO 13485 QMS binders, ISO/IEC 42001 certification artifacts, Kubernetes/Kafka deployment manifests, and fake clinical validation sign-offs are intentionally excluded.
