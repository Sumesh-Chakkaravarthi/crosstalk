# ADR 0003: ELAIA-1 & ELAIA-2 Randomized Alert Trials as Headline Real-Data Validation

- **Status:** Accepted (2026-12-28)
- **Context:** Simulation-only demonstrations cannot establish whether model-to-model interference arises in real clinical workflows. MIMIC-IV lacks native alert logs.
- **Decision:** Center real-data validation on a frozen, pre-registered analysis of **ELAIA-1** (`n = 6,030`, Dryad `10.5061/dryad.4f4qrfj95`) and **ELAIA-2** (`n = 5,060`, Dryad `10.5061/dryad.kh189327p`). Enforce strict pre-randomization feature guardrails and include an MDE/TOST fallback if CIs exceed `±0.05` AUROC.
- **Consequences:** Randomization identifies `Δ_app` without unmeasured confounding, AND enables an RCT-vs-observational check on Crosstalk's AIPW estimator. Synthetic dry-run outputs remain strictly separated and tagged `is_synthetic: true`.
