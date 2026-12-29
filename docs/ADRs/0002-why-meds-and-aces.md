# ADR 0002: MEDS & ACES as Canonical Data and Task Contract

- **Status:** Accepted (2026-12-28)
- **Context:** Ad-hoc clinical table extracts break reproducibility and prevent external reuse across MIMIC-IV, eICU, and open synthetic benchmarks.
- **Decision:** Emit **MEDS-compatible Parquet** (`subject_id`, `time`, `code`, `numeric_value`, `text_value`) from the simulator and specify cohort tasks in **ACES 0.8.1** YAML (`configs/aces/`). Pin compatibility target to `MIMIC-IV-MEDS v0.5.0` (Nov 27, 2026).
- **Consequences:** Direct fit with the MEDS-DEV benchmark ecosystem and clean separation between credentialed EHR ETL (local user only) and open synthetic reproduction.
