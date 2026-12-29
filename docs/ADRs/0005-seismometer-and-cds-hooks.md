# ADR 0005: Epic Seismometer Export & CDS Hooks v2.0.1 Feedback Contract

- **Status:** Accepted (2026-12-28)
- **Context:** Hospitals already monitor individual models (e.g., Epic open-source `seismometer` v0.6.0, BSD-3, Dec 14, 2026), and adherence data require structured EHR alert-response logging.
- **Decision:** Export `predictions.parquet`, `events.parquet`, and `usage_config.yml` matching Seismometer's schema, and expose an HL7 **CDS Hooks v2.0.1** feedback endpoint (`POST /cds-services/{id}/feedback`) capturing `accepted`/`overridden`, `overrideReason`, `outcomeTimestamp`, and **ignored-card missingness** counts.
- **Consequences:** Realistic integration boundary aligned with hospital operations; demonstrates why ignored cards create missing-not-at-random adherence bias if left untracked.
