# Security Threat Model (STRIDE) & Data Governance

## 1. Data Governance Policy
1. **Zero credentialed data in repo, containers, or demos:** MIMIC-IV, eICU, and raw hospital EHR tables are excluded via `.gitignore` and never bundled in Docker images or `web/data/`.
2. **Individual credentialing:** Every user reproducing credentialed MEDS runs must hold their own PhysioNet DUA access.
3. **Zero third-party LLM API calls on clinical data:** Consistent with PhysioNet's DUA prohibiting sharing credentialed data with third parties including via external APIs, Crosstalk uses **no external LLM APIs**. Memos are deterministically template-rendered from computed `InteractionResult` JSON objects.
4. **Public RCT datasets:** ELAIA-1 (Dryad `10.5061/dryad.4f4qrfj95`, Zenodo mirror CC0 1.0) and ELAIA-2 (`10.5061/dryad.kh189327p`; verify license before redistributing derived files) are fetched externally via `scripts/fetch_elaia.py` and gitignored under `data/elaia_raw/`.

## 2. STRIDE Threat Table (FastAPI Research Service)
| Category | Threat | Impact | Mitigation in Crosstalk |
|----------|--------|--------|-------------------------|
| **S — Spoofing** | Unauthenticated client submits forged CDS Hooks feedback outcomes to skew adherence propensity `π`. | Biased interaction estimates. | Bind to `127.0.0.1` by default for local research; document mTLS / OAuth2 SMART-on-FHIR JWT verification requirement before any hospital network deployment; validate card UUIDs against issued cards log. |
| **T — Tampering** | Crafted YAML scenario or JSON payload injects extreme parameters causing silent numeric corruption or NaNs. | Misleading reports / gate decisions. | Strict Pydantic v2 range validation (`ge`/`le`, `Literal` enums, finite floats); `yaml.safe_load` only; SHA-256 hash stored on every `InteractionResult`. |
| **R — Repudiation** | Disputed audit memo numbers ("where did `-0.041` come from?"). | Broken research integrity. | Every memo number traces directly to typed `InteractionResult` JSON with seed, config hash, timestamp, and software version; CDS Hooks feedback appended with `outcomeTimestamp`. |
| **I — Information Disclosure** | Accidental exposure of patient-level rows, `userComment` PHI, or stack traces via API/logs. | DUA / privacy breach. | Research API operates on synthetic data by default; never logs raw free-text `overrideReason.userComment`; disables debug tracebacks in production mode; CORS restricted to explicit localhost origins. |
| **D — Denial of Service** | Caller requests `n_patients=500000, B=10000` bootstrap triggering CPU/memory exhaustion. | Local API hang. | Strict upper bounds on live interactive endpoint parameters (`n_patients <= 5000`, `B <= 250`, bounded request body); heavy runs stay in CLI `make reproduce`. |
| **E — Elevation of Privilege** | Path traversal via `service_id` or export filenames; unsafe deserialization (`pickle`). | Arbitrary file read/write. | Allowlisted `service_id` regex (`^[a-z0-9\-]+$`); zero `pickle`/`eval`/`exec`; Parquet/JSON/YAML safe loaders only; non-root `USER crosstalk` in `Dockerfile`. |

## 3. Supply Chain Hygiene
- CycloneDX SBOM generated deterministically via `scripts/generate_sbom.py` → `sbom/bom.cdx.json`.
- GitHub Actions CI runs `ruff`, `mypy --strict`, `pytest`, and reproducible artifact verification on Python 3.11 & 3.12.
- Non-commercial model weights (`TabPFN >= 2.5`) deliberately excluded from dependencies.
