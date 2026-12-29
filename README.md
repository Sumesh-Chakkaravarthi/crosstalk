# Crosstalk — Multi-Model Causal Interaction Monitoring

<p align="center">
  <strong>Research software only. Not a medical device. Not for clinical use.</strong>
</p>

<p align="center">
  <a href="https://sumesh-chakkaravarthi.github.io/crosstalk/"><strong>▶ Launch Live 3D Causal Observatory</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/Sumesh-Chakkaravarthi/crosstalk/releases/tag/v0.1.0"><strong>4K Demo Video (Apple Voiceover, &lt; 60s)</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/ESTIMAND.md">Formal Estimand</a>
  &nbsp;·&nbsp;
  <a href="docs/PREREGISTRATION_ELAIA.md">ELAIA Pre-Registration</a>
  &nbsp;·&nbsp;
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

<p align="center">
  <a href="https://sumesh-chakkaravarthi.github.io/crosstalk/">
    <img src="assets/demo_preview.gif" alt="Crosstalk 3D Causal Observatory animated preview" width="840" />
  </a>
</p>

> **4K Voice-Dubbed Walkthrough:** Watch the full **58-second 4K UHD (3840×2160)** narrated walkthrough (Apple voiceover + ambient underscore) in the **[v0.1.0 GitHub Release](https://github.com/Sumesh-Chakkaravarthi/crosstalk/releases/tag/v0.1.0)** (`crosstalk_4k_demo.mp4`), or click the preview above to explore all **7 interactive 3D scenes live** in your browser.

---

**Crosstalk** is open-source causal-ML research software that estimates, with uncertainty, how one clinical AI model's alerts change the measured and true performance of other models running on the same patients — separating *"Model B looks worse because Model A works"* from *"Model B is actually degrading."*

> **Defensible prior-work framing:** *To our knowledge, and based on a search of arXiv, PubMed, medRxiv and GitHub through December 2026, existing work either simulates multi-model interference (Vaid et al., Ann Intern Med 2023) or corrects monitoring for a single model's feedback loop (Kim et al., J Biomed Inform 2025;168:104854). Crosstalk targets the gap between them: estimating pairwise interactions between deployed models, with uncertainty, and validating the estimator against both a ground-truth simulator and randomized trial data.*

## Why This Matters
- **Scale:** In the 2023 AHA survey analyzed by Nong et al. (*Health Affairs*, Jan 2025; `n = 2,425` hospitals), **65%** (`n = 1,696`) use AI/predictive models in their EHR. Among model users, **61%** (`n = 1,009`) evaluated local accuracy and **44%** (`n = 711`) evaluated bias.
- **Regulatory shift:** ONC's **HTI-5** final rule (`91 FR 67916`, effective Dec 28, 2026) removed predictive-DSI source-attribute ("model card") and risk-management criteria (`45 CFR 170.315(b)(11)(iv)–(vi)`), increasing the importance of local hospital-run evaluation tools.
- **Standards gap:** Open-source single-model monitors like Epic's **seismometer** (`v0.6.0`, BSD-3) evaluate one model at a time. Crosstalk exports Seismometer-compatible tables and adds causal interaction attribution plus HL7 **CDS Hooks v2.0.1** adherence feedback ingestion with Manski bounds for unreported ignored cards.

## Verified Synthetic Benchmark Results (`seed = 20261228`)
Generated deterministically via `make reproduce` (`artifacts/runs/run_20261228.json`):

| Check | Oracle / Truth | Naive Monitor | Hájek-IPW | Cross-Fitted AIPW |
|-------|----------------|---------------|-----------|-------------------|
| **Null check (`p_adherence = 0`, 200 seeds)** | `Δ = 0.0000` | Bias `-0.00187` · Cov `94.5%` | Bias `+0.00266` · Cov `91.0%` | Bias **`+0.00147`** · RMSE **`0.01560`** · Cov **`92.5%`** (IF **`97.0%`**) |
| **Treatment core (40 seeds)** | `Δ_app = -0.01580` | Bias `-0.00641` · Cov `100%` | Bias `-0.00249` · Cov `97.5%` | Bias **`-0.00243`** · Cov **`97.5%`** |
| **False-drift gate trap (40 seeds)** | `Δ_app = -0.01973` | Bias `-0.00562` · Cov `95.0%` | Bias `-0.00184` · Cov `97.5%` | Bias **`-0.00158`** · RMSE **`0.01520`** · Cov **`100%`** |
| **True drift + interaction (40 seeds)** | `Δ_app = -0.02183` | Bias `+0.00541` · RMSE `0.02214` | Bias `-0.00227` · RMSE `0.02596` | Bias **`-0.00241`** · RMSE **`0.01928`** · Cov **`100%`** |
| **Repeated-look gate (200 trials × 12 looks)** | `α = 0.05` | Fixed z-test: **`22.5%`** false alarms | — | Betting e-process: **`1.5%`** false alarms |
| **Fuzzy RD at `τ_A = 0.50` (positivity fail)** | `-0.2495` | — | — | `τ̂ = -0.1299` (`95% CI [-0.2877, +0.0279]`) |
| **ELAIA-1 power / MDE (`n = 6,030`, 9% mort.)** | — | — | — | 80% power floor **`±0.0673` AUROC** |

<p align="center">
  <img src="artifacts/figures/fig1_estimators_vs_oracle.png" alt="Estimator comparison vs CRN oracle" width="49%" />
  <img src="artifacts/figures/fig3_retraining_gate_eprocess.png" alt="E-process vs fixed-sample false alarms" width="49%" />
</p>
<p align="center">
  <img src="artifacts/figures/fig2_coverage_and_null.png" alt="Empirical 95% CI coverage" width="49%" />
  <img src="artifacts/figures/fig4_rd_positivity_diagnostic.png" alt="Regression discontinuity cliff at threshold" width="49%" />
</p>

## Architecture & Highlights
- **Oracle-Exact Multi-Channel Simulator (`MEDS` Parquet + `ACES` 0.8.1 YAML):** 3 concurrently deployed models (`A: AKI Alert`, `B: 14-Day Mortality`, `C: Sepsis Escalation`), 12 longitudinal ICU windows, all **5 interaction channels** (treatment-mediated, alert fatigue, ICU capacity contention, direct score chaining, documentation drift), and Common Random Numbers (CRN) ground truth.
- **Causal Estimator Suite:** Naive baseline, Hájek-IPW pairwise U-statistic, vectorized $O(n \log n)$ cross-fitted **AIPW** doubly robust pairwise AUROC U-statistic + **Hájek projection influence function** (verified to `1e-10`), patient-level paired bootstrap CIs, local-linear **Fuzzy RD** fallback, **Power/MDE & TOST equivalence**, **betting supermartingale e-process** retraining gate, and exact **$2^K$ Shapley attribution**.
- **Pre-Registered ELAIA-1 / ELAIA-2 Validation Harness:** Rejects post-randomization variables automatically, performs hospital-stratified analysis and RCT-vs-observational checks, and isolates real Dryad data (`scripts/fetch_elaia.py`) from synthetic dry-run outputs.
- **Interactive 3D Causal Observatory (`web/`):** Offline-capable WebGL2 / Three.js r170 interface with custom GLSL shaders, 7 camera-choreographed acts, Director Story Tour (`D`), live FastAPI recomputation (`/api/simulate`), and live HL7 CDS Hooks feedback packets. Hosted live via GitHub Pages.
- **Medtech Engineering Hygiene:** `ruff`, `mypy --strict` (0 errors), `pytest` (13/13), GitHub Actions CI + Pages workflows, `Dockerfile`, CycloneDX SBOM (`sbom/bom.cdx.json`), STRIDE threat model, 6 ADRs, TRIPOD+AI model cards, PROBAST+AI self-assessment, and regulatory mapping.

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Reproduce benchmarks, MEDS Parquet, Seismometer exports, figures, and 3D bundle
make reproduce

# Lint, strict type-check, unit + statistical tests, and SBOM
make lint typecheck test sbom

# Launch FastAPI + CDS Hooks v2.0.1 + interactive 3D Causal Observatory
make serve
# Open http://127.0.0.1:8080
```

## Real ELAIA-1 / ELAIA-2 Data (External Fetch)
No real patient data are included in this repository or Docker image.
```bash
python -m scripts.fetch_elaia
# Verify dictionaries & ELAIA-2 license directly on Dryad, place CSVs in data/elaia_raw/ (gitignored)
```

## Data Governance & License
- **Zero credentialed data** (MIMIC-IV, eICU, raw EHR tables) in repo, Docker image, or live demo.
- **Zero external LLM API calls** — audit memos render deterministically from typed Pydantic `InteractionResult` objects.
- Code is licensed under the **MIT License**.
