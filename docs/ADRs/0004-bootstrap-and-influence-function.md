# ADR 0004: Paired Patient Bootstrap + Hájek Influence Function for Pairwise AUROC

- **Status:** Accepted (2026-12-28)
- **Context:** Standard per-patient SE formulas fail for AUROC because AUROC compares pairs of discordant patients `(Y_i = 1, Y_j = 0)`.
- **Decision:** Use **patient-level paired bootstrap** as the primary CI method (resampling patients jointly across both policies & refitting normalized weights), alongside a fast analytical **Hájek projection / pairwise U-statistic influence function** extension. Verify empirical 95% coverage directly in the simulator (`[0.90, 0.97]` acceptance band; `≥ 93%` null coverage across 200 seeds).
- **Consequences:** Honest uncertainty quantification, including explicit rare-outcome under-coverage warnings.
