# Working Taxonomy of Multi-Model Clinical AI Interaction Channels

> Presented as a **working taxonomy building on Ding et al. (*npj Digital Medicine*, Dec 7, 2026) and Vaid et al. (*Annals of Internal Medicine*, Oct 2023)** — not a claim of priority over existing feedback-loop frameworks.

Ding et al. (2026) synthesized **81 studies** on feedback loops in clinical prediction models into **two primary pathways and five clinical scenarios**, documenting inconsistent terminology and sparse empirical mitigation evidence across single-model deployments. Crosstalk extends this lens to **concurrent multi-model interactions** (`A → B`, `C → B`, and bidirectional feedback):

| # | Channel | Mechanism | Published Evidence Status | Identification Implication | Simulator Status |
|---|---------|-----------|---------------------------|----------------------------|------------------|
| 1 | **Treatment-mediated** | Model A's alert prompts clinician intervention `T`, shifting downstream labs/vitals and changing Model B's inputs and observed outcome `Y`. | Demonstrated in simulation (Vaid et al. 2023); ELAIA-1/2 show alerts changed care practices. | Core policy contrast (`Δ_app` vs `Δ_true`); requires joint alert propensity `P(T \| G_A, G_B, H)`. | **Implemented (core)** |
| 2 | **Attention-mediated (alert fatigue)** | High volume of Model A alerts reduces provider adherence to Model B/C alerts. | ELAIA-1 protocol suppressed dismissed alerts for 48h/provider; not previously estimated as a causal model-to-model effect to our knowledge. | Shifts adherence surface over time; creates time-varying propensity drift. | **Implemented** |
| 3 | **Capacity-mediated** | Model A's alerts consume finite rapid-response, dialysis, or ICU bed capacity needed by patients monitored by Model B. | Plausible operational pathway; no direct causal estimate found in our December 2026 literature scan. | **Breaks SUTVA (no-interference)**; requires cluster or time-block randomization/estimand. | **Implemented (flags SUTVA risk)** |
| 4 | **Direct score chaining** | Model A's numeric score `S_A` is ingested directly as an input feature to Model B. | Common engineering pattern; rarely studied under causal intervention policies. | Updating/silencing A induces immediate covariate shift in B; separable via structural intervention. | **Implemented** |
| 5 | **Documentation-mediated** | Upstream AI scribes / LLM-generated notes alter free-text phrasing, shifting downstream NLP/feature-extracting models. | Plausible; no direct empirical model-to-model estimate found in our scan. | Creates correlated measurement/representation shift rather than physiological outcome shift. | **Implemented (note-feature perturbation)** |

## References
1. Ding Z, E'Layan H, McMillan B, Sergeant JC, Jenkins DA. *Feedback loops in clinical prediction models: a scoping review mapping terminology, mechanisms, and mitigation strategies.* npj Digital Medicine (Dec 2026).
2. Vaid A et al. *Implications of the Use of Artificial Intelligence Predictive Models in Health Care Settings: A Simulation Study.* Ann Intern Med 176(10), Oct 2023.
3. Kim D, Corbin CK, Grolleau F, Baiocchi M, Chen JH. *Monitoring strategies for continuous evaluation of deployed clinical prediction models.* J Biomed Inform 2025;168:104854.
