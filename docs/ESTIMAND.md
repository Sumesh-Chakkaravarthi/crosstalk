# Formal Problem Statement & Estimand Specification

## 1. Setting & Notation
For patients $i = 1, \dots, n$ across discrete ICU monitoring windows $t = 0, \dots, T-1$:
- $H_{i,t}$: pre-alert clinical history (demographics, comorbidities, prior labs/vitals, prior treatments).
- **Model A** emits risk score $S_{A,i,t} \in (0, 1)$ and binary alert $G_{A,i,t} \in \{0, 1\}$ (threshold $\tau_A$, optionally stochastic via randomized or trial-arm assignment or noisy score jitter).
- **Clinician adherence & treatment**: $T_{i,t} \in \{0, 1\}$ follows from the joint alert state $(G_{A,i,t}, G_{B,i,t}, G_{C,i,t})$, provider alert fatigue $F_{i,t}$, finite capacity $K_t$, and history $H_{i,t}$.
- **Model B** emits risk score $S_{B,i,t} \in (0, 1)$ evaluated against outcome $Y_i \in \{0, 1\}$ (14-day mortality).

## 2. Target Policies
- $g_{\text{on}}$: Model A deployed, alerts displayed to clinicians.
- $g_{\text{off}}$: Model A silent, alerts suppressed (counterfactual control).
- $(g_{\text{off}}, \text{no-treat})$: untreated baseline world defining Model B's native target outcome $Y^{g_{\text{off}}, \text{no-treat}}$.

## 3. Causal Interaction Estimands
For evaluation metric $M \in \{\text{AUROC}, \text{Calibration Slope}, \text{Calibration Intercept}, \text{Brier}, \text{PPV}@\tau_B\}$:

1. **Apparent Interaction** ($\Delta_{\text{app}}$ — observable in randomized alert trials such as ELAIA-1/2):
   $$\Delta_{\text{app}}(M) = M\!\left(S_B^{g_{\text{on}}},\, Y^{g_{\text{on}}}\right) - M\!\left(S_B^{g_{\text{off}}},\, Y^{g_{\text{off}}}\right)$$

2. **True-Performance Interaction** ($\Delta_{\text{true}}$ — target of drift separation & retraining gates):
   $$\Delta_{\text{true}}(M) = M\!\left(S_B^{g_{\text{on}}},\, Y^{g_{\text{off}}, \text{no-treat}}\right) - M\!\left(S_B^{g_{\text{off}}},\, Y^{g_{\text{off}}, \text{no-treat}}\right)$$

*Clinical interpretation:* When Model A triggers effective treatment that prevents death in high-risk patients whom B flagged, $Y^{g_{\text{on}}} = 0$ even though $S_B$ was rightly high. Consequently, $\Delta_{\text{app}}(\text{AUROC}) < 0$ ("B looks worse because A works") while $\Delta_{\text{true}}(\text{AUROC}) \approx 0$ ("B's underlying discrimination is intact").

## 4. Identification Assumptions
1. **Consistency:** $Y_i = Y_i^{g}$ whenever patient $i$'s observed alert/treatment sequence matches policy $g$.
2. **Sequential exchangeability (no unmeasured confounding):** $Y_i^{g} \perp\!\!\!\perp (G_{A,i,t}, T_{i,t}) \mid H_{i,t}, G_{B,i,t}, G_{C,i,t}$.
3. **Positivity (overlap):** $0 < P(T_{i,t}=1 \mid H_{i,t}, G_{A,i,t}, G_{B,i,t}) < 1$ and $0 < P(G_{A,i,t}=1 \mid H_{i,t}) < 1$ on the support of interest.
4. **No interference (SUTVA):** Patient $i$'s outcome depends only on patient $i$'s own alert/treatment sequence. *(Explicitly violated by the capacity-mediated channel; requires cluster or time-block randomization/estimation.)*

## 5. Estimators Implemented
### Pointwise metrics (event rate, PPV@$\tau_B$, Brier, calibration intercept)
Cross-fitted $K$-fold **AIPW**:
$$\hat{\psi}_{\text{AIPW}}(g) = \frac{1}{n} \sum_{i=1}^{n} \left[ \hat{\mu}_g(H_i) + \frac{\mathbf{1}(D_i = g)}{\hat{\pi}_g(H_i)} \left( L(S_{B,i}, Y_i) - \hat{\mu}_g(H_i) \right) \right]$$
where $D_i \in \{0, 1\}$ denotes observed arm/exposure state and $\hat{\pi}, \hat{\mu}$ are fit out-of-fold using cross-fitting (`K=5`) with bounded propensity clipping and effective sample size (ESS) reporting.

### Pairwise metric (AUROC)
AUROC is a second-order U-statistic over discordant pairs $(i, j)$ with $Y_i = 1, Y_j = 0$:
$$\widehat{\text{AUROC}}_w = \frac{\sum_{i \neq j} w_i w_j \, Y_i (1 - Y_j) \left[\mathbf{1}(S_{B,i} > S_{B,j}) + \tfrac{1}{2}\mathbf{1}(S_{B,i} = S_{B,j})\right]}{\sum_{i \neq j} w_i w_j \, Y_i (1 - Y_j)}$$
Crosstalk implements:
- **Hájek-IPW pairwise U-statistic** (stabilized weights $w_i = \mathbf{1}(D_i=g)/\hat{\pi}_g(H_i)$).
- **Cross-fitted AIPW-augmented pairwise U-statistic** combining pseudo-outcome augmentation for the numerator $N_g = E[Y(g)(1-Y'(g))\,h(S_B, S_B')]$ and denominator $D_g = E[Y(g)(1-Y'(g))]$ via the plug-in conditional outcome probabilities $\hat{\mu}_g(H_i), \hat{\mu}_g(H_j)$ plus inverse-probability-weighted residual corrections! As noted in the project spec, this doubly robust pairwise U-statistic is treated as *simulation-verified* — empirical coverage across scenario grids is tested directly rather than assumed.

### Variance & Confidence Intervals
1. **Primary:** Patient-level paired bootstrap (`B = 200..1000`), keeping pairs and weights coupled per resample.
2. **Analytical Extension:** Hájek projection / pairwise U-statistic Influence Function (IF) variance estimate, reported alongside bootstrap CI width for direct comparison.

## 6. Known Failure Modes
1. **Deterministic threshold + full adherence:** Positivity fails ($\hat{\pi} \in \{0,1\}$). Crosstalk raises `positivity_warning=True`, reports ESS & extreme weight fraction, and offers local-linear **Regression Discontinuity (RD)** at $\tau_A$.
2. **Rare outcomes ($< 5\%$ prevalence):** Bootstrap CIs for AUROC differences can under-cover or widen; report MDE/TOST equivalence bounds alongside point estimates.
3. **Capacity contention:** Shared ICU/rapid-response capacity breaks no-interference (SUTVA). Crosstalk flags `sutva_violation_risk=True` when capacity channel is active and documents cluster/time-block requirements.
4. **Simultaneous bidirectional feedback ($A \leftrightarrow B$):** Pairwise contrasts may not sum additively. Crosstalk computes exact $2^K$ **Shapley attribution** across upstream models.
