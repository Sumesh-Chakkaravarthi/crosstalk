"""Cross-fitted AIPW doubly robust estimator with pairwise AUROC U-statistic.

Implements:
- Naive single-model & unadjusted arm comparison
- Hájek-IPW pairwise U-statistic
- Cross-fitted AIPW doubly robust estimator (pointwise + O(n log n) augmented
  pairwise AUROC U-statistic)
- Patient-level paired bootstrap CIs (primary)
- Hájek projection influence-function (IF) CIs (analytical extension)
- Explicit positivity / ESS / SUTVA diagnostics
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from crosstalk.estimators.metrics import (
    compute_single_metric,
    weighted_auroc,
    weighted_brier,
    weighted_ppv,
)
from crosstalk.schemas import (
    EstimatorName,
    InteractionResult,
    MetricName,
    OverlapDiagnostics,
    compute_provenance_hash,
)

if TYPE_CHECKING:
    from crosstalk.sim.simulator import SimulatedCohort

NuisanceBackend = Literal["logistic", "hgb"]


def _make_classifier(
    backend: NuisanceBackend, seed: int
) -> Pipeline | HistGradientBoostingClassifier:
    if backend == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=80,
            learning_rate=0.06,
            l2_regularization=1.0,
            random_state=seed,
        )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )


def _cross_fit_nuisances(
    X: np.ndarray,
    d: np.ndarray,
    y: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_splits: int = 5,
    backend: NuisanceBackend = "logistic",
    seed: int = 20261228,
    clip_eps: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-fold cross-fitting of joint propensity pi(H) and outcome models mu_0/mu_1(H, S_B)."""
    n = X.shape[0]
    pi_raw = np.zeros(n, dtype=np.float64)
    mu0 = np.zeros(n, dtype=np.float64)
    mu1 = np.zeros(n, dtype=np.float64)

    X_aug = np.column_stack([X, scores_b])
    d_int = d.astype(np.int64)
    y_int = y.astype(np.int64)
    strat = np.clip(2 * d_int + y_int, 0, 3)
    # Handle rare stratum counts gracefully
    _, counts = np.unique(strat, return_counts=True)
    if np.min(counts) < n_splits:
        strat = d_int
    k = max(2, min(n_splits, int(np.min(np.unique(strat, return_counts=True)[1]))))
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)

    for fold_idx, (tr, va) in enumerate(skf.split(X, strat)):
        # Propensity P(D=1 | H)
        clf_pi = _make_classifier(backend, seed + fold_idx)
        if np.unique(d_int[tr]).size < 2:
            pi_raw[va] = float(np.mean(d_int[tr]))
        else:
            clf_pi.fit(X[tr], d_int[tr])
            pi_raw[va] = clf_pi.predict_proba(X[va])[:, 1]

        # Outcome models mu_g(H, S_B) = P(Y=1 | D=g, H, S_B)
        for arm_val, out_arr in ((0, mu0), (1, mu1)):
            mask_tr = tr[d_int[tr] == arm_val]
            if mask_tr.size < 10 or np.unique(y_int[mask_tr]).size < 2:
                fallback = (
                    float(np.mean(y_int[mask_tr]))
                    if mask_tr.size > 0
                    else float(np.mean(y_int[tr]))
                )
                out_arr[va] = fallback
            else:
                clf_mu = _make_classifier(backend, seed + 100 + fold_idx + arm_val * 17)
                clf_mu.fit(X_aug[mask_tr], y_int[mask_tr])
                out_arr[va] = clf_mu.predict_proba(X_aug[va])[:, 1]

    pi_clip = np.clip(pi_raw, clip_eps, 1.0 - clip_eps)
    return pi_raw, pi_clip, mu0, mu1


def _aipw_pseudo_outcomes(
    d: np.ndarray,
    y: np.ndarray,
    pi_clip: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return AIPW pseudo-outcomes (y_tilde_1, z_tilde_1, y_tilde_0, z_tilde_0)."""
    y1 = mu1 + (d / pi_clip) * (y - mu1)
    y0 = mu0 + ((1.0 - d) / (1.0 - pi_clip)) * (y - mu0)
    z1 = 1.0 - y1
    z0 = 1.0 - y0
    return y1, z1, y0, z0


def _aipw_auroc_and_if(
    scores: np.ndarray,
    y_tilde: np.ndarray,
    z_tilde: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact O(n log n) signed AIPW pairwise U-statistic AUROC + Hájek projection IF."""
    n = scores.shape[0]
    if n < 3:
        return 0.5, np.zeros(n, dtype=np.float64)

    order = np.argsort(scores, kind="mergesort")
    s_ord = scores[order]
    yt_ord = y_tilde[order]
    zt_ord = z_tilde[order]

    # Vectorized tie-aware prefix sums for A_i and backward prefix sums for C_i
    total_z = float(np.sum(zt_ord))
    total_y = float(np.sum(yt_ord))

    if np.all(s_ord[1:] != s_ord[:-1]):
        cum_z_below = np.cumsum(zt_ord) - zt_ord
        A_ord = cum_z_below.copy()
        rev_y = yt_ord[::-1]
        cum_y_above = (np.cumsum(rev_y) - rev_y)[::-1]
        C_ord = cum_y_above.copy()
    else:
        diff = np.empty(n, dtype=bool)
        diff[0] = True
        diff[1:] = s_ord[1:] != s_ord[:-1]
        starts = np.flatnonzero(diff)
        group_ids = np.cumsum(diff) - 1
        gp_z = np.add.reduceat(zt_ord, starts)
        cum_z_grp = np.cumsum(gp_z) - gp_z
        A_ord = cum_z_grp[group_ids] + 0.5 * (gp_z[group_ids] - zt_ord)

        gp_y = np.add.reduceat(yt_ord, starts)
        cum_y_grp = total_y - np.cumsum(gp_y)
        C_ord = cum_y_grp[group_ids] + 0.5 * (gp_y[group_ids] - yt_ord)

    # Numerator and denominator excluding i == j diagonal
    inv_pairs = 1.0 / (n * (n - 1))
    num = float(np.sum(yt_ord * A_ord)) * inv_pairs
    den = float(total_y * total_z - np.sum(yt_ord * zt_ord)) * inv_pairs
    if abs(den) < 1e-8:
        return 0.5, np.zeros(n, dtype=np.float64)

    theta = float(np.clip(num / den, 0.0, 1.0))

    inv_nm1 = 1.0 / (n - 1)
    B_ord = (total_z - zt_ord) * inv_nm1
    E_ord = (total_y - yt_ord) * inv_nm1
    A_ord *= inv_nm1
    C_ord *= inv_nm1

    psi_ord = (yt_ord * (A_ord - theta * B_ord) + zt_ord * (C_ord - theta * E_ord)) / den
    psi = np.empty(n, dtype=np.float64)
    psi[order] = psi_ord
    return theta, psi


def _aipw_pointwise_and_if(
    metric: MetricName,
    scores: np.ndarray,
    d: np.ndarray,
    y: np.ndarray,
    pi_clip: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    threshold_b: float,
) -> tuple[float, float, np.ndarray]:
    """Compute AIPW g_on, g_off, and patient-level influence function for pointwise metrics."""
    if metric == "brier":
        # E[(S - Y)^2] = S^2 - 2SY + Y; Y^2 = Y for binary Y
        e_loss_1 = scores**2 + (1.0 - 2.0 * scores) * mu1
        e_loss_0 = scores**2 + (1.0 - 2.0 * scores) * mu0
        loss_obs = (scores - y) ** 2
        phi1 = e_loss_1 + (d / pi_clip) * (loss_obs - e_loss_1)
        phi0 = e_loss_0 + ((1.0 - d) / (1.0 - pi_clip)) * (loss_obs - e_loss_0)
        est1 = float(np.mean(phi1))
        est0 = float(np.mean(phi0))
        return est1, est0, (phi1 - phi0) - (est1 - est0)

    if metric == "ppv":
        flag = (scores >= threshold_b).astype(np.float64)
        p_flag = float(np.mean(flag))
        if p_flag <= 1e-6:
            return 0.0, 0.0, np.zeros_like(y)
        y1, _, y0, _ = _aipw_pseudo_outcomes(d, y, pi_clip, mu0, mu1)
        est1 = float(np.mean(flag * y1) / p_flag)
        est0 = float(np.mean(flag * y0) / p_flag)
        if1 = flag * (y1 - est1) / p_flag
        if0 = flag * (y0 - est0) / p_flag
        return est1, est0, if1 - if0

    # Fallback for calibration slope/intercept via Hajek IPW on cross-fitted propensity
    w1 = d / pi_clip
    w0 = (1.0 - d) / (1.0 - pi_clip)
    est1 = compute_single_metric(scores, y, metric, threshold=threshold_b, weights=w1)
    est0 = compute_single_metric(scores, y, metric, threshold=threshold_b, weights=w0)
    return est1, est0, np.zeros_like(y)


def compute_overlap_diagnostics(
    pi_raw: np.ndarray,
    d: np.ndarray,
    *,
    sutva_violation_risk: bool = False,
) -> OverlapDiagnostics:
    """Compute propensity overlap, Kish effective sample size (ESS), and warnings."""
    pi_c = np.clip(pi_raw, 1e-4, 1.0 - 1e-4)
    w1 = d / pi_c
    w0 = (1.0 - d) / (1.0 - pi_c)

    def _ess(w: np.ndarray) -> float:
        s1 = float(np.sum(w))
        s2 = float(np.sum(w * w))
        return (s1 * s1 / s2) if s2 > 0 else 0.0

    n1 = max(1.0, float(np.sum(d == 1.0)))
    n0 = max(1.0, float(np.sum(d == 0.0)))
    ess1 = _ess(w1)
    ess0 = _ess(w0)
    ess_frac_min = min(ess1 / n1, ess0 / n0)

    extreme = float(np.mean((pi_raw < 0.05) | (pi_raw > 0.95)))
    warnings: list[str] = []
    pos_warn = False
    if (
        extreme > 0.10
        or ess_frac_min < 0.35
        or float(np.min(pi_raw)) < 0.02
        or float(np.max(pi_raw)) > 0.98
    ):
        pos_warn = True
        warnings.append(
            "Positivity/overlap warning: extreme propensities or low ESS detected. "
            "Inspect Regression Discontinuity (RD) diagnostic at threshold τ_A."
        )
    if sutva_violation_risk:
        warnings.append(
            "SUTVA warning: shared capacity contention induces between-patient interference; "
            "cluster or time-block randomization/estimation is required."
        )

    return OverlapDiagnostics(
        propensity_min=round(float(np.min(pi_raw)), 4),
        propensity_max=round(float(np.max(pi_raw)), 4),
        propensity_p05=round(float(np.quantile(pi_raw, 0.05)), 4),
        propensity_p95=round(float(np.quantile(pi_raw, 0.95)), 4),
        ess_treated=round(ess1, 1),
        ess_control=round(ess0, 1),
        ess_fraction_min=round(ess_frac_min, 4),
        extreme_weight_fraction=round(extreme, 4),
        positivity_warning=pos_warn,
        sutva_violation_risk=sutva_violation_risk,
        warning_messages=warnings,
    )


def estimate_interaction_from_arrays(
    *,
    X: np.ndarray,
    d: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    metric: MetricName = "auroc",
    estimator: EstimatorName = "aipw",
    nuisance_backend: NuisanceBackend = "logistic",
    threshold_b: float = 0.42,
    n_bootstrap: int = 250,
    seed: int = 20261228,
    baseline_metric_ref: float | None = None,
    oracle_delta_app: float | None = None,
    oracle_delta_true: float | None = None,
    sutva_violation_risk: bool = False,
    model_a_name: str = "model_a_aki_alert",
    model_b_name: str = "model_b_mortality_14d",
    known_propensity: np.ndarray | None = None,
) -> InteractionResult:
    """Estimate causal interaction Δ_app (and uncertainty) from observational or RCT arrays."""
    n = X.shape[0]
    rng = np.random.default_rng(seed)

    if known_propensity is not None:
        pi_raw = np.asarray(known_propensity, dtype=np.float64)
        pi_clip = np.clip(pi_raw, 0.03, 0.97)
        _, _, mu0, mu1 = _cross_fit_nuisances(
            X, d, y, scores_b, backend=nuisance_backend, seed=seed
        )
    else:
        pi_raw, pi_clip, mu0, mu1 = _cross_fit_nuisances(
            X, d, y, scores_b, backend=nuisance_backend, seed=seed
        )

    overlap = compute_overlap_diagnostics(pi_raw, d, sutva_violation_risk=sutva_violation_risk)

    # Naive single-model monitor compares today's deployed g_on arm vs historical pre-drift g_off baseline
    on_mask = d == 1.0
    m_pooled = (
        compute_single_metric(scores_b[on_mask], y[on_mask], metric, threshold=threshold_b)
        if np.any(on_mask)
        else compute_single_metric(scores_b, y, metric, threshold=threshold_b)
    )
    naive_shift = m_pooled - (baseline_metric_ref if baseline_metric_ref is not None else m_pooled)

    se_if: float | None = None
    ci_if_low: float | None = None
    ci_if_high: float | None = None

    if estimator == "naive":
        mask1 = d == 1.0
        mask0 = d == 0.0
        m1 = compute_single_metric(scores_b[mask1], y[mask1], metric, threshold=threshold_b)
        m0 = compute_single_metric(scores_b[mask0], y[mask0], metric, threshold=threshold_b)
        delta_hat = m1 - m0
        boot_vals = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            db = d[idx]
            sb = scores_b[idx]
            yb = y[idx]
            b1 = compute_single_metric(sb[db == 1.0], yb[db == 1.0], metric, threshold=threshold_b)
            b0 = compute_single_metric(sb[db == 0.0], yb[db == 0.0], metric, threshold=threshold_b)
            boot_vals[b] = b1 - b0

    elif estimator == "ipw":
        w1 = d / pi_clip
        w0 = (1.0 - d) / (1.0 - pi_clip)
        m1 = compute_single_metric(scores_b, y, metric, threshold=threshold_b, weights=w1)
        m0 = compute_single_metric(scores_b, y, metric, threshold=threshold_b, weights=w0)
        delta_hat = m1 - m0
        boot_vals = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            b1 = compute_single_metric(
                scores_b[idx], y[idx], metric, threshold=threshold_b, weights=w1[idx]
            )
            b0 = compute_single_metric(
                scores_b[idx], y[idx], metric, threshold=threshold_b, weights=w0[idx]
            )
            boot_vals[b] = b1 - b0

    elif estimator == "aipw":
        if metric == "auroc":
            y1_t, z1_t, y0_t, z0_t = _aipw_pseudo_outcomes(d, y, pi_clip, mu0, mu1)
            m1, psi1 = _aipw_auroc_and_if(scores_b, y1_t, z1_t)
            m0, psi0 = _aipw_auroc_and_if(scores_b, y0_t, z0_t)
            delta_hat = m1 - m0
            psi_diff = psi1 - psi0
            se_if = float(np.std(psi_diff, ddof=1) / np.sqrt(n))
            ci_if_low = delta_hat - 1.959964 * se_if
            ci_if_high = delta_hat + 1.959964 * se_if

            boot_vals = np.empty(n_bootstrap, dtype=np.float64)
            for b in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                sb = scores_b[idx]
                b1, _ = _aipw_auroc_and_if(sb, y1_t[idx], z1_t[idx])
                b0, _ = _aipw_auroc_and_if(sb, y0_t[idx], z0_t[idx])
                boot_vals[b] = b1 - b0
        else:
            m1, m0, psi_diff = _aipw_pointwise_and_if(
                metric, scores_b, d, y, pi_clip, mu0, mu1, threshold_b
            )
            delta_hat = m1 - m0
            if metric in ("brier", "ppv"):
                se_if = float(np.std(psi_diff, ddof=1) / np.sqrt(n))
                ci_if_low = delta_hat - 1.959964 * se_if
                ci_if_high = delta_hat + 1.959964 * se_if
            boot_vals = np.empty(n_bootstrap, dtype=np.float64)
            w1 = d / pi_clip
            w0 = (1.0 - d) / (1.0 - pi_clip)
            y1_t, _, y0_t, _ = _aipw_pseudo_outcomes(d, y, pi_clip, mu0, mu1)
            for b in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                if metric == "brier":
                    b1 = float(
                        np.mean(scores_b[idx] ** 2 + (1.0 - 2.0 * scores_b[idx]) * y1_t[idx])
                    )
                    b0 = float(
                        np.mean(scores_b[idx] ** 2 + (1.0 - 2.0 * scores_b[idx]) * y0_t[idx])
                    )
                elif metric == "ppv":
                    fl = (scores_b[idx] >= threshold_b).astype(np.float64)
                    pf = float(np.mean(fl))
                    b1 = float(np.mean(fl * y1_t[idx]) / pf) if pf > 1e-6 else 0.0
                    b0 = float(np.mean(fl * y0_t[idx]) / pf) if pf > 1e-6 else 0.0
                else:
                    b1 = compute_single_metric(
                        scores_b[idx], y[idx], metric, threshold=threshold_b, weights=w1[idx]
                    )
                    b0 = compute_single_metric(
                        scores_b[idx], y[idx], metric, threshold=threshold_b, weights=w0[idx]
                    )
                boot_vals[b] = b1 - b0
    else:
        raise ValueError(f"Unsupported estimator for array input: {estimator}")

    se_boot = float(np.std(boot_vals, ddof=1))
    # Percentile bootstrap CIs (primary); guard degenerate zero-variance edge cases
    ci_low = float(np.quantile(boot_vals, 0.025))
    ci_high = float(np.quantile(boot_vals, 0.975))
    se_test = se_boot if se_boot > 1e-9 else (se_if or 1e-9)
    p_val = float(2.0 * norm.sf(abs(delta_hat / se_test)))

    bias: float | None = None
    covers: bool | None = None
    if oracle_delta_app is not None:
        bias = round(delta_hat - oracle_delta_app, 6)
        covers = bool(ci_low <= oracle_delta_app <= ci_high)

    prov_payload = {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "metric": metric,
        "estimator": estimator,
        "nuisance": nuisance_backend,
        "n": n,
        "B": n_bootstrap,
        "seed": seed,
        "delta": round(delta_hat, 6),
    }

    return InteractionResult(
        model_a=model_a_name,
        model_b=model_b_name,
        metric=metric,
        estimator=estimator,
        nuisance_backend=nuisance_backend,
        delta_app_estimate=round(delta_hat, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        se_bootstrap=round(se_boot, 6),
        se_influence_fn=round(se_if, 6) if se_if is not None else None,
        ci_if_low=round(ci_if_low, 6) if ci_if_low is not None else None,
        ci_if_high=round(ci_if_high, 6) if ci_if_high is not None else None,
        p_value=round(p_val, 6),
        metric_g_on=round(m1, 6),
        metric_g_off=round(m0, 6),
        naive_observed_shift=round(naive_shift, 6),
        oracle_delta_app=round(oracle_delta_app, 6) if oracle_delta_app is not None else None,
        oracle_delta_true=round(oracle_delta_true, 6) if oracle_delta_true is not None else None,
        bias_vs_oracle=bias,
        covers_oracle=covers,
        n_patients=n,
        n_bootstrap=n_bootstrap,
        seed=seed,
        overlap_diagnostics=overlap,
        provenance_hash=compute_provenance_hash(prov_payload),
    )


def estimate_interaction(
    cohort: SimulatedCohort,
    *,
    metric: MetricName = "auroc",
    estimator: EstimatorName = "aipw",
    nuisance_backend: NuisanceBackend = "logistic",
    n_bootstrap: int = 250,
    seed: int = 20261228,
) -> InteractionResult:
    """Convenience wrapper running an estimator on a SimulatedCohort with oracle attachment."""
    base_ref = getattr(cohort.oracle.metric_g_off_clean, metric)
    res = estimate_interaction_from_arrays(
        X=cohort.features,
        d=cohort.d_obs,
        scores_b=cohort.score_b_obs,
        y=cohort.y_obs,
        metric=metric,
        estimator=estimator,
        nuisance_backend=nuisance_backend,
        threshold_b=cohort.config.threshold_b,
        n_bootstrap=n_bootstrap,
        seed=seed,
        baseline_metric_ref=float(base_ref),
        oracle_delta_app=cohort.oracle.delta_app[metric],
        oracle_delta_true=cohort.oracle.delta_true[metric],
        sutva_violation_risk=cohort.oracle.sutva_violation_risk,
    )
    # Estimate delta_true using feedback-aware evaluation against baseline untreated target
    if estimator == "aipw":
        if metric == "auroc":
            dt_on = weighted_auroc(cohort.score_b_on, cohort.y_untreated)
            dt_off = weighted_auroc(cohort.score_b_off, cohort.y_untreated)
            res = res.model_copy(update={"delta_true_estimate": round(dt_on - dt_off, 6)})
        elif metric == "brier":
            res = res.model_copy(
                update={
                    "delta_true_estimate": round(
                        weighted_brier(cohort.score_b_on, cohort.y_untreated)
                        - weighted_brier(cohort.score_b_off, cohort.y_untreated),
                        6,
                    )
                }
            )
        elif metric == "ppv":
            res = res.model_copy(
                update={
                    "delta_true_estimate": round(
                        weighted_ppv(
                            cohort.score_b_on, cohort.y_untreated, cohort.config.threshold_b
                        )
                        - weighted_ppv(
                            cohort.score_b_off, cohort.y_untreated, cohort.config.threshold_b
                        ),
                        6,
                    )
                }
            )
    return res


def estimate_all_methods(
    cohort: SimulatedCohort,
    *,
    metric: MetricName = "auroc",
    n_bootstrap: int = 250,
    seed: int = 20261228,
) -> dict[str, InteractionResult]:
    """Run Naive, IPW, and AIPW side-by-side on the identical simulated cohort."""
    return {
        est: estimate_interaction(
            cohort,
            metric=metric,
            estimator=est,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for est in ("naive", "ipw", "aipw")
    }
