"""Local-linear triangular-kernel Regression Discontinuity (RD) diagnostic at τ_A.

Fallback estimator when deterministic alert thresholds + high clinician adherence
violate global positivity (overlap). Includes McCrary-style density check and
baseline covariate balance standardized mean differences (SMD).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm

from crosstalk.schemas import RDResult

if TYPE_CHECKING:
    from crosstalk.sim.simulator import SimulatedCohort


def _wls_intercept(x_centered: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted least squares fit y ~ b0 + b1 * x_centered; returns (b0, se_b0)."""
    X = np.column_stack([np.ones_like(x_centered), x_centered])
    WX = X * w[:, None]
    xtwx = X.T @ WX
    try:
        inv = np.linalg.inv(xtwx + 1e-8 * np.eye(2))
    except np.linalg.LinAlgError:
        return float(np.average(y, weights=np.maximum(w, 1e-9))), 0.1
    beta = inv @ (WX.T @ y)
    resid = y - X @ beta
    # HC1-style heteroskedasticity-robust sandwich variance
    meat = (WX * (resid[:, None] ** 2)).T @ WX
    cov = inv @ meat @ inv
    se0 = float(np.sqrt(max(1e-10, cov[0, 0])))
    return float(beta[0]), se0


def estimate_rd_diagnostic(
    cohort: SimulatedCohort,
    *,
    bandwidth: float = 0.16,
    n_bins: int = 16,
) -> RDResult:
    """Estimate local jump in mortality probability Y at Model A's alert cutoff τ_A."""
    running = cohort.score_a_obs - cohort.config.threshold_a
    y = cohort.y_obs
    in_bw = np.abs(running) <= bandwidth
    left = in_bw & (running < 0.0)
    right = in_bw & (running >= 0.0)

    n_left = int(np.sum(left))
    n_right = int(np.sum(right))

    # Triangular kernel weights
    w_left = np.maximum(0.0, 1.0 - np.abs(running[left]) / bandwidth)
    w_right = np.maximum(0.0, 1.0 - np.abs(running[right]) / bandwidth)

    if n_left < 15 or n_right < 15:
        return RDResult(
            threshold=cohort.config.threshold_a,
            bandwidth=bandwidth,
            tau_local_effect=0.0,
            se=0.0,
            ci_low=0.0,
            ci_high=0.0,
            p_value=1.0,
            n_left=n_left,
            n_right=n_right,
            density_ratio_right_left=1.0,
            density_check_ok=False,
            covariate_balance_smd={},
            oracle_local_jump=None,
            bins=[],
        )

    mu_l, se_l = _wls_intercept(running[left], y[left], w_left)
    mu_r, se_r = _wls_intercept(running[right], y[right], w_right)
    itt_jump = mu_r - mu_l
    itt_se = float(np.sqrt(se_l**2 + se_r**2))

    # Fuzzy RD Wald scaling by first-stage alert discontinuity at τ_A when sharp cutoff is imperfect
    fs_l, _ = _wls_intercept(running[left], cohort.alert_a_obs[left], w_left)
    fs_r, _ = _wls_intercept(running[right], cohort.alert_a_obs[right], w_right)
    first_stage = float(fs_r - fs_l)
    if abs(first_stage) >= 0.25:
        tau = itt_jump / first_stage
        se = itt_se / abs(first_stage)
    else:
        tau = itt_jump
        se = itt_se

    ci_low = tau - 1.959964 * se
    ci_high = tau + 1.959964 * se
    p_val = float(2.0 * norm.sf(abs(tau / max(se, 1e-9))))

    # Oracle local jump right at the cutoff using CRN counterfactuals (y_on - y_off)
    oracle_jump = float(np.average(cohort.y_on[right] - cohort.y_off[right], weights=w_right))

    # McCrary-style density ratio check inside narrow window
    narrow_l = int(np.sum((running >= -bandwidth / 2.0) & (running < 0.0)))
    narrow_r = int(np.sum((running >= 0.0) & (running <= bandwidth / 2.0)))
    density_ratio = float(narrow_r / max(1, narrow_l))
    density_ok = bool(0.55 <= density_ratio <= 1.85)

    # Covariate balance SMD near cutoff
    cov_names = ("age_z", "comorbidity_z", "baseline_creat_z", "lactate_z")
    smd: dict[str, float] = {}
    for j, name in enumerate(cov_names):
        xl = cohort.features[left, j]
        xr = cohort.features[right, j]
        pooled_sd = float(np.sqrt(0.5 * (np.var(xl) + np.var(xr)) + 1e-8))
        smd[name] = round(float((np.mean(xr) - np.mean(xl)) / pooled_sd), 4)

    # Binned summary points for visualization
    edges = np.linspace(
        max(0.02, cohort.config.threshold_a - 0.34),
        min(0.98, cohort.config.threshold_a + 0.34),
        n_bins + 1,
    )
    bins: list[dict[str, float]] = []
    for k in range(n_bins):
        lo, hi = float(edges[k]), float(edges[k + 1])
        m = (cohort.score_a_obs >= lo) & (cohort.score_a_obs < hi)
        if int(np.sum(m)) >= 5:
            bins.append(
                {
                    "score_mid": round(0.5 * (lo + hi), 4),
                    "y_mean": round(float(np.mean(y[m])), 4),
                    "y_on_mean": round(float(np.mean(cohort.y_on[m])), 4),
                    "y_off_mean": round(float(np.mean(cohort.y_off[m])), 4),
                    "n": float(int(np.sum(m))),
                    "side": 1.0 if 0.5 * (lo + hi) >= cohort.config.threshold_a else 0.0,
                }
            )

    return RDResult(
        threshold=round(cohort.config.threshold_a, 4),
        bandwidth=round(bandwidth, 4),
        tau_local_effect=round(tau, 6),
        se=round(se, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        p_value=round(p_val, 6),
        n_left=n_left,
        n_right=n_right,
        density_ratio_right_left=round(density_ratio, 4),
        density_check_ok=density_ok,
        covariate_balance_smd=smd,
        oracle_local_jump=round(oracle_jump, 6),
        bins=bins,
    )
