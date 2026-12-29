"""Core clinical prediction evaluation metrics (unweighted & weighted)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from crosstalk.schemas import MetricBundle


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p)
    return np.asarray(np.log(pc / (1.0 - pc)), dtype=np.float64)


def _expit(x: np.ndarray) -> np.ndarray:
    return np.asarray(
        np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x))),
        dtype=np.float64,
    )


def weighted_auroc(
    scores: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Exact (weighted) AUROC via O(n log n) sweep or rank formula.

    For unweighted data this uses the standard Mann-Whitney U rank formula.
    For weighted data it computes the exact Hájek-weighted pairwise U-statistic
    in O(n log n) time via cumulative sorting (zero O(n^2) memory blow-up!).
    """
    s = np.asarray(scores, dtype=np.float64)
    yt = np.asarray(y, dtype=np.float64)
    n = s.shape[0]
    if n < 2:
        return 0.5
    if weights is None:
        pos = yt == 1.0
        n_pos = int(np.sum(pos))
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.5
        ranks = rankdata(s, method="average")
        return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, np.inf)
    w_pos = w * yt
    w_neg = w * (1.0 - yt)
    tot_pos = float(np.sum(w_pos))
    tot_neg = float(np.sum(w_neg))
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return 0.5

    # Vectorized O(n log n) tie-aware weighted Mann-Whitney U statistic
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    wp_ord = w_pos[order]
    wn_ord = w_neg[order]

    # Fast path when scores have no ties (continuous probabilities)
    if np.all(s_ord[1:] != s_ord[:-1]):
        cum_neg_strict = np.cumsum(wn_ord) - wn_ord
        concordant = float(np.sum(wp_ord * cum_neg_strict))
        return float(concordant / (tot_pos * tot_neg))

    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = s_ord[1:] != s_ord[:-1]
    starts = np.flatnonzero(diff)
    gp = np.add.reduceat(wp_ord, starts)
    gn = np.add.reduceat(wn_ord, starts)
    cum_neg_before = np.cumsum(gn) - gn
    concordant = float(np.sum(gp * (cum_neg_before + 0.5 * gn)))
    return float(concordant / (tot_pos * tot_neg))


def weighted_calibration(
    scores: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Logistic calibration (intercept, slope): logit P(Y=1) = alpha + beta * logit(S)."""
    lp = _logit(scores)
    yt = np.asarray(y, dtype=np.float64)
    w = np.ones_like(yt) if weights is None else np.clip(weights, 0.0, np.inf)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or np.sum(w * yt) <= 1e-9 or np.sum(w * (1.0 - yt)) <= 1e-9:
        return (0.0, 1.0)
    wn = w / w_sum

    def nll(params: np.ndarray) -> float:
        alpha, beta = float(params[0]), float(params[1])
        eta = np.clip(alpha + beta * lp, -25.0, 25.0)
        loss = np.logaddexp(0.0, eta) - yt * eta
        # Tiny ridge penalty strictly for numerical stability on rare events
        reg = 1e-4 * (alpha * alpha + (beta - 1.0) * (beta - 1.0))
        return float(np.sum(wn * loss) + reg)

    res = minimize(nll, x0=np.array([0.0, 1.0]), method="BFGS")
    alpha_hat = float(np.clip(res.x[0], -10.0, 10.0))
    beta_hat = float(np.clip(res.x[1], -5.0, 8.0))
    return alpha_hat, beta_hat


def weighted_brier(
    scores: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    s = np.asarray(scores, dtype=np.float64)
    yt = np.asarray(y, dtype=np.float64)
    sq = (s - yt) ** 2
    if weights is None:
        return float(np.mean(sq))
    w = np.clip(weights, 0.0, np.inf)
    denom = float(np.sum(w))
    return float(np.sum(w * sq) / denom) if denom > 0 else 0.0


def weighted_ppv(
    scores: np.ndarray,
    y: np.ndarray,
    threshold: float = 0.42,
    weights: np.ndarray | None = None,
) -> float:
    s = np.asarray(scores, dtype=np.float64)
    yt = np.asarray(y, dtype=np.float64)
    flag = (s >= threshold).astype(np.float64)
    w = np.ones_like(yt) if weights is None else np.clip(weights, 0.0, np.inf)
    denom = float(np.sum(w * flag))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(w * flag * yt) / denom)


def threshold_for_specificity(
    scores: np.ndarray, y: np.ndarray, target_specificity: float = 0.90
) -> float:
    neg_scores = scores[y == 0]
    if neg_scores.size == 0:
        return 0.5
    return float(np.quantile(neg_scores, target_specificity))


def compute_metric_bundle(
    scores: np.ndarray,
    y: np.ndarray,
    threshold: float = 0.42,
    weights: np.ndarray | None = None,
) -> MetricBundle:
    """Compute the full panel of discrimination, calibration, and PPV metrics."""
    w = np.ones_like(y, dtype=np.float64) if weights is None else np.clip(weights, 0.0, np.inf)
    w_sum = float(np.sum(w))
    ev_rate = float(np.sum(w * y) / w_sum) if w_sum > 0 else 0.0
    cal_int, cal_slope = weighted_calibration(scores, y, weights)
    return MetricBundle(
        auroc=round(weighted_auroc(scores, y, weights), 6),
        calibration_slope=round(cal_slope, 6),
        calibration_intercept=round(cal_int, 6),
        brier=round(weighted_brier(scores, y, weights), 6),
        ppv=round(weighted_ppv(scores, y, threshold=threshold, weights=weights), 6),
        event_rate=round(ev_rate, 6),
    )


def extract_metric(bundle: MetricBundle, metric: str) -> float:
    return float(getattr(bundle, metric))


def compute_single_metric(
    scores: np.ndarray,
    y: np.ndarray,
    metric: str,
    threshold: float = 0.42,
    weights: np.ndarray | None = None,
) -> float:
    if metric == "auroc":
        return weighted_auroc(scores, y, weights)
    if metric == "brier":
        return weighted_brier(scores, y, weights)
    if metric == "ppv":
        return weighted_ppv(scores, y, threshold=threshold, weights=weights)
    cal_int, cal_slope = weighted_calibration(scores, y, weights)
    if metric == "calibration_slope":
        return cal_slope
    if metric == "calibration_intercept":
        return cal_int
    raise ValueError(f"Unsupported metric: {metric}")


__all__ = [
    "_expit",
    "_logit",
    "compute_metric_bundle",
    "compute_single_metric",
    "extract_metric",
    "threshold_for_specificity",
    "weighted_auroc",
    "weighted_brier",
    "weighted_calibration",
    "weighted_ppv",
]
