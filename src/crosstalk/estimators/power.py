"""Power, Minimum Detectable Effect (MDE), and TOST equivalence testing for AUROC deltas."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from crosstalk.schemas import MDEResult


def _approx_auroc_diff_se(n_total: int, event_rate: float, auroc_ref: float = 0.78) -> float:
    """Hanley-McNeil analytical SE approximation for a two-arm AUROC difference."""
    n_arm = max(20.0, n_total / 2.0)
    p = float(np.clip(event_rate, 0.01, 0.99))
    n1 = max(5.0, n_arm * p)
    n0 = max(5.0, n_arm * (1.0 - p))
    a = float(np.clip(auroc_ref, 0.55, 0.95))
    q1 = a / (2.0 - a)
    q2 = (2.0 * a * a) / (1.0 + a)
    var_arm = (a * (1.0 - a) + (n1 - 1.0) * (q1 - a * a) + (n0 - 1.0) * (q2 - a * a)) / (n1 * n0)
    return float(np.sqrt(max(1e-10, 2.0 * var_arm)))


def tost_equivalence(
    delta_hat: float,
    se: float,
    margin: float = 0.05,
    alpha: float = 0.05,
) -> tuple[float, bool]:
    """Two One-Sided Tests (TOST) equivalence test for |Δ| < margin."""
    se_safe = max(se, 1e-9)
    p_lower = float(norm.sf((delta_hat + margin) / se_safe))
    p_upper = float(norm.cdf((delta_hat - margin) / se_safe))
    p_tost = max(p_lower, p_upper)
    return round(p_tost, 6), bool(p_tost < alpha)


def compute_mde(
    n_patients: int,
    event_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    auroc_ref: float = 0.78,
    observed_delta: float | None = None,
    observed_se: float | None = None,
    tost_margin: float = 0.05,
) -> MDEResult:
    """Compute MDE (80% power, two-sided alpha=0.05) and optional TOST equivalence check."""
    se = (
        observed_se
        if (observed_se is not None and observed_se > 0)
        else _approx_auroc_diff_se(n_patients, event_rate, auroc_ref=auroc_ref)
    )
    z_crit = float(norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power))
    mde = z_crit * se

    tost_p: float | None = None
    eq_ok: bool | None = None
    if observed_delta is not None:
        tost_p, eq_ok = tost_equivalence(observed_delta, se, margin=tost_margin, alpha=alpha)

    interp = (
        f"With n = {n_patients:,} and event rate {event_rate:.1%}, this design has "
        f"{power:.0%} power to detect AUROC interactions ≥ ±{mde:.3f} (two-sided α={alpha:.2f})."
    )
    if eq_ok is True:
        interp += f" TOST rejects interactions ≥ ±{tost_margin:.2f} (p={tost_p:.4f})."
    elif observed_delta is not None and abs(observed_delta) < mde:
        interp += " Observed contrast is below the MDE; report honestly as not detectable at N."

    return MDEResult(
        n_patients=n_patients,
        event_rate=round(event_rate, 4),
        alpha=alpha,
        power=power,
        mde_auroc=round(mde, 4),
        observed_delta=round(observed_delta, 4) if observed_delta is not None else None,
        tost_margin=tost_margin,
        tost_p_value=tost_p,
        equivalent_within_margin=eq_ok,
        interpretation=interp,
    )


def mde_surface(
    n_grid: list[int] | None = None,
    rate_grid: list[float] | None = None,
    auroc_ref: float = 0.78,
) -> dict[str, Any]:
    """Generate 3D Power/MDE landscape matrix for visualization."""
    ns = n_grid or [500, 1000, 2000, 3500, 5060, 6030, 8500, 12000]
    rates = rate_grid or [0.03, 0.05, 0.09, 0.14, 0.20, 0.28, 0.36]
    z_mde: list[list[float]] = []
    for r in rates:
        row: list[float] = []
        for n in ns:
            row.append(compute_mde(n, r, auroc_ref=auroc_ref).mde_auroc)
        z_mde.append(row)
    return {
        "n_grid": ns,
        "rate_grid": rates,
        "mde_matrix": z_mde,
        "benchmarks": [
            {
                "label": "ELAIA-1 (NCT02753751)",
                "n": 6030,
                "event_rate": 0.09,
                "mde": compute_mde(6030, 0.09).mde_auroc,
            },
            {
                "label": "ELAIA-2 (NCT02771977)",
                "n": 5060,
                "event_rate": 0.09,
                "mde": compute_mde(5060, 0.09).mde_auroc,
            },
        ],
    }
