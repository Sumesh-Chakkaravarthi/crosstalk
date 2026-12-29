"""Causal interaction, RD fallback, power/MDE, e-process gate, and Shapley estimators."""

from crosstalk.estimators.aipw import (
    estimate_all_methods,
    estimate_interaction,
    estimate_interaction_from_arrays,
)
from crosstalk.estimators.gate import evaluate_retraining_gate, simulate_eprocess_vs_fixed
from crosstalk.estimators.metrics import (
    compute_metric_bundle,
    threshold_for_specificity,
    weighted_auroc,
    weighted_brier,
    weighted_calibration,
    weighted_ppv,
)
from crosstalk.estimators.power import compute_mde, mde_surface, tost_equivalence
from crosstalk.estimators.rd import estimate_rd_diagnostic
from crosstalk.estimators.shapley import compute_shapley_attribution

__all__ = [
    "compute_mde",
    "compute_metric_bundle",
    "compute_shapley_attribution",
    "estimate_all_methods",
    "estimate_interaction",
    "estimate_interaction_from_arrays",
    "estimate_rd_diagnostic",
    "evaluate_retraining_gate",
    "mde_surface",
    "simulate_eprocess_vs_fixed",
    "threshold_for_specificity",
    "tost_equivalence",
    "weighted_auroc",
    "weighted_brier",
    "weighted_calibration",
    "weighted_ppv",
]
