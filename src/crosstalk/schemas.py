"""Typed Pydantic v2 contracts for full provenance across Crosstalk.

Every metric displayed in reports, API responses, audit memos, and the 3D
Causal Observatory traces back to one of these typed, hashed objects.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MetricName = Literal["auroc", "calibration_slope", "calibration_intercept", "brier", "ppv"]
EstimatorName = Literal["naive", "ipw", "aipw", "oracle"]
GateStatus = Literal[
    "do_not_retrain",
    "retrain_recommended",
    "review_positivity",
    "insufficient_evidence",
]


def compute_provenance_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a JSON-serializable payload."""
    canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class CrosstalkBase(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class SimulationConfig(CrosstalkBase):
    """Versioned parameters for the longitudinal multi-channel causal simulator."""

    scenario_name: str = "custom"
    description: str = ""
    n_patients: int = Field(default=3000, ge=200, le=50000)
    n_windows: int = Field(default=12, ge=3, le=48)
    n_providers: int = Field(default=24, ge=4, le=200)
    seed: int = Field(default=20261228, ge=0)

    # Alert & adherence parameters
    p_adherence: float = Field(default=0.65, ge=0.0, le=1.0)
    threshold_a: float = Field(default=0.50, ge=0.05, le=0.95)
    threshold_b: float = Field(default=0.42, ge=0.05, le=0.95)
    threshold_c: float = Field(default=0.55, ge=0.05, le=0.95)
    deterministic_alert: bool = False
    alert_noise_sd: float = Field(default=0.18, ge=0.005, le=1.0)
    deployment_confounding: float = Field(default=0.65, ge=0.0, le=3.0)
    deployment_prob_base: float = Field(default=0.50, ge=0.10, le=0.90)

    # Channel strengths (all 5 channels)
    treatment_effect_outcome: float = Field(default=-1.60, ge=-4.0, le=1.5)
    treatment_effect_lab: float = Field(default=-0.70, ge=-2.5, le=1.0)
    fatigue_strength: float = Field(default=0.0, ge=0.0, le=2.0)
    capacity_strength: float = Field(default=0.0, ge=0.0, le=2.0)
    score_chain_strength: float = Field(default=0.0, ge=0.0, le=2.0)
    doc_drift_strength: float = Field(default=0.0, ge=0.0, le=2.0)

    # Optional real drift in Model B's relationship to untreated mortality
    true_drift_b: float = Field(default=0.0, ge=0.0, le=3.0)

    # Concurrent Model C (sepsis escalation)
    include_model_c: bool = True
    treatment_effect_c_outcome: float = Field(default=-0.85, ge=-3.0, le=1.0)
    p_adherence_c: float = Field(default=0.55, ge=0.0, le=1.0)

    # Capacity pool (patients per window before contention begins)
    icu_capacity_fraction: float = Field(default=0.22, ge=0.05, le=1.0)


class MetricBundle(CrosstalkBase):
    auroc: float
    calibration_slope: float
    calibration_intercept: float
    brier: float
    ppv: float
    event_rate: float


class OracleContrast(CrosstalkBase):
    """Exact ground-truth interaction contrasts computed via Common Random Numbers."""

    metric_g_on: MetricBundle
    metric_g_off: MetricBundle
    metric_g_on_untreated: MetricBundle
    metric_g_off_untreated: MetricBundle
    metric_g_off_clean: MetricBundle
    delta_app: dict[str, float]
    delta_true: dict[str, float]
    mean_adherence_a: float
    mean_adherence_b: float
    alert_rate_a: float
    alert_rate_c: float
    fatigue_mean: float
    capacity_overflow_rate: float
    sutva_violation_risk: bool
    n_prevented_events: int
    n_patients: int


class OverlapDiagnostics(CrosstalkBase):
    propensity_min: float
    propensity_max: float
    propensity_p05: float
    propensity_p95: float
    ess_treated: float
    ess_control: float
    ess_fraction_min: float
    extreme_weight_fraction: float
    positivity_warning: bool
    sutva_violation_risk: bool
    warning_messages: list[str] = Field(default_factory=list)


class InteractionResult(CrosstalkBase):
    """Primary typed output for any model-to-model causal interaction estimate."""

    model_a: str = "model_a_aki_alert"
    model_b: str = "model_b_mortality_14d"
    metric: MetricName = "auroc"
    estimator: EstimatorName = "aipw"
    nuisance_backend: str = "logistic"
    delta_app_estimate: float
    ci_low: float
    ci_high: float
    se_bootstrap: float
    se_influence_fn: float | None = None
    ci_if_low: float | None = None
    ci_if_high: float | None = None
    p_value: float
    metric_g_on: float
    metric_g_off: float
    naive_observed_shift: float
    delta_true_estimate: float | None = None
    oracle_delta_app: float | None = None
    oracle_delta_true: float | None = None
    bias_vs_oracle: float | None = None
    covers_oracle: bool | None = None
    n_patients: int
    n_bootstrap: int
    seed: int
    overlap_diagnostics: OverlapDiagnostics
    provenance_hash: str
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    disclaimer: str = "Research software only. Not a medical device. Not for clinical use."


class RDResult(CrosstalkBase):
    """Regression Discontinuity local-linear diagnostic at Model A's threshold τ_A."""

    threshold: float
    bandwidth: float
    tau_local_effect: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    n_left: int
    n_right: int
    density_ratio_right_left: float
    density_check_ok: bool
    covariate_balance_smd: dict[str, float]
    oracle_local_jump: float | None = None
    bins: list[dict[str, float]] = Field(default_factory=list)


class MDEResult(CrosstalkBase):
    n_patients: int
    event_rate: float
    alpha: float
    power: float
    mde_auroc: float
    observed_delta: float | None = None
    tost_margin: float = 0.05
    tost_p_value: float | None = None
    equivalent_within_margin: bool | None = None
    interpretation: str


class EProcessPoint(CrosstalkBase):
    look: int
    n_cumulative: int
    residual_drift: float
    e_value: float
    log_e_value: float
    fixed_z_stat: float
    fixed_triggered: bool
    eprocess_triggered: bool
    cs_low: float
    cs_high: float


class RetrainingGateDecision(CrosstalkBase):
    policy_id: str
    status: GateStatus
    rationale: str
    observed_auroc_drop: float
    attributed_delta_app: float
    residual_drift: float
    residual_ci_low: float
    residual_ci_high: float
    e_value_final: float
    e_threshold: float
    fixed_sample_would_fire: bool
    eprocess_fires: bool
    positivity_warning: bool
    provenance_hash: str


class ShapleyAttribution(CrosstalkBase):
    target_model: str = "model_b_mortality_14d"
    metric: MetricName = "auroc"
    coalition_values_app: dict[str, float]
    coalition_values_true: dict[str, float]
    shapley_app: dict[str, float]
    shapley_true: dict[str, float]
    total_shift_app: float
    total_shift_true: float
    additivity_gap_app: float
    provenance_hash: str


class ELAIAArmMetrics(CrosstalkBase):
    arm: Literal["alert", "usual_care"]
    n: int
    deaths: int
    death_rate: float
    auroc: float
    auroc_ci_low: float
    auroc_ci_high: float
    calibration_slope: float
    calibration_intercept: float
    brier: float
    ppv_at_90spec: float


class ELAIAResult(CrosstalkBase):
    dataset_name: str
    is_synthetic_dry_run: bool
    data_status_label: str
    pre_reg_hash: str
    rejected_post_rand_columns: list[str]
    used_pre_rand_columns: list[str]
    n_total: int
    alert_metrics: ELAIAArmMetrics
    usual_care_metrics: ELAIAArmMetrics
    delta_app_auroc: float
    delta_app_ci_low: float
    delta_app_ci_high: float
    delta_calibration_slope: float
    delta_ppv: float
    observational_aipw_check: float
    observational_aipw_ci_low: float
    observational_aipw_ci_high: float
    rct_recovered_by_aipw: bool
    hospital_strata: list[dict[str, Any]]
    mde_result: MDEResult
    framing_recommendation: str
    disclaimer: str = "Research software only. Not a medical device. Not for clinical use."


# ---------------------------------------------------------------------------
# HL7 CDS Hooks v2.0.1 feedback contract
# ---------------------------------------------------------------------------


class FHIRCoding(CrosstalkBase):
    system: str = "http://example.org/cds-services/fhir/CodeSystem/override-reasons"
    code: str = Field(min_length=1, max_length=64)
    display: str = Field(default="", max_length=160)


class CDSOverrideReason(CrosstalkBase):
    reason: FHIRCoding | None = None
    userComment: str | None = Field(default=None, max_length=500)


class CDSAcceptedSuggestion(CrosstalkBase):
    id: str = Field(min_length=1, max_length=128)


class CDSFeedbackItem(CrosstalkBase):
    card: str = Field(min_length=1, max_length=128)
    outcome: Literal["accepted", "overridden"]
    acceptedSuggestions: list[CDSAcceptedSuggestion] | None = None
    overrideReason: CDSOverrideReason | None = None
    outcomeTimestamp: str = Field(min_length=8, max_length=64)


class CDSHooksFeedbackRequest(CrosstalkBase):
    feedback: list[CDSFeedbackItem] = Field(min_length=1, max_length=200)


class CDSAdherenceSummary(CrosstalkBase):
    service_id: str
    cards_issued: int
    cards_accepted: int
    cards_overridden: int
    cards_ignored_missing: int
    observed_acceptance_rate: float | None
    lower_bound_acceptance_rate: float | None
    upper_bound_acceptance_rate: float | None
    override_reason_counts: dict[str, int]


class AuditMemo(CrosstalkBase):
    memo_id: str
    scenario_name: str
    provenance_hash: str
    markdown: str
    referenced_numbers: dict[str, float | int | str]
    all_numbers_traced: bool
    llm_used: bool = False
    disclaimer: str = "Research software only. Not a medical device. Not for clinical use."
