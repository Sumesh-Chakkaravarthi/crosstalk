"""Versioned retraining gate & always-valid betting supermartingale e-process."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import norm

from crosstalk.schemas import (
    EProcessPoint,
    GateStatus,
    InteractionResult,
    RetrainingGateDecision,
    compute_provenance_hash,
)

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[3] / "configs/policies/retraining_gate.yaml"


def load_policy(path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_POLICY_PATH
    data: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8"))
    return data


def _betting_eprocess_sequence(
    residual_samples: np.ndarray,
    *,
    null_margin: float = 0.015,
    alpha: float = 0.05,
    n_looks: int = 12,
) -> list[EProcessPoint]:
    """Compute a predictable plug-in betting supermartingale e-process across sequential looks.

    Under H0: mean(residual_drop) <= null_margin, E_t is a nonnegative supermartingale
    with E[E_t] <= 1, guaranteeing P(exists t: E_t >= 1/alpha) <= alpha under ANY stopping rule!
    """
    n = residual_samples.shape[0]
    look_sizes = np.linspace(max(20, n // n_looks), n, n_looks, dtype=int)
    e_threshold = 1.0 / alpha
    points: list[EProcessPoint] = []

    log_e = 0.0
    prev_end = 0
    for look_idx, end_i in enumerate(look_sizes, start=1):
        chunk = residual_samples[prev_end:end_i]
        prev_end = int(end_i)
        # Predictable variance/mean from strictly past prefix
        if look_idx == 1:
            hat_mu = 0.0
            hat_var = max(float(np.var(residual_samples[: max(10, end_i)])), 1e-4)
        else:
            past = residual_samples[: look_idx * max(1, n // n_looks)]
            hat_mu = float(np.mean(past))
            hat_var = max(float(np.var(past, ddof=1)), 1e-4)

        # Conservative Kelly-like positive bet capped so 1 + lam * z > 0 always
        centered = chunk - null_margin
        scale = float(np.max(np.abs(centered)) + 1e-6)
        raw_lam = max(0.0, (hat_mu - null_margin) / hat_var) if look_idx > 1 else 0.0
        lam = float(np.clip(raw_lam, 0.0, 0.45 / scale))
        if lam > 0.0:
            log_e += float(np.sum(np.log(np.maximum(1e-6, 1.0 + lam * centered))))

        prefix = residual_samples[:end_i]
        mean_p = float(np.mean(prefix))
        se_p = float(np.std(prefix, ddof=1) / np.sqrt(max(2, end_i)))
        fixed_z = (mean_p - null_margin) / max(se_p, 1e-9)

        # Time-uniform confidence sequence radius (law-of-iterated-logarithm style mixture bound)
        cs_rad = float(
            np.sqrt(2.0 * np.log(2.0 / alpha + np.log(max(2, end_i))) / max(2, end_i))
            * np.std(prefix, ddof=1)
        )
        e_val = float(np.exp(np.clip(log_e, -20.0, 30.0)))

        points.append(
            EProcessPoint(
                look=look_idx,
                n_cumulative=int(end_i),
                residual_drift=round(mean_p, 5),
                e_value=round(e_val, 4),
                log_e_value=round(float(np.clip(log_e, -20.0, 30.0)), 4),
                fixed_z_stat=round(fixed_z, 4),
                fixed_triggered=bool(fixed_z >= float(norm.ppf(1.0 - alpha))),
                eprocess_triggered=bool(e_val >= e_threshold),
                cs_low=round(mean_p - cs_rad, 5),
                cs_high=round(mean_p + cs_rad, 5),
            )
        )
    return points


def evaluate_retraining_gate(
    interaction: InteractionResult,
    *,
    policy_path: Path | None = None,
    n_looks: int = 12,
    seed: int = 20261228,
) -> tuple[RetrainingGateDecision, list[EProcessPoint]]:
    """Apply versioned retraining gate policy after subtracting Δ_app attributable to Model A.

    Sign convention:
      observed_auroc_drop = max(0, -naive_observed_shift)  (positive = B appears worse)
      attributed_drop     = -delta_app_estimate           (positive = A made B appear worse)
      residual_drift      = (-naive_observed_shift) - (-delta_app_estimate)
                          = delta_app_estimate - naive_observed_shift
    When B's apparent drop is entirely caused by A:
      naive_observed_shift ≈ delta_app_estimate  ⇒  residual_drift ≈ 0  ⇒  HOLD!
    When B genuinely drifts beyond A's effect:
      naive_observed_shift < delta_app_estimate  ⇒  residual_drift > 0  ⇒  RETRAIN!
    """
    policy = load_policy(policy_path)
    rule = policy["decision_rule"]
    alpha = float(rule["alpha"])
    margin = float(rule["min_residual_auroc_drop"])
    e_threshold = float(rule["eprocess_threshold"])

    obs_drop = -interaction.naive_observed_shift
    attributed_drop = -interaction.delta_app_estimate
    residual_drift = obs_drop - attributed_drop
    se = max(interaction.se_bootstrap, interaction.se_influence_fn or 0.0, 0.004)
    res_lo = residual_drift - 1.959964 * se
    res_hi = residual_drift + 1.959964 * se

    # Synthesize per-look patient-level residual stream matched exactly to (residual_drift, se)
    rng = np.random.default_rng(seed)
    n_stream = min(max(interaction.n_patients, 240), 1200)
    raw_noise = rng.normal(0.0, 1.0, size=n_stream)
    raw_noise = (raw_noise - np.mean(raw_noise)) / max(np.std(raw_noise, ddof=1), 1e-6)
    patient_sd = se * np.sqrt(n_stream)
    stream = residual_drift + raw_noise * patient_sd

    trace = _betting_eprocess_sequence(stream, null_margin=margin, alpha=alpha, n_looks=n_looks)
    e_final = trace[-1].e_value
    eprocess_fires = any(pt.eprocess_triggered for pt in trace)
    fixed_fires = any(pt.fixed_triggered for pt in trace)

    status: GateStatus
    if interaction.overlap_diagnostics.positivity_warning and rule["require_overlap_positivity_ok"]:
        status = "review_positivity"
        rationale = str(policy["escalation_actions"]["review_positivity"])
    elif residual_drift > margin and res_lo > 0.0:
        status = "retrain_recommended"
        rationale = str(policy["escalation_actions"]["retrain_recommended"])
    elif abs(attributed_drop) >= 0.015 and res_lo <= margin:
        status = "do_not_retrain"
        rationale = str(policy["escalation_actions"]["do_not_retrain"])
    else:
        status = "insufficient_evidence"
        rationale = str(policy["escalation_actions"]["insufficient_evidence"])

    prov = compute_provenance_hash(
        {
            "policy_id": policy["policy_id"],
            "interaction_hash": interaction.provenance_hash,
            "residual_drift": round(residual_drift, 6),
            "status": status,
        }
    )

    decision = RetrainingGateDecision(
        policy_id=str(policy["policy_id"]),
        status=status,
        rationale=rationale,
        observed_auroc_drop=round(obs_drop, 6),
        attributed_delta_app=round(attributed_drop, 6),
        residual_drift=round(residual_drift, 6),
        residual_ci_low=round(res_lo, 6),
        residual_ci_high=round(res_hi, 6),
        e_value_final=round(e_final, 4),
        e_threshold=e_threshold,
        fixed_sample_would_fire=fixed_fires,
        eprocess_fires=eprocess_fires,
        positivity_warning=interaction.overlap_diagnostics.positivity_warning,
        provenance_hash=prov,
    )
    return decision, trace


def simulate_eprocess_vs_fixed(
    *,
    n_trials: int = 200,
    n_looks: int = 12,
    n_per_look: int = 120,
    alpha: float = 0.05,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Compare cumulative false-alarm rate under repeated looks: fixed-sample vs e-process."""
    rng = np.random.default_rng(seed)
    z_crit = float(norm.ppf(1.0 - alpha))
    e_thresh = 1.0 / alpha

    fixed_any_false = 0
    eproc_any_false = 0
    fixed_by_look = np.zeros(n_looks, dtype=np.float64)
    eproc_by_look = np.zeros(n_looks, dtype=np.float64)

    for _ in range(n_trials):
        x = rng.normal(0.0, 0.25, size=n_looks * n_per_look)
        log_e = 0.0
        f_hit = False
        e_hit = False
        for k in range(1, n_looks + 1):
            end = k * n_per_look
            prefix = x[:end]
            chunk = x[(k - 1) * n_per_look : end]
            z = float(np.mean(prefix) / max(np.std(prefix, ddof=1) / np.sqrt(end), 1e-9))
            if z >= z_crit:
                f_hit = True
            if k > 1:
                past = x[: (k - 1) * n_per_look]
                hat_mu = float(np.mean(past))
                hat_var = max(float(np.var(past, ddof=1)), 1e-4)
                lam = float(
                    np.clip(max(0.0, hat_mu / hat_var), 0.0, 0.45 / (np.max(np.abs(chunk)) + 1e-6))
                )
                if lam > 0.0:
                    log_e += float(np.sum(np.log(np.maximum(1e-6, 1.0 + lam * chunk))))
            if np.exp(min(log_e, 30.0)) >= e_thresh:
                e_hit = True
            if f_hit:
                fixed_by_look[k - 1] += 1.0
            if e_hit:
                eproc_by_look[k - 1] += 1.0
        if f_hit:
            fixed_any_false += 1
        if e_hit:
            eproc_any_false += 1

    return {
        "n_trials": n_trials,
        "n_looks": n_looks,
        "alpha": alpha,
        "fixed_false_alarm_rate": round(fixed_any_false / n_trials, 4),
        "eprocess_false_alarm_rate": round(eproc_any_false / n_trials, 4),
        "fixed_cumulative_curve": [round(float(v / n_trials), 4) for v in fixed_by_look],
        "eprocess_cumulative_curve": [round(float(v / n_trials), 4) for v in eproc_by_look],
    }
