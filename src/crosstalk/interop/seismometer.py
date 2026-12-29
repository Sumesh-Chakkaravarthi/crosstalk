"""Epic Seismometer v0.6.0-compatible exporter (predictions.parquet, events.parquet, usage_config.yml).

Demonstrates the exact difference between Seismometer's single-model view
and Crosstalk's interaction-adjusted view on identical simulated cohorts.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import yaml

from crosstalk.schemas import InteractionResult, RetrainingGateDecision

if TYPE_CHECKING:
    from crosstalk.sim.simulator import SimulatedCohort


def export_seismometer_bundle(
    cohort: SimulatedCohort,
    interaction: InteractionResult,
    gate: RetrainingGateDecision,
    output_dir: Path,
) -> dict[str, Any]:
    """Write Seismometer v0.6.0-compatible Parquet files, usage_config.yml, and comparison JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n = cohort.config.n_patients
    base_time = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    scoring_times = [base_time + timedelta(hours=4 * (i % 72)) for i in range(n)]

    preds = pd.DataFrame(
        {
            "patient_nbr": [f"P{i + 1:06d}" for i in range(n)],
            "encounter_id": [f"E{i + 1:06d}" for i in range(n)],
            "ScoringTime": scoring_times,
            "ModelB_Mortality_Score": cohort.score_b_obs,
            "ModelA_AKI_Score": cohort.score_a_obs,
            "ModelA_Alert_Arm": cohort.d_obs.astype(int),
            "age_z": cohort.features[:, 0],
            "comorbidity_z": cohort.features[:, 1],
            "icu_cohort": cohort.features[:, 3].astype(int),
            "Mortality_14d": cohort.y_obs.astype(int),
        }
    )

    events_rows: list[dict[str, Any]] = []
    for i in range(n):
        t0 = scoring_times[i]
        events_rows.append(
            {
                "patient_nbr": f"P{i + 1:06d}",
                "encounter_id": f"E{i + 1:06d}",
                "Type": "Mortality_14d",
                "EventTime": t0 + timedelta(days=14),
                "Value": float(cohort.y_obs[i]),
            }
        )
        if cohort.alert_a_obs[i] > 0.5:
            events_rows.append(
                {
                    "patient_nbr": f"P{i + 1:06d}",
                    "encounter_id": f"E{i + 1:06d}",
                    "Type": "ModelA_AKI_Alert",
                    "EventTime": t0 + timedelta(minutes=15),
                    "Value": 1.0 if cohort.treat_a_obs[i] > 0.5 else 0.0,
                }
            )
    events = pd.DataFrame(events_rows)

    preds_path = output_dir / "predictions.parquet"
    events_path = output_dir / "events.parquet"
    preds.to_parquet(preds_path, index=False)
    events.to_parquet(events_path, index=False)

    usage_cfg = {
        "data_usage": {
            "entity_id": "patient_nbr",
            "context_id": "encounter_id",
            "primary_output": "ModelB_Mortality_Score",
            "primary_target": "Mortality_14d",
            "predict_time": "ScoringTime",
            "features": ["age_z", "comorbidity_z", "ModelA_AKI_Score"],
            "cohorts": [
                {"source": "icu_cohort", "display_name": "ICU Admission"},
                {"source": "ModelA_Alert_Arm", "display_name": "Model A Deployed Arm"},
            ],
            "event_table": {
                "type": "Type",
                "time": "EventTime",
                "value": "Value",
            },
        },
        "crosstalk_extension": {
            "provenance_hash": interaction.provenance_hash,
            "naive_observed_shift_auroc": interaction.naive_observed_shift,
            "aipw_delta_app_auroc": interaction.delta_app_estimate,
            "aipw_ci_95": [interaction.ci_low, interaction.ci_high],
            "retraining_gate_status": gate.status,
            "disclaimer": "Research software only. Not a medical device.",
        },
    }
    cfg_path = output_dir / "usage_config.yml"
    cfg_path.write_text(yaml.safe_dump(usage_cfg, sort_keys=False), encoding="utf-8")

    return {
        "predictions_path": str(preds_path),
        "events_path": str(events_path),
        "usage_config_path": str(cfg_path),
        "n_predictions": int(preds.shape[0]),
        "n_events": int(events.shape[0]),
        "seismometer_single_model_view": {
            "baseline_auroc": cohort.oracle.metric_g_off_untreated.auroc,
            "observed_auroc": round(
                cohort.oracle.metric_g_off_untreated.auroc + interaction.naive_observed_shift, 4
            ),
            "observed_shift": round(interaction.naive_observed_shift, 4),
            "single_model_alarm": bool(interaction.naive_observed_shift < -0.015),
        },
        "crosstalk_interaction_adjusted_view": {
            "attributed_to_model_a": round(interaction.delta_app_estimate, 4),
            "ci_95": [round(interaction.ci_low, 4), round(interaction.ci_high, 4)],
            "residual_true_drift": round(gate.residual_drift, 4),
            "retraining_gate_status": gate.status,
            "rationale": gate.rationale,
        },
    }
