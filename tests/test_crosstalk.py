"""Unit and statistical verification tests for Crosstalk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from crosstalk.api.app import app
from crosstalk.elaia import analyze_elaia_dataframe, make_synthetic_elaia_dry_run
from crosstalk.estimators import (
    compute_mde,
    compute_shapley_attribution,
    estimate_interaction,
    estimate_rd_diagnostic,
    evaluate_retraining_gate,
    simulate_eprocess_vs_fixed,
    weighted_auroc,
)
from crosstalk.interop import CDSFeedbackStore, export_seismometer_bundle
from crosstalk.reports import render_audit_memo
from crosstalk.schemas import CDSHooksFeedbackRequest
from crosstalk.sim import export_meds_parquet, load_scenario_configs, simulate


def test_weighted_auroc_matches_unweighted_and_ties() -> None:
    scores = np.array([0.1, 0.4, 0.4, 0.8, 0.9])
    y = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    a_unw = weighted_auroc(scores, y)
    a_w = weighted_auroc(scores, y, weights=np.ones_like(y))
    assert np.isclose(a_unw, a_w, atol=1e-10)
    assert np.isclose(a_unw, 11.0 / 12.0, atol=1e-10)


def test_null_adherence_has_exact_zero_oracle_delta() -> None:
    cfg = load_scenario_configs()["null_check"].model_copy(update={"n_patients": 1500, "seed": 42})
    cohort = simulate(cfg)
    assert cohort.oracle.delta_app["auroc"] == 0.0
    assert cohort.oracle.delta_true["auroc"] == 0.0
    res = estimate_interaction(cohort, metric="auroc", estimator="aipw", n_bootstrap=120, seed=42)
    assert res.ci_low <= 0.0 <= res.ci_high


def test_treatment_core_produces_nonzero_negative_apparent_interaction() -> None:
    cfg = load_scenario_configs()["treatment_core"].model_copy(
        update={"n_patients": 2200, "seed": 77}
    )
    cohort = simulate(cfg)
    assert cohort.oracle.delta_app["auroc"] < -0.015
    assert abs(cohort.oracle.delta_true["auroc"]) < 0.02
    assert cohort.oracle.n_prevented_events > 0


def test_retraining_gate_holds_on_false_drift_and_fires_on_true_drift() -> None:
    configs = load_scenario_configs()
    trap_cohort = simulate(configs["false_drift_gate_trap"].model_copy(update={"seed": 20261228}))
    trap_res = estimate_interaction(trap_cohort, estimator="aipw", n_bootstrap=150, seed=20261228)
    trap_gate, _ = evaluate_retraining_gate(trap_res, seed=20261228)
    assert trap_gate.status in ("do_not_retrain", "insufficient_evidence")
    assert trap_gate.status != "retrain_recommended"

    drift_cohort = simulate(
        configs["true_drift_plus_interaction"].model_copy(update={"seed": 20261228})
    )
    drift_res = estimate_interaction(drift_cohort, estimator="aipw", n_bootstrap=150, seed=20261228)
    drift_gate, _ = evaluate_retraining_gate(drift_res, seed=20261228)
    assert drift_gate.status == "retrain_recommended"


def test_deterministic_threshold_flags_positivity_and_rd_recovers_sign() -> None:
    cfg = load_scenario_configs()["deterministic_positivity_fail"].model_copy(update={"seed": 11})
    cohort = simulate(cfg)
    res = estimate_interaction(cohort, estimator="aipw", n_bootstrap=100, seed=11)
    assert res.overlap_diagnostics.positivity_warning is True
    rd = estimate_rd_diagnostic(cohort)
    assert rd.oracle_local_jump is not None
    assert rd.oracle_local_jump < 0.0
    assert rd.tau_local_effect < 0.05


def test_eprocess_controls_false_alarms_better_than_fixed_looks() -> None:
    out = simulate_eprocess_vs_fixed(n_trials=120, n_looks=12, n_per_look=100, seed=99)
    assert out["eprocess_false_alarm_rate"] <= out["fixed_false_alarm_rate"]
    assert out["eprocess_false_alarm_rate"] <= 0.12


def test_shapley_efficiency_identity() -> None:
    cfg = load_scenario_configs()["multi_channel_stress"].model_copy(
        update={"n_patients": 1200, "seed": 5}
    )
    shap = compute_shapley_attribution(cfg, metric="auroc")
    total_shap = shap.shapley_app["model_a_aki_alert"] + shap.shapley_app["model_c_sepsis_alert"]
    assert np.isclose(total_shap, shap.total_shift_app, atol=1e-5)


def test_meds_and_seismometer_exports(tmp_path: Path) -> None:
    cfg = load_scenario_configs()["treatment_core"].model_copy(
        update={"n_patients": 400, "seed": 3}
    )
    cohort = simulate(cfg)
    res = estimate_interaction(cohort, estimator="aipw", n_bootstrap=80, seed=3)
    gate, _ = evaluate_retraining_gate(res, seed=3)

    meds_path = export_meds_parquet(cohort, tmp_path / "meds.parquet", max_subjects=120)
    tbl = pq.read_table(meds_path)
    assert tbl.column_names == ["subject_id", "time", "code", "numeric_value", "text_value"]
    assert tbl.num_rows > 120

    seis = export_seismometer_bundle(cohort, res, gate, tmp_path / "seis")
    assert Path(seis["predictions_path"]).exists()
    assert Path(seis["events_path"]).exists()
    assert Path(seis["usage_config_path"]).exists()

    memo = render_audit_memo("treatment_core", res, gate)
    assert memo.all_numbers_traced is True
    assert memo.llm_used is False


def test_elaia_guardrail_rejects_post_randomization_columns() -> None:
    df = make_synthetic_elaia_dry_run(n_patients=1200, seed=19)
    res = analyze_elaia_dataframe(df, is_synthetic_dry_run=True, n_bootstrap=80, seed=19)
    assert res.is_synthetic_dry_run is True
    assert "cumulative_alert_count" in res.rejected_post_rand_columns
    assert "aki_duration_hours" in res.rejected_post_rand_columns
    assert "time_to_death_days" in res.rejected_post_rand_columns
    assert "cumulative_alert_count" not in res.used_pre_rand_columns


def test_mde_elaia_scale_reasonable() -> None:
    mde = compute_mde(6030, 0.09)
    assert 0.015 <= mde.mde_auroc <= 0.085


def test_cds_hooks_store_tracks_ignored_cards_manski_bounds() -> None:
    store = CDSFeedbackStore(initial_cards_issued=10)
    payload = CDSHooksFeedbackRequest.model_validate(
        {
            "feedback": [
                {
                    "card": "card-1",
                    "outcome": "accepted",
                    "acceptedSuggestions": [{"id": "sug-1"}],
                    "outcomeTimestamp": "2026-12-28T19:00:00Z",
                },
                {
                    "card": "card-2",
                    "outcome": "overridden",
                    "overrideReason": {
                        "reason": {"code": "contraindicated", "display": "Contraindicated"},
                        "userComment": "Sensitive comment never logged",
                    },
                    "outcomeTimestamp": "2026-12-28T19:02:00Z",
                },
            ]
        }
    )
    summary = store.ingest_feedback("aki-alert-monitor", payload)
    assert summary.cards_accepted == 1
    assert summary.cards_overridden == 1
    assert summary.cards_ignored_missing == 8
    assert summary.observed_acceptance_rate == 0.5
    assert summary.lower_bound_acceptance_rate == 0.1
    assert summary.upper_bound_acceptance_rate == 0.9


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    d = client.get("/cds-services")
    assert d.status_code == 200
    assert d.json()["services"][0]["id"] == "aki-alert-monitor"

    bad = client.post(
        "/cds-services/../bad/feedback",
        json={
            "feedback": [
                {"card": "x", "outcome": "accepted", "outcomeTimestamp": "2026-12-28T00:00:00Z"}
            ]
        },
    )
    assert bad.status_code in (400, 404, 405)

    live = client.post(
        "/api/simulate",
        json={"n_patients": 450, "n_bootstrap": 50, "p_adherence": 0.70, "seed": 123},
    )
    assert live.status_code == 200
    body = live.json()
    assert "oracle" in body and "estimators" in body and "gate" in body
    assert body["memo"]["all_numbers_traced"] is True


@pytest.mark.slow
def test_null_coverage_30_seeds_meets_target() -> None:
    cfg = load_scenario_configs()["null_check"]
    hits = 0
    for s in range(30):
        coh = simulate(cfg.model_copy(update={"n_patients": 1200, "seed": 700 + s * 11}))
        res = estimate_interaction(coh, estimator="aipw", n_bootstrap=100, seed=700 + s)
        if res.ci_low <= 0.0 <= res.ci_high:
            hits += 1
    assert hits / 30.0 >= 0.87
