"""Exact 2^K Shapley-value attribution across concurrently deployed upstream models."""

from __future__ import annotations

from crosstalk.schemas import (
    MetricName,
    ShapleyAttribution,
    SimulationConfig,
    compute_provenance_hash,
)


def compute_shapley_attribution(
    config: SimulationConfig,
    *,
    metric: MetricName = "auroc",
) -> ShapleyAttribution:
    """Decompose Model B's Δ_app and Δ_true exactly across {Model A, Model C}.

    Computes all 4 coalition worlds under Common Random Numbers:
      ∅ = (A=off, C=off), {A}, {C}, {A, C}.
    """
    from crosstalk.sim.simulator import simulate_coalition

    coalitions = [
        ("empty", False, False),
        ("A", True, False),
        ("C", False, True),
        ("A+C", True, True),
    ]
    vals_app: dict[str, float] = {}
    vals_true: dict[str, float] = {}
    for label, a_on, c_on in coalitions:
        m_app, m_true = simulate_coalition(config, model_a_on=a_on, model_c_on=c_on)
        vals_app[label] = round(m_app[metric], 6)
        vals_true[label] = round(m_true[metric], 6)

    def _shap_2p(v: dict[str, float]) -> dict[str, float]:
        # Exact 2-player Shapley formula: φ_i = 0.5*(v({i}) - v(∅)) + 0.5*(v({A,C}) - v({-i}))
        phi_a = 0.5 * (v["A"] - v["empty"]) + 0.5 * (v["A+C"] - v["C"])
        phi_c = 0.5 * (v["C"] - v["empty"]) + 0.5 * (v["A+C"] - v["A"])
        return {
            "model_a_aki_alert": round(phi_a, 6),
            "model_c_sepsis_alert": round(phi_c, 6),
        }

    shap_app = _shap_2p(vals_app)
    shap_true = _shap_2p(vals_true)
    total_app = round(vals_app["A+C"] - vals_app["empty"], 6)
    total_true = round(vals_true["A+C"] - vals_true["empty"], 6)
    # Non-additivity interaction gap: v(A+C) - v(A) - v(C) + v(empty)
    add_gap = round(vals_app["A+C"] - vals_app["A"] - vals_app["C"] + vals_app["empty"], 6)

    prov = compute_provenance_hash(
        {
            "scenario": config.scenario_name,
            "seed": config.seed,
            "metric": metric,
            "vals_app": vals_app,
        }
    )
    return ShapleyAttribution(
        metric=metric,
        coalition_values_app=vals_app,
        coalition_values_true=vals_true,
        shapley_app=shap_app,
        shapley_true=shap_true,
        total_shift_app=total_app,
        total_shift_true=total_true,
        additivity_gap_app=add_gap,
        provenance_hash=prov,
    )
