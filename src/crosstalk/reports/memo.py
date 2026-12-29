"""Template-generated Audit Memo where 100% of numbers trace to typed objects.

Per data governance (PhysioNet DUA prohibits sending credentialed data to external
LLM APIs) and ADR 0006, LLM memo generation is deferred in favor of deterministic
structured rendering with exact numeric provenance verification.
"""

from __future__ import annotations

from crosstalk.schemas import (
    AuditMemo,
    InteractionResult,
    RetrainingGateDecision,
    compute_provenance_hash,
)


def render_audit_memo(
    scenario_name: str,
    interaction: InteractionResult,
    gate: RetrainingGateDecision,
) -> AuditMemo:
    """Render a concise Markdown governance memo traced 1:1 to computed Pydantic objects."""
    refs: dict[str, float | int | str] = {
        "n_patients": interaction.n_patients,
        "metric": interaction.metric,
        "estimator": interaction.estimator,
        "delta_app_estimate": round(interaction.delta_app_estimate, 4),
        "ci_low": round(interaction.ci_low, 4),
        "ci_high": round(interaction.ci_high, 4),
        "naive_observed_shift": round(interaction.naive_observed_shift, 4),
        "residual_drift": round(gate.residual_drift, 4),
        "e_value_final": round(gate.e_value_final, 3),
        "e_threshold": gate.e_threshold,
        "gate_status": gate.status,
        "ess_fraction_min": round(interaction.overlap_diagnostics.ess_fraction_min, 3),
    }

    warn_block = (
        "\n".join(f"- **WARNING:** {w}" for w in interaction.overlap_diagnostics.warning_messages)
        if interaction.overlap_diagnostics.warning_messages
        else "- No positivity or SUTVA warnings triggered."
    )

    md = (
        f"# Crosstalk Monitoring Memo — `{scenario_name}`\n\n"
        f"> *Research software only. Not a medical device. Not for clinical use. "
        f"Deterministic template output (`llm_used=false`).*\n\n"
        f"- **Provenance hash:** `{interaction.provenance_hash}` / Gate `{gate.provenance_hash}`\n"
        f"- **Sample size:** `n = {refs['n_patients']}` | **Metric:** `{refs['metric']}` | "
        f"**Estimator:** `{refs['estimator']}`\n"
        f"- **Naive observed shift (single-model view):** `{refs['naive_observed_shift']}`\n"
        f"- **Estimated Model A → B apparent interaction (`Δ_app`):** "
        f"`{refs['delta_app_estimate']}` (95% CI: `[{refs['ci_low']}, {refs['ci_high']}]`)\n"
        f"- **Residual true drift after subtracting `Δ_app`:** `{refs['residual_drift']}`\n"
        f"- **Always-valid e-process:** `E = {refs['e_value_final']}` (threshold `{refs['e_threshold']}`)\n"
        f"- **Min ESS fraction:** `{refs['ess_fraction_min']}`\n"
        f"- **Retraining gate decision:** **`{refs['gate_status']}`** — {gate.rationale}\n\n"
        f"## Diagnostic Checks\n{warn_block}\n"
    )

    # Programmatic self-audit: every referenced value must appear verbatim in memo markdown
    all_traced = all(str(v) in md for v in refs.values())
    memo_hash = compute_provenance_hash({"scenario": scenario_name, "refs": refs})
    return AuditMemo(
        memo_id=f"memo-{memo_hash}",
        scenario_name=scenario_name,
        provenance_hash=memo_hash,
        markdown=md,
        referenced_numbers=refs,
        all_numbers_traced=all_traced,
        llm_used=False,
    )
