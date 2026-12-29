"""FastAPI service for Crosstalk: live simulation, CDS Hooks v2.0.1, & 3D Observatory.

Security notes (see docs/SECURITY_THREAT_MODEL.md):
- Research software only; not a medical device.
- Binds to localhost by default; zero external LLM calls.
- Strict Pydantic bounds prevent resource-exhaustion parameters.
- Allowlisted service_id pattern prevents path traversal or injection.
- OpenTelemetry spans recorded via opentelemetry-api (no-op unless collector configured).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry import trace
from pydantic import BaseModel, Field

from crosstalk import DISCLAIMER, __version__
from crosstalk.estimators import (
    estimate_all_methods,
    estimate_rd_diagnostic,
    evaluate_retraining_gate,
)
from crosstalk.interop.cds_hooks import CDSFeedbackStore
from crosstalk.reports.memo import render_audit_memo
from crosstalk.schemas import CDSHooksFeedbackRequest, SimulationConfig
from crosstalk.sim.simulator import simulate

tracer = trace.get_tracer("crosstalk.api")

ROOT_DIR = Path(__file__).resolve().parents[3]
WEB_DIR = ROOT_DIR / "web"
BUNDLE_PATH = WEB_DIR / "data" / "crosstalk_bundle.json"

SERVICE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9\-]{1,62}$")

app = FastAPI(
    title="Crosstalk Research API",
    version=__version__,
    description=f"{DISCLAIMER} Multi-model clinical AI causal interaction estimator & CDS Hooks v2.0.1 feedback service.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8080",
        "http://localhost:8080",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

cds_store = CDSFeedbackStore(initial_cards_issued=120)


class LiveSimulateRequest(BaseModel):
    """Bounded interactive request for live recomputation from the 3D Observatory."""

    p_adherence: float = Field(default=0.72, ge=0.0, le=1.0)
    threshold_a: float = Field(default=0.50, ge=0.10, le=0.90)
    fatigue_strength: float = Field(default=0.15, ge=0.0, le=1.8)
    capacity_strength: float = Field(default=0.0, ge=0.0, le=1.8)
    score_chain_strength: float = Field(default=0.0, ge=0.0, le=1.5)
    doc_drift_strength: float = Field(default=0.0, ge=0.0, le=1.5)
    true_drift_b: float = Field(default=0.0, ge=0.0, le=2.0)
    treatment_effect_outcome: float = Field(default=-1.65, ge=-3.5, le=0.5)
    deterministic_alert: bool = False
    n_patients: int = Field(default=1200, ge=300, le=4000)
    n_bootstrap: int = Field(default=100, ge=40, le=250)
    seed: int = Field(default=20261228, ge=0, le=99999999)


@app.get("/api/health")
def health() -> dict[str, Any]:
    with tracer.start_as_current_span("health"):
        return {
            "status": "ok",
            "version": __version__,
            "bundle_available": BUNDLE_PATH.exists(),
            "disclaimer": DISCLAIMER,
        }


@app.get("/api/bundle")
def get_bundle() -> JSONResponse:
    with tracer.start_as_current_span("get_bundle"):
        if not BUNDLE_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="Benchmark bundle not found. Run `make reproduce` first.",
            )
        data = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
        return JSONResponse(content=data)


@app.post("/api/simulate")
def live_simulate(req: LiveSimulateRequest) -> dict[str, Any]:
    """Run live multi-channel causal simulation + AIPW + retraining gate + RD."""
    with tracer.start_as_current_span("live_simulate") as span:
        span.set_attribute("crosstalk.n_patients", req.n_patients)
        span.set_attribute("crosstalk.p_adherence", req.p_adherence)
        cfg = SimulationConfig(
            scenario_name="interactive_live",
            n_patients=req.n_patients,
            p_adherence=req.p_adherence,
            threshold_a=req.threshold_a,
            fatigue_strength=req.fatigue_strength,
            capacity_strength=req.capacity_strength,
            score_chain_strength=req.score_chain_strength,
            doc_drift_strength=req.doc_drift_strength,
            true_drift_b=req.true_drift_b,
            treatment_effect_outcome=req.treatment_effect_outcome,
            deterministic_alert=req.deterministic_alert,
            alert_noise_sd=0.015 if req.deterministic_alert else 0.18,
            seed=req.seed,
        )
        cohort = simulate(cfg)
        methods = estimate_all_methods(
            cohort, metric="auroc", n_bootstrap=req.n_bootstrap, seed=req.seed
        )
        aipw = methods["aipw"]
        gate, eproc_trace = evaluate_retraining_gate(aipw, seed=req.seed)
        rd = estimate_rd_diagnostic(cohort)
        memo = render_audit_memo("interactive_live", aipw, gate)

        # Compact sample of counterfactual twin trajectories for 3D river rendering
        n_sample = min(140, cohort.config.n_patients)
        twins: list[dict[str, Any]] = []
        for i in range(n_sample):
            twins.append(
                {
                    "id": i,
                    "score_a": round(float(cohort.score_a_obs[i]), 3),
                    "alert_a": int(cohort.alert_a_obs[i]),
                    "treat_a": int(cohort.treat_a_obs[i]),
                    "y_on": int(cohort.y_on[i]),
                    "y_off": int(cohort.y_off[i]),
                    "y_untreated": int(cohort.y_untreated[i]),
                    "sb_on": [round(float(v), 3) for v in cohort.traj_score_b_on[i]],
                    "sb_off": [round(float(v), 3) for v in cohort.traj_score_b_off[i]],
                    "creat": [round(float(v), 2) for v in cohort.traj_creatinine[i]],
                }
            )

        return {
            "oracle": cohort.oracle.model_dump(),
            "estimators": {k: v.model_dump() for k, v in methods.items()},
            "gate": gate.model_dump(),
            "eprocess_trace": [pt.model_dump() for pt in eproc_trace],
            "rd": rd.model_dump(),
            "memo": memo.model_dump(),
            "twin_sample": twins,
            "capacity_curve": [round(float(v), 3) for v in cohort.traj_capacity_ratio],
        }


# ---------------------------------------------------------------------------
# HL7 CDS Hooks v2.0.1 discovery + feedback contract
# ---------------------------------------------------------------------------


@app.get("/cds-services")
def cds_discovery() -> dict[str, Any]:
    return {
        "services": [
            {
                "id": "aki-alert-monitor",
                "hook": "patient-view",
                "title": "Crosstalk AKI Alert Adherence Monitor (Research Only)",
                "description": "Logs CDS Hooks v2.0.1 feedback outcomes to estimate joint alert adherence propensity.",
            }
        ]
    }


@app.post("/cds-services/{service_id}/feedback")
def cds_feedback(service_id: str, payload: CDSHooksFeedbackRequest) -> dict[str, Any]:
    if not SERVICE_ID_RE.match(service_id):
        raise HTTPException(status_code=400, detail="Invalid service_id format.")
    with tracer.start_as_current_span("cds_feedback") as span:
        span.set_attribute("cds.service_id", service_id)
        span.set_attribute("cds.items", len(payload.feedback))
        summary = cds_store.ingest_feedback(service_id, payload)
        return {
            "accepted_count": len(payload.feedback),
            "adherence_summary": summary.model_dump(),
            "note": "Ignored cards are not reported by CDS Hooks v2.0.1; Manski bounds reflect missingness.",
        }


@app.get("/cds-services/{service_id}/adherence")
def cds_adherence(service_id: str) -> dict[str, Any]:
    if not SERVICE_ID_RE.match(service_id):
        raise HTTPException(status_code=400, detail="Invalid service_id format.")
    return cds_store.summary(service_id).model_dump()


# Mount static 3D Observatory UI at both /static and / (after API/CDS routes)
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
