"""Frozen, pre-registered ELAIA-1 / ELAIA-2 analysis harness.

Enforces strict pre-randomization feature selection (rejecting cumulative alert
counts, AKI duration, time_to_* columns, discharge, dialysis/progression, etc.),
fits a 14-day mortality model strictly on a training split of usual-care patients
(or cross-trial from ELAIA-2 usual-care), evaluates AUROC / calibration / PPV across
randomized arms, performs hospital-stratified secondary analysis, runs the
RCT-vs-observational AIPW check, and switches to MDE/TOST framing if CIs > ±0.05.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from crosstalk.estimators.aipw import estimate_interaction_from_arrays
from crosstalk.estimators.metrics import (
    threshold_for_specificity,
    weighted_auroc,
    weighted_brier,
    weighted_calibration,
    weighted_ppv,
)
from crosstalk.estimators.power import compute_mde
from crosstalk.schemas import ELAIAArmMetrics, ELAIAResult

FORBIDDEN_POST_RAND_TOKENS: tuple[str, ...] = (
    "alert_count",
    "cumulative",
    "aki_duration",
    "time_to",
    "dialysis",
    "progression",
    "discharge",
    "los",
    "length_of_stay",
    "post_",
    "followup",
    "fluid_after",
    "med_discontinued",
)

DEFAULT_PREREG_PATH = Path(__file__).resolve().parents[3] / "docs/PREREGISTRATION_ELAIA.md"


def _prereg_hash() -> str:
    if DEFAULT_PREREG_PATH.exists():
        return hashlib.sha256(DEFAULT_PREREG_PATH.read_bytes()).hexdigest()[:16]
    return "unhashed"


def _bootstrap_arm_auroc_ci(
    scores: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int
) -> tuple[float, float]:
    n = scores.shape[0]
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = weighted_auroc(scores[idx], y[idx])
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def _filter_pre_rand_columns(
    columns: list[str], arm_col: str, outcome_col: str, hospital_col: str
) -> tuple[list[str], list[str]]:
    reserved = {arm_col, outcome_col, hospital_col}
    allowed: list[str] = []
    rejected: list[str] = []
    for col in columns:
        if col in reserved:
            continue
        low = col.lower()
        if any(tok in low for tok in FORBIDDEN_POST_RAND_TOKENS):
            rejected.append(col)
        else:
            allowed.append(col)
    return allowed, rejected


def make_synthetic_elaia_dry_run(
    *,
    dataset_name: str = "ELAIA-1",
    n_patients: int = 6030,
    seed: int = 20261228,
) -> pd.DataFrame:
    """Create a SYNTHETIC dry-run dataframe mirroring published ELAIA marginal schema.

    STRICTLY FOR PIPELINE VERIFICATION ONLY — NOT REAL PATIENT DATA.
    """
    rng = np.random.default_rng(seed)
    alert_arm = (rng.uniform(size=n_patients) < 0.50).astype(int)
    # Six hospitals: 3 teaching, 3 non-teaching
    hospital_id = rng.integers(0, 6, size=n_patients)
    is_nonteaching = (hospital_id >= 3).astype(int)

    age = np.clip(rng.normal(66.0, 14.0, size=n_patients), 18, 98)
    sex_male = (rng.uniform(size=n_patients) < 0.52).astype(int)
    baseline_creat = np.clip(rng.lognormal(0.15, 0.42, size=n_patients), 0.4, 6.0)
    rand_creat = np.clip(baseline_creat * rng.lognormal(0.50, 0.25, size=n_patients), 0.7, 10.0)
    rand_bun = np.clip(22.0 + 14.0 * rand_creat + rng.normal(0.0, 9.0, size=n_patients), 5, 140)
    icu_status = (rng.uniform(size=n_patients) < 0.24).astype(int)
    sofa_mod = np.clip(rng.poisson(2.4 + 2.2 * icu_status, size=n_patients), 0, 16)
    chf = (rng.uniform(size=n_patients) < 0.27).astype(int)
    diabetes = (rng.uniform(size=n_patients) < 0.36).astype(int)
    hypertension = (rng.uniform(size=n_patients) < 0.68).astype(int)
    malignancy = (rng.uniform(size=n_patients) < 0.19).astype(int)

    # 14-day mortality logit tuned to ~9-11% overall mortality + modest hospital heterogeneity
    logit_m = (
        -4.15
        + 0.032 * (age - 65.0)
        + 0.38 * sofa_mod
        + 0.65 * icu_status
        + 0.35 * (rand_creat - baseline_creat)
        + 0.015 * (rand_bun - 30.0)
        + 0.35 * chf
        + 0.55 * malignancy
        + 0.10 * diabetes
        - 0.10 * hypertension
        # Small differential alert effect at non-teaching sites mimicking heterogeneity check
        + 0.42 * alert_arm * is_nonteaching
        - 0.16 * alert_arm * (1 - is_nonteaching)
    )
    prob_m = 1.0 / (1.0 + np.exp(-logit_m))
    death_14d = (rng.uniform(size=n_patients) < prob_m).astype(int)

    # Deliberately include forbidden post-randomization columns to test guardrail rejection!
    df = pd.DataFrame(
        {
            "hospital_id": hospital_id,
            "is_nonteaching": is_nonteaching,
            "alert_arm": alert_arm,
            "age": np.round(age, 1),
            "sex_male": sex_male,
            "baseline_creatinine": np.round(baseline_creat, 2),
            "creatinine_at_rand": np.round(rand_creat, 2),
            "bun_at_rand": np.round(rand_bun, 1),
            "icu_status": icu_status,
            "modified_sofa": sofa_mod,
            "chf": chf,
            "diabetes": diabetes,
            "hypertension": hypertension,
            "malignancy": malignancy,
            "death_14d": death_14d,
            # Forbidden columns (must be automatically stripped!)
            "cumulative_alert_count": rng.poisson(1.8 * alert_arm + 0.05),
            "aki_duration_hours": rng.exponential(24.0, size=n_patients),
            "time_to_death_days": rng.uniform(1.0, 14.0, size=n_patients),
        }
    )
    df.attrs["dataset_name"] = dataset_name
    df.attrs["is_synthetic_dry_run"] = True
    return df


def analyze_elaia_dataframe(
    df: pd.DataFrame,
    *,
    dataset_name: str = "ELAIA-1",
    is_synthetic_dry_run: bool = False,
    arm_col: str = "alert_arm",
    outcome_col: str = "death_14d",
    hospital_col: str = "hospital_id",
    n_bootstrap: int = 300,
    seed: int = 20261228,
) -> ELAIAResult:
    """Execute the pre-registered ELAIA analysis pipeline on a dataframe."""
    pre_cols, rejected = _filter_pre_rand_columns(
        list(df.columns), arm_col=arm_col, outcome_col=outcome_col, hospital_col=hospital_col
    )
    if not pre_cols:
        raise ValueError(
            "No valid pre-randomization feature columns remain after guardrail filter."
        )

    X_df = (
        df[pre_cols]
        .select_dtypes(include=[np.number])
        .fillna(df[pre_cols].median(numeric_only=True))
    )
    used_cols = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.float64)
    arm = df[arm_col].to_numpy(dtype=np.float64)
    y = df[outcome_col].to_numpy(dtype=np.float64)
    hosp = df[hospital_col].to_numpy()

    # Train Model B strictly on 50% stratified split of usual-care arm (arm == 0)
    ctrl_idx = np.flatnonzero(arm == 0.0)
    alert_idx = np.flatnonzero(arm == 1.0)
    tr_ctrl, eval_ctrl = train_test_split(
        ctrl_idx, test_size=0.50, stratify=y[ctrl_idx], random_state=seed
    )

    model_b = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(alpha=1.25, max_iter=500, random_state=seed)),
        ]
    )
    model_b.fit(X[tr_ctrl], y[tr_ctrl].astype(int))

    s_ctrl = model_b.predict_proba(X[eval_ctrl])[:, 1]
    y_ctrl = y[eval_ctrl]
    s_alert = model_b.predict_proba(X[alert_idx])[:, 1]
    y_alert = y[alert_idx]

    th_90spec = threshold_for_specificity(s_ctrl, y_ctrl, target_specificity=0.90)
    rng = np.random.default_rng(seed)

    def _arm_metrics(label: str, scores: np.ndarray, yt: np.ndarray) -> ELAIAArmMetrics:
        auc = weighted_auroc(scores, yt)
        lo, hi = _bootstrap_arm_auroc_ci(scores, yt, rng, n_boot=n_bootstrap)
        cal_int, cal_slope = weighted_calibration(scores, yt)
        return ELAIAArmMetrics(
            arm=label,  # type: ignore[arg-type]
            n=int(yt.shape[0]),
            deaths=int(np.sum(yt)),
            death_rate=round(float(np.mean(yt)), 4),
            auroc=round(auc, 4),
            auroc_ci_low=round(lo, 4),
            auroc_ci_high=round(hi, 4),
            calibration_slope=round(cal_slope, 4),
            calibration_intercept=round(cal_int, 4),
            brier=round(weighted_brier(scores, yt), 4),
            ppv_at_90spec=round(weighted_ppv(scores, yt, threshold=th_90spec), 4),
        )

    m_alert = _arm_metrics("alert", s_alert, y_alert)
    m_ctrl = _arm_metrics("usual_care", s_ctrl, y_ctrl)

    # Stratified bootstrap for Δ_app(AUROC)
    d_boot = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        ia = rng.integers(0, s_alert.shape[0], size=s_alert.shape[0])
        ic = rng.integers(0, s_ctrl.shape[0], size=s_ctrl.shape[0])
        d_boot[b] = weighted_auroc(s_alert[ia], y_alert[ia]) - weighted_auroc(
            s_ctrl[ic], y_ctrl[ic]
        )
    delta_auc = m_alert.auroc - m_ctrl.auroc
    d_lo = float(np.quantile(d_boot, 0.025))
    d_hi = float(np.quantile(d_boot, 0.975))
    d_se = float(np.std(d_boot, ddof=1))

    # RCT-vs-observational check: apply AIPW ignoring known randomization
    eval_idx = np.concatenate([eval_ctrl, alert_idx])
    s_eval = np.concatenate([s_ctrl, s_alert])
    aipw_check = estimate_interaction_from_arrays(
        X=X[eval_idx],
        d=arm[eval_idx],
        scores_b=s_eval,
        y=y[eval_idx],
        metric="auroc",
        estimator="aipw",
        n_bootstrap=min(n_bootstrap, 200),
        seed=seed + 7,
    )
    recovered = bool(aipw_check.ci_low <= delta_auc <= aipw_check.ci_high)

    # Hospital-stratified secondary analysis
    strata: list[dict[str, Any]] = []
    for h_val in sorted(np.unique(hosp)):
        ha = eval_idx[(hosp[eval_idx] == h_val) & (arm[eval_idx] == 1.0)]
        hc = eval_idx[(hosp[eval_idx] == h_val) & (arm[eval_idx] == 0.0)]
        if ha.size < 25 or hc.size < 25 or np.sum(y[ha]) < 3 or np.sum(y[hc]) < 3:
            continue
        sa_h = model_b.predict_proba(X[ha])[:, 1]
        sc_h = model_b.predict_proba(X[hc])[:, 1]
        auc_a = weighted_auroc(sa_h, y[ha])
        auc_c = weighted_auroc(sc_h, y[hc])
        strata.append(
            {
                "hospital_id": int(h_val) if str(h_val).isdigit() else str(h_val),
                "n_alert": int(ha.size),
                "n_usual_care": int(hc.size),
                "death_rate_alert": round(float(np.mean(y[ha])), 4),
                "death_rate_usual_care": round(float(np.mean(y[hc])), 4),
                "auroc_alert": round(auc_a, 4),
                "auroc_usual_care": round(auc_c, 4),
                "delta_auroc": round(auc_a - auc_c, 4),
            }
        )

    half_width = 0.5 * (d_hi - d_lo)
    mde_res = compute_mde(
        n_patients=int(eval_idx.size),
        event_rate=float(np.mean(y[eval_idx])),
        observed_delta=delta_auc,
        observed_se=d_se,
        tost_margin=0.05,
    )
    framing = (
        "MDE / Equivalence framing triggered (95% CI half-width > ±0.05 AUROC or small effect)."
        if half_width > 0.05 or (d_lo <= 0.0 <= d_hi)
        else "Detectable randomized arm difference in Model B AUROC."
    )
    status_label = (
        "SYNTHETIC DRY-RUN — NOT REAL TRIAL DATA (PENDING DRYAD DOWNLOAD)"
        if is_synthetic_dry_run
        else f"REAL DRYAD DATA ({dataset_name})"
    )

    return ELAIAResult(
        dataset_name=dataset_name,
        is_synthetic_dry_run=is_synthetic_dry_run,
        data_status_label=status_label,
        pre_reg_hash=_prereg_hash(),
        rejected_post_rand_columns=rejected,
        used_pre_rand_columns=used_cols,
        n_total=int(df.shape[0]),
        alert_metrics=m_alert,
        usual_care_metrics=m_ctrl,
        delta_app_auroc=round(delta_auc, 4),
        delta_app_ci_low=round(d_lo, 4),
        delta_app_ci_high=round(d_hi, 4),
        delta_calibration_slope=round(m_alert.calibration_slope - m_ctrl.calibration_slope, 4),
        delta_ppv=round(m_alert.ppv_at_90spec - m_ctrl.ppv_at_90spec, 4),
        observational_aipw_check=aipw_check.delta_app_estimate,
        observational_aipw_ci_low=aipw_check.ci_low,
        observational_aipw_ci_high=aipw_check.ci_high,
        rct_recovered_by_aipw=recovered,
        hospital_strata=strata,
        mde_result=mde_res,
        framing_recommendation=framing,
    )
