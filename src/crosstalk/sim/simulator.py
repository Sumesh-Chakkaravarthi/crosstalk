"""Oracle-exact longitudinal multi-channel causal simulator for Crosstalk.

Generates:
1. Pre-deployment baseline cohort to train frozen incumbents (A, B, C).
2. Parallel counterfactual worlds under Common Random Numbers (CRN):
   - (g_off, no-treat): Model A silent, Model C silent, untreated baseline.
   - (g_off): Model A silent (Model C active when include_model_c=True).
   - (g_on): Model A deployed (alerts shown, all 5 channels active).
   - (g_on, untreated-outcome): Scores from g_on evaluated on untreated outcome.
3. Observational rollout cohort D_obs ∈ {0, 1} with configurable confounding
   by indication P(D_obs=1 | H_i) so naive vs IPW vs AIPW estimators can be
   rigorously benchmarked against the exact CRN oracle!
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crosstalk.estimators.metrics import _expit, compute_metric_bundle
from crosstalk.models.incumbents import IncumbentModelZoo, fit_incumbent_zoo
from crosstalk.schemas import OracleContrast, SimulationConfig

FEATURE_NAMES: tuple[str, ...] = (
    "age_z",
    "comorbidity_z",
    "baseline_creat_z",
    "icu_flag",
    "lactate_z",
    "map_z",
    "bun_z",
    "note_signal",
)


@dataclass
class SimulatedCohort:
    """Complete simulated dataset with observed tables + exact CRN oracle."""

    config: SimulationConfig
    zoo: IncumbentModelZoo
    features: np.ndarray  # (n, p) baseline pre-alert history H_0
    provider_id: np.ndarray  # (n,)
    d_obs: np.ndarray  # (n,) observed deployment arm (1 = Model A shown, 0 = silent)
    pi_true: np.ndarray  # (n,) true propensity P(D_obs=1 | H_0)
    alert_a_obs: np.ndarray  # (n,) binary alert fired in observed world
    alert_b_obs: np.ndarray  # (n,) binary alert fired for Model B
    alert_c_obs: np.ndarray  # (n,) binary alert fired for Model C
    treat_a_obs: np.ndarray  # (n,) clinician treatment initiated
    score_a_obs: np.ndarray  # (n,)
    score_b_obs: np.ndarray  # (n,)
    score_b_on: np.ndarray  # (n,) counterfactual score under g_on
    score_b_off: np.ndarray  # (n,) counterfactual score under g_off
    score_b_baseline: np.ndarray  # (n,) score under (g_off, no-treat, zero-drift)
    y_obs: np.ndarray  # (n,) observed 14-day mortality
    y_on: np.ndarray  # (n,) counterfactual Y^{g_on}
    y_off: np.ndarray  # (n,) counterfactual Y^{g_off}
    y_untreated: np.ndarray  # (n,) counterfactual Y^{g_off, no-treat} (drift-adjusted true target)
    y_untreated_clean: np.ndarray  # (n,) baseline Y^{g_off, no-treat} without true_drift_b
    # Longitudinal trajectories for MEDS export & 3D Counterfactual Twin River
    traj_creatinine: np.ndarray  # (n, T)
    traj_lactate: np.ndarray  # (n, T)
    traj_score_a: np.ndarray  # (n, T)
    traj_score_b_on: np.ndarray  # (n, T)
    traj_score_b_off: np.ndarray  # (n, T)
    traj_alert_a: np.ndarray  # (n, T)
    traj_treat_a: np.ndarray  # (n, T)
    traj_fatigue: np.ndarray  # (n, T)
    traj_capacity_ratio: np.ndarray  # (T,)
    oracle: OracleContrast


def _draw_features(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate correlated baseline ICU physiology and latent frailty."""
    latent = rng.normal(0.0, 1.0, size=n)
    age_z = 0.35 * latent + rng.normal(0.0, 0.94, size=n)
    comorb_z = 0.50 * latent + rng.normal(0.0, 0.87, size=n)
    base_creat_z = 0.55 * latent + rng.normal(0.0, 0.84, size=n)
    icu_prob = _expit(-0.35 + 1.10 * latent)
    icu_flag = (rng.uniform(size=n) < icu_prob).astype(np.float64)
    lactate_z = 0.60 * latent + 0.35 * icu_flag + rng.normal(0.0, 0.72, size=n)
    map_z = -0.45 * latent - 0.25 * icu_flag + rng.normal(0.0, 0.84, size=n)
    bun_z = 0.52 * base_creat_z + 0.30 * age_z + rng.normal(0.0, 0.78, size=n)
    note_signal = 0.40 * latent + 0.20 * comorb_z + rng.normal(0.0, 0.89, size=n)
    X = np.column_stack(
        [age_z, comorb_z, base_creat_z, icu_flag, lactate_z, map_z, bun_z, note_signal]
    )
    return X, latent


def _baseline_logits(
    X: np.ndarray, latent: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    age_z, comorb_z, creat_z, icu, lac_z, map_z, bun_z, note = (X[:, j] for j in range(8))
    logit_a = -0.55 + 1.15 * creat_z + 0.55 * bun_z + 0.40 * comorb_z + 0.30 * lac_z + 0.35 * latent
    logit_b = (
        -1.15
        + 0.65 * age_z
        + 0.60 * comorb_z
        + 0.55 * creat_z
        + 0.75 * icu
        + 0.85 * lac_z
        - 0.55 * map_z
        + 0.30 * note
        + 0.65 * latent
    )
    logit_c = (
        -0.95
        + 0.90 * lac_z
        - 0.65 * map_z
        + 0.60 * icu
        + 0.45 * comorb_z
        + 0.35 * note
        + 0.45 * latent
    )
    return logit_a, logit_b, logit_c


def _run_world(
    *,
    config: SimulationConfig,
    zoo: IncumbentModelZoo,
    X: np.ndarray,
    latent: np.ndarray,
    provider_id: np.ndarray,
    u_alert_a: np.ndarray,
    u_adh_a: np.ndarray,
    u_adh_b: np.ndarray,
    u_adh_c: np.ndarray,
    u_alert_c: np.ndarray,
    u_out: np.ndarray,
    lab_noise: np.ndarray,
    model_a_on: bool,
    model_c_on: bool,
    apply_true_drift: bool,
) -> dict[str, np.ndarray]:
    """Run one counterfactual world under exact Common Random Numbers (CRN)."""
    n = X.shape[0]
    t_steps = config.n_windows
    n_prov = config.n_providers

    # Initial scores at t = 0
    s_a_0 = zoo.predict_a(X)
    s_b_0 = zoo.predict_b(X)
    s_c_0 = zoo.predict_c(X)

    # Dynamic physiological states (normalized deviations)
    creat = X[:, 2].copy()
    lac = X[:, 4].copy()
    note = X[:, 7].copy()

    traj_creat = np.zeros((n, t_steps), dtype=np.float64)
    traj_lac = np.zeros((n, t_steps), dtype=np.float64)
    traj_sa = np.zeros((n, t_steps), dtype=np.float64)
    traj_sb = np.zeros((n, t_steps), dtype=np.float64)
    traj_aa = np.zeros((n, t_steps), dtype=np.float64)
    traj_ta = np.zeros((n, t_steps), dtype=np.float64)
    traj_fat = np.zeros((n, t_steps), dtype=np.float64)
    cap_ratio = np.zeros(t_steps, dtype=np.float64)

    prov_fatigue = np.zeros(n_prov, dtype=np.float64)
    ever_treat_a = np.zeros(n, dtype=np.float64)
    ever_treat_c = np.zeros(n, dtype=np.float64)
    ever_alert_a = np.zeros(n, dtype=np.float64)
    ever_alert_b = np.zeros(n, dtype=np.float64)
    ever_alert_c = np.zeros(n, dtype=np.float64)
    cum_treat_a_frac = np.zeros(n, dtype=np.float64)
    cum_treat_c_frac = np.zeros(n, dtype=np.float64)
    adh_b_samples: list[float] = []
    adh_a_samples: list[float] = []
    cap_overflow_count = 0

    cap_limit = max(1.0, config.icu_capacity_fraction * n)

    for t in range(t_steps):
        X_t = X.copy()
        X_t[:, 2] = creat
        X_t[:, 4] = lac
        # Channel 5: documentation-mediated drift when Model A workflow triggers scribe change
        if model_a_on and config.doc_drift_strength > 0.0:
            doc_shift = (
                config.doc_drift_strength * (0.45 * s_a_0 - 0.15) * (t / max(1, t_steps - 1))
            )
            X_t[:, 7] = note + doc_shift
        else:
            X_t[:, 7] = note

        sa_t = zoo.predict_a(X_t)
        sb_t = zoo.predict_b(X_t)
        sc_t = zoo.predict_c(X_t)

        # Channel 4: direct score chaining (S_A fed into B's score)
        if model_a_on and config.score_chain_strength > 0.0:
            sb_t = _expit(
                np.log(np.clip(sb_t, 1e-5, 1 - 1e-5) / (1.0 - np.clip(sb_t, 1e-5, 1 - 1e-5)))
                + config.score_chain_strength * (sa_t - 0.5) * 1.4
            )

        # Model A alert trigger
        if model_a_on:
            if config.deterministic_alert:
                aa_t = (sa_t >= config.threshold_a).astype(np.float64)
            else:
                p_aa = np.clip(
                    _expit((sa_t - config.threshold_a) / config.alert_noise_sd), 0.06, 0.94
                )
                aa_t = (u_alert_a[:, t] < p_aa).astype(np.float64)
        else:
            aa_t = np.zeros(n, dtype=np.float64)

        ab_t = (sb_t >= config.threshold_b).astype(np.float64)
        if model_c_on:
            p_ac = np.clip(_expit((sc_t - config.threshold_c) / 0.16), 0.05, 0.95)
            ac_t = (u_alert_c[:, t] < p_ac).astype(np.float64)
        else:
            ac_t = np.zeros(n, dtype=np.float64)

        # Channel 2: provider-level alert fatigue (decaying load inspired by ELAIA-1 48h suppression)
        if model_a_on:
            prov_load = np.bincount(provider_id, weights=aa_t, minlength=n_prov)
            prov_size = np.maximum(1.0, np.bincount(provider_id, minlength=n_prov))
            prov_fatigue = 0.65 * prov_fatigue + (prov_load / prov_size)
        else:
            prov_fatigue = 0.65 * prov_fatigue

        fat_i = prov_fatigue[provider_id]
        adh_scale = np.exp(-config.fatigue_strength * fat_i)

        # Channel 3: shared finite ICU / rapid-response capacity (breaks SUTVA)
        demand = float(np.sum(aa_t) + 0.5 * np.sum(ac_t))
        ratio = demand / cap_limit
        cap_ratio[t] = ratio
        cap_attenuation = 1.0
        if config.capacity_strength > 0.0 and ratio > 1.0:
            cap_overflow_count += 1
            cap_attenuation = float(np.exp(-config.capacity_strength * (ratio - 1.0)))

        # Treatment adherence realizations
        p_adh_a_eff = np.clip(config.p_adherence * adh_scale * cap_attenuation, 0.0, 1.0)
        p_adh_c_eff = np.clip(config.p_adherence_c * adh_scale * cap_attenuation, 0.0, 1.0)
        p_adh_b_eff = np.clip(0.55 * adh_scale * cap_attenuation, 0.0, 1.0)

        ta_t = aa_t * (u_adh_a[:, t] < p_adh_a_eff).astype(np.float64)
        tc_t = ac_t * (u_adh_c[:, t] < p_adh_c_eff).astype(np.float64)
        _tb_t = ab_t * (u_adh_b[:, t] < p_adh_b_eff).astype(np.float64)

        if np.any(aa_t > 0):
            adh_a_samples.append(float(np.sum(ta_t) / np.sum(aa_t)))
        if np.any(ab_t > 0):
            adh_b_samples.append(float(np.sum(_tb_t) / np.sum(ab_t)))

        # Record trajectories
        traj_creat[:, t] = np.clip(1.1 + 0.65 * creat, 0.4, 8.0)
        traj_lac[:, t] = np.clip(1.6 + 0.90 * lac, 0.5, 12.0)
        traj_sa[:, t] = sa_t
        traj_sb[:, t] = sb_t
        traj_aa[:, t] = aa_t
        traj_ta[:, t] = ta_t
        traj_fat[:, t] = fat_i

        # Channel 1: time-varying confounding — today's treatment shifts tomorrow's labs
        treat_pull = config.treatment_effect_lab * (ta_t + 0.45 * tc_t) / max(3.0, t_steps / 2.0)
        creat = 0.88 * creat + 0.12 * X[:, 2] + treat_pull + 0.08 * lab_noise[:, t]
        lac = 0.86 * lac + 0.14 * X[:, 4] + 0.85 * treat_pull + 0.09 * lab_noise[:, t]

        ever_treat_a = np.maximum(ever_treat_a, ta_t)
        ever_treat_c = np.maximum(ever_treat_c, tc_t)
        ever_alert_a = np.maximum(ever_alert_a, aa_t)
        ever_alert_b = np.maximum(ever_alert_b, ab_t)
        ever_alert_c = np.maximum(ever_alert_c, ac_t)
        cum_treat_a_frac += ta_t / t_steps
        cum_treat_c_frac += tc_t / t_steps

    # Outcome generation (14-day mortality) using shared CRN uniform u_out
    _, base_logit_b, _ = _baseline_logits(X, latent)
    logit_y = base_logit_b.copy()

    # Optional exogenous true drift corrupting B's discriminative link (real drift test)
    if apply_true_drift and config.true_drift_b > 0.0:
        # Unmodeled covariate flips risk direction for a subset of patients
        drift_term = config.true_drift_b * (
            -1.35 * X[:, 4] + 0.95 * X[:, 5] + 0.85 * (X[:, 0] * X[:, 3])
        )
        logit_y = logit_y + drift_term

    # Effective interventions lower mortality among alerted+treated patients
    # (This is precisely what makes Model B "look worse because Model A works"!)
    dose_a = 0.45 * ever_treat_a + 0.55 * np.minimum(1.0, 2.4 * cum_treat_a_frac)
    dose_c = 0.45 * ever_treat_c + 0.55 * np.minimum(1.0, 2.4 * cum_treat_c_frac)
    if model_a_on:
        logit_y = logit_y + config.treatment_effect_outcome * dose_a
    if model_c_on:
        logit_y = logit_y + config.treatment_effect_c_outcome * dose_c

    # Capacity contention slightly increases mortality when system saturates
    if config.capacity_strength > 0.0 and np.mean(cap_ratio > 1.0) > 0:
        overflow_pen = (
            config.capacity_strength * 0.40 * float(np.mean(np.maximum(0.0, cap_ratio - 1.0)))
        )
        logit_y = logit_y + overflow_pen * (0.5 + 0.5 * X[:, 3])

    prob_y = _expit(logit_y)
    y = (u_out < prob_y).astype(np.float64)

    # Evaluate B at index window score (or slight blend with mid-stay trajectory when chained/doc-shifted)
    if model_a_on and (config.score_chain_strength > 0.0 or config.doc_drift_strength > 0.0):
        score_b_eval = 0.35 * s_b_0 + 0.65 * traj_sb[:, t_steps // 2]
    else:
        score_b_eval = s_b_0.copy()

    # Keep a subtle post-alert rescoring contribution only if treatment actually fired
    if model_a_on and config.treatment_effect_lab != 0.0 and np.any(ever_treat_a > 0):
        score_b_eval = np.where(
            ever_treat_a > 0,
            0.80 * score_b_eval + 0.20 * traj_sb[:, min(2, t_steps - 1)],
            score_b_eval,
        )

    return {
        "y": y,
        "prob_y": prob_y,
        "score_a": s_a_0,
        "score_b": score_b_eval,
        "score_c": s_c_0,
        "alert_a": ever_alert_a,
        "alert_b": ever_alert_b,
        "alert_c": ever_alert_c,
        "treat_a": ever_treat_a,
        "traj_creat": traj_creat,
        "traj_lac": traj_lac,
        "traj_sa": traj_sa,
        "traj_sb": traj_sb,
        "traj_aa": traj_aa,
        "traj_ta": traj_ta,
        "traj_fat": traj_fat,
        "cap_ratio": cap_ratio,
        "mean_adh_a": np.array([float(np.mean(adh_a_samples)) if adh_a_samples else 0.0]),
        "mean_adh_b": np.array([float(np.mean(adh_b_samples)) if adh_b_samples else 0.0]),
        "cap_overflow_rate": np.array([cap_overflow_count / t_steps]),
    }


def simulate(
    config: SimulationConfig,
    *,
    zoo: IncumbentModelZoo | None = None,
    override_model_a_on: bool | None = None,
) -> SimulatedCohort:
    """Simulate a multi-model clinical cohort with exact CRN oracle contrasts."""
    rng = np.random.default_rng(config.seed)

    # Fit frozen incumbent models on an independent pre-deployment cohort
    if zoo is None:
        train_rng = np.random.default_rng(10_000 + (config.seed % 97))
        X_tr, lat_tr = _draw_features(train_rng, 4500)
        la_tr, lb_tr, lc_tr = _baseline_logits(X_tr, lat_tr)
        ya_tr = (train_rng.uniform(size=4500) < _expit(la_tr)).astype(np.int64)
        yb_tr = (train_rng.uniform(size=4500) < _expit(lb_tr)).astype(np.int64)
        yc_tr = (train_rng.uniform(size=4500) < _expit(lc_tr)).astype(np.int64)
        zoo = fit_incumbent_zoo(X_tr, ya_tr, yb_tr, yc_tr, FEATURE_NAMES, seed=42)

    n = config.n_patients
    t_steps = config.n_windows
    X, latent = _draw_features(rng, n)
    provider_id = rng.integers(0, config.n_providers, size=n)

    # Shared exogenous randomness for exact CRN counterfactual pairing
    u_alert_a = rng.uniform(size=(n, t_steps))
    u_alert_c = rng.uniform(size=(n, t_steps))
    u_adh_a = rng.uniform(size=(n, t_steps))
    u_adh_b = rng.uniform(size=(n, t_steps))
    u_adh_c = rng.uniform(size=(n, t_steps))
    u_out = rng.uniform(size=n)
    lab_noise = rng.normal(0.0, 1.0, size=(n, t_steps))

    # World 0: (g_off, no-treat, clean) — defines B's native baseline performance
    w_base = _run_world(
        config=config,
        zoo=zoo,
        X=X,
        latent=latent,
        provider_id=provider_id,
        u_alert_a=u_alert_a,
        u_adh_a=u_adh_a,
        u_adh_b=u_adh_b,
        u_adh_c=u_adh_c,
        u_alert_c=u_alert_c,
        u_out=u_out,
        lab_noise=lab_noise,
        model_a_on=False,
        model_c_on=False,
        apply_true_drift=False,
    )

    # World 1: (g_off, no-treat, drift-adjusted) — true untreated target today
    w_untreated = _run_world(
        config=config,
        zoo=zoo,
        X=X,
        latent=latent,
        provider_id=provider_id,
        u_alert_a=u_alert_a,
        u_adh_a=u_adh_a,
        u_adh_b=u_adh_b,
        u_adh_c=u_adh_c,
        u_alert_c=u_alert_c,
        u_out=u_out,
        lab_noise=lab_noise,
        model_a_on=False,
        model_c_on=False,
        apply_true_drift=True,
    )

    # World 2: g_off (Model A silent; C active if configured)
    w_off = _run_world(
        config=config,
        zoo=zoo,
        X=X,
        latent=latent,
        provider_id=provider_id,
        u_alert_a=u_alert_a,
        u_adh_a=u_adh_a,
        u_adh_b=u_adh_b,
        u_adh_c=u_adh_c,
        u_alert_c=u_alert_c,
        u_out=u_out,
        lab_noise=lab_noise,
        model_a_on=False,
        model_c_on=config.include_model_c,
        apply_true_drift=True,
    )

    # Historical pre-drift reference with same background C but A silent & zero drift
    w_off_clean = _run_world(
        config=config,
        zoo=zoo,
        X=X,
        latent=latent,
        provider_id=provider_id,
        u_alert_a=u_alert_a,
        u_adh_a=u_adh_a,
        u_adh_b=u_adh_b,
        u_adh_c=u_adh_c,
        u_alert_c=u_alert_c,
        u_out=u_out,
        lab_noise=lab_noise,
        model_a_on=False,
        model_c_on=config.include_model_c,
        apply_true_drift=False,
    )

    # World 3: g_on (Model A deployed; all configured channels active)
    w_on = _run_world(
        config=config,
        zoo=zoo,
        X=X,
        latent=latent,
        provider_id=provider_id,
        u_alert_a=u_alert_a,
        u_adh_a=u_adh_a,
        u_adh_b=u_adh_b,
        u_adh_c=u_adh_c,
        u_alert_c=u_alert_c,
        u_out=u_out,
        lab_noise=lab_noise,
        model_a_on=True,
        model_c_on=config.include_model_c,
        apply_true_drift=True,
    )

    # Observational rollout assignment D_obs ∈ {0, 1} with confounding by indication
    base_logit_d = float(np.log(config.deployment_prob_base / (1.0 - config.deployment_prob_base)))
    if config.deterministic_alert:
        # Sharp deterministic cutoff breaks positivity globally while enabling clean local RD
        p_d = np.where(w_on["score_a"] >= config.threshold_a, 0.995, 0.005)
    else:
        conf_score = (
            0.55 * X[:, 2] + 0.45 * X[:, 4] + 0.40 * X[:, 3] + 0.30 * X[:, 1] - 0.25 * X[:, 5]
        )
        p_d = np.clip(_expit(base_logit_d + config.deployment_confounding * conf_score), 0.08, 0.92)

    if override_model_a_on is not None:
        d_obs = np.full(n, 1.0 if override_model_a_on else 0.0, dtype=np.float64)
    else:
        d_obs = (rng.uniform(size=n) < p_d).astype(np.float64)

    # Stitch observed outcomes & scores according to consistency
    y_obs = np.where(d_obs == 1.0, w_on["y"], w_off["y"])
    score_b_obs = np.where(d_obs == 1.0, w_on["score_b"], w_off["score_b"])
    score_a_obs = np.where(d_obs == 1.0, w_on["score_a"], w_off["score_a"])
    alert_a_obs = np.where(d_obs == 1.0, w_on["alert_a"], w_off["alert_a"])
    alert_b_obs = np.where(d_obs == 1.0, w_on["alert_b"], w_off["alert_b"])
    alert_c_obs = np.where(d_obs == 1.0, w_on["alert_c"], w_off["alert_c"])
    treat_a_obs = np.where(d_obs == 1.0, w_on["treat_a"], w_off["treat_a"])

    # Compute exact CRN oracle contrasts
    th_b = config.threshold_b
    m_on = compute_metric_bundle(w_on["score_b"], w_on["y"], threshold=th_b)
    m_off = compute_metric_bundle(w_off["score_b"], w_off["y"], threshold=th_b)
    m_on_un = compute_metric_bundle(w_on["score_b"], w_untreated["y"], threshold=th_b)
    m_off_un = compute_metric_bundle(w_off["score_b"], w_untreated["y"], threshold=th_b)
    m_off_clean = compute_metric_bundle(w_off_clean["score_b"], w_off_clean["y"], threshold=th_b)

    delta_app = {
        k: round(float(getattr(m_on, k) - getattr(m_off, k)), 6)
        for k in (
            "auroc",
            "calibration_slope",
            "calibration_intercept",
            "brier",
            "ppv",
            "event_rate",
        )
    }
    delta_true = {
        k: round(float(getattr(m_on_un, k) - getattr(m_off_un, k)), 6)
        for k in (
            "auroc",
            "calibration_slope",
            "calibration_intercept",
            "brier",
            "ppv",
            "event_rate",
        )
    }

    n_prevented = int(np.sum(w_off["y"]) - np.sum(w_on["y"]))
    oracle = OracleContrast(
        metric_g_on=m_on,
        metric_g_off=m_off,
        metric_g_on_untreated=m_on_un,
        metric_g_off_untreated=m_off_un,
        metric_g_off_clean=m_off_clean,
        delta_app=delta_app,
        delta_true=delta_true,
        mean_adherence_a=round(float(w_on["mean_adh_a"][0]), 4),
        mean_adherence_b=round(float(w_on["mean_adh_b"][0]), 4),
        alert_rate_a=round(float(np.mean(w_on["alert_a"])), 4),
        alert_rate_c=round(float(np.mean(w_on["alert_c"])), 4),
        fatigue_mean=round(float(np.mean(w_on["traj_fat"])), 4),
        capacity_overflow_rate=round(float(w_on["cap_overflow_rate"][0]), 4),
        sutva_violation_risk=bool(
            config.capacity_strength > 0.0 and float(w_on["cap_overflow_rate"][0]) > 0.0
        ),
        n_prevented_events=n_prevented,
        n_patients=n,
    )

    return SimulatedCohort(
        config=config,
        zoo=zoo,
        features=X,
        provider_id=provider_id,
        d_obs=d_obs,
        pi_true=p_d,
        alert_a_obs=alert_a_obs,
        alert_b_obs=alert_b_obs,
        alert_c_obs=alert_c_obs,
        treat_a_obs=treat_a_obs,
        score_a_obs=score_a_obs,
        score_b_obs=score_b_obs,
        score_b_on=w_on["score_b"],
        score_b_off=w_off["score_b"],
        score_b_baseline=w_base["score_b"],
        y_obs=y_obs,
        y_on=w_on["y"],
        y_off=w_off["y"],
        y_untreated=w_untreated["y"],
        y_untreated_clean=w_base["y"],
        traj_creatinine=w_on["traj_creat"],
        traj_lactate=w_on["traj_lac"],
        traj_score_a=w_on["traj_sa"],
        traj_score_b_on=w_on["traj_sb"],
        traj_score_b_off=w_off["traj_sb"],
        traj_alert_a=w_on["traj_aa"],
        traj_treat_a=w_on["traj_ta"],
        traj_fatigue=w_on["traj_fat"],
        traj_capacity_ratio=w_on["cap_ratio"],
        oracle=oracle,
    )


def simulate_coalition(
    config: SimulationConfig,
    *,
    model_a_on: bool,
    model_c_on: bool,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate a specific upstream coalition (A, C) for exact 2^K Shapley attribution."""
    rng = np.random.default_rng(config.seed)
    train_rng = np.random.default_rng(10_000 + (config.seed % 97))
    X_tr, lat_tr = _draw_features(train_rng, 4500)
    la_tr, lb_tr, lc_tr = _baseline_logits(X_tr, lat_tr)
    zoo = fit_incumbent_zoo(
        X_tr,
        (train_rng.uniform(size=4500) < _expit(la_tr)).astype(np.int64),
        (train_rng.uniform(size=4500) < _expit(lb_tr)).astype(np.int64),
        (train_rng.uniform(size=4500) < _expit(lc_tr)).astype(np.int64),
        FEATURE_NAMES,
        seed=42,
    )

    n = config.n_patients
    t_steps = config.n_windows
    X, latent = _draw_features(rng, n)
    provider_id = rng.integers(0, config.n_providers, size=n)
    u_alert_a = rng.uniform(size=(n, t_steps))
    u_alert_c = rng.uniform(size=(n, t_steps))
    u_adh_a = rng.uniform(size=(n, t_steps))
    u_adh_b = rng.uniform(size=(n, t_steps))
    u_adh_c = rng.uniform(size=(n, t_steps))
    u_out = rng.uniform(size=n)
    lab_noise = rng.normal(0.0, 1.0, size=(n, t_steps))

    w_un = _run_world(
        config=config,
        zoo=zoo,
        X=X,
        latent=latent,
        provider_id=provider_id,
        u_alert_a=u_alert_a,
        u_adh_a=u_adh_a,
        u_adh_b=u_adh_b,
        u_adh_c=u_adh_c,
        u_alert_c=u_alert_c,
        u_out=u_out,
        lab_noise=lab_noise,
        model_a_on=False,
        model_c_on=False,
        apply_true_drift=True,
    )
    w_k = _run_world(
        config=config,
        zoo=zoo,
        X=X,
        latent=latent,
        provider_id=provider_id,
        u_alert_a=u_alert_a,
        u_adh_a=u_adh_a,
        u_adh_b=u_adh_b,
        u_adh_c=u_adh_c,
        u_alert_c=u_alert_c,
        u_out=u_out,
        lab_noise=lab_noise,
        model_a_on=model_a_on,
        model_c_on=model_c_on,
        apply_true_drift=True,
    )
    m_app = compute_metric_bundle(w_k["score_b"], w_k["y"], threshold=config.threshold_b)
    m_true = compute_metric_bundle(w_k["score_b"], w_un["y"], threshold=config.threshold_b)
    return (
        {
            k: float(getattr(m_app, k))
            for k in ("auroc", "calibration_slope", "calibration_intercept", "brier", "ppv")
        },
        {
            k: float(getattr(m_true, k))
            for k in ("auroc", "calibration_slope", "calibration_intercept", "brier", "ppv")
        },
    )
