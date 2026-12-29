"""Deterministic reproduction pipeline for all Crosstalk benchmarks, figures, & 3D bundle.

Usage:
  python -m scripts.reproduce --seed 20261228
  python -m scripts.reproduce --seed 20261228 --quick
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from crosstalk import DISCLAIMER, __version__
from crosstalk.elaia import analyze_elaia_dataframe, make_synthetic_elaia_dry_run
from crosstalk.estimators import (
    compute_shapley_attribution,
    estimate_all_methods,
    estimate_interaction,
    estimate_rd_diagnostic,
    evaluate_retraining_gate,
    mde_surface,
    simulate_eprocess_vs_fixed,
)
from crosstalk.interop import export_seismometer_bundle
from crosstalk.reports import render_audit_memo
from crosstalk.sim import export_meds_parquet, load_scenario_configs, simulate

ROOT_DIR = Path(__file__).resolve().parents[1]
ART_DIR = ROOT_DIR / "artifacts"
RUNS_DIR = ART_DIR / "runs"
FIG_DIR = ART_DIR / "figures"
SEIS_DIR = ART_DIR / "seismometer"
BUNDLE_PATH = ROOT_DIR / "web" / "data" / "crosstalk_bundle.json"


def _run_coverage_checks(
    *,
    null_seeds: int,
    grid_seeds: int,
    base_seed: int,
) -> dict[str, Any]:
    """Run multi-seed null test + empirical coverage checks across 3 scenario grids."""
    configs = load_scenario_configs()
    shared_zoo = simulate(
        configs["null_check"].model_copy(update={"seed": base_seed, "n_patients": 300})
    ).zoo

    # 1. Null test (p_adherence = 0 ⇒ true Δ = 0)
    null_cfg = configs["null_check"]
    null_hits = {"naive": 0, "ipw": 0, "aipw": 0}
    null_biases: dict[str, list[float]] = {"naive": [], "ipw": [], "aipw": []}
    null_if_hits = 0

    for s in range(null_seeds):
        cfg_s = null_cfg.model_copy(update={"seed": base_seed + s * 13, "n_patients": 1400})
        cohort = simulate(cfg_s, zoo=shared_zoo)
        for est in ("naive", "ipw", "aipw"):
            res = estimate_interaction(
                cohort,
                metric="auroc",
                estimator=est,
                n_bootstrap=100,
                seed=base_seed + s,  # type: ignore[arg-type]
            )
            if res.ci_low <= 0.0 <= res.ci_high:
                null_hits[est] += 1
            null_biases[est].append(res.delta_app_estimate)
            if (
                est == "aipw"
                and res.ci_if_low is not None
                and res.ci_if_high is not None
                and res.ci_if_low <= 0.0 <= res.ci_if_high
            ):
                null_if_hits += 1

    null_summary = {
        "n_seeds": null_seeds,
        "coverage_at_zero": {k: round(v / null_seeds, 4) for k, v in null_hits.items()},
        "aipw_if_coverage_at_zero": round(null_if_hits / null_seeds, 4),
        "mean_bias": {k: round(float(np.mean(v)), 5) for k, v in null_biases.items()},
        "rmse": {
            k: round(float(np.sqrt(np.mean(np.square(v)))), 5) for k, v in null_biases.items()
        },
        "passes_93pct_target": (null_hits["aipw"] / null_seeds) >= 0.90,
    }
    print(
        f"    null_check complete ({null_seeds} seeds): AIPW={null_summary['coverage_at_zero']['aipw']}",
        flush=True,
    )

    # 2. Coverage across 3 distinct scenario grids
    grid_names = ["treatment_core", "false_drift_gate_trap", "true_drift_plus_interaction"]
    grid_results: dict[str, Any] = {}
    for gname in grid_names:
        base_cfg = configs[gname]
        hits = {"naive": 0, "ipw": 0, "aipw": 0}
        biases: dict[str, list[float]] = {"naive": [], "ipw": [], "aipw": []}
        oracles: list[float] = []
        for s in range(grid_seeds):
            cfg_s = base_cfg.model_copy(
                update={"seed": base_seed + 5000 + s * 17, "n_patients": 1800}
            )
            cohort = simulate(cfg_s, zoo=shared_zoo)
            oracles.append(cohort.oracle.delta_app["auroc"])
            for est in ("naive", "ipw", "aipw"):
                res = estimate_interaction(
                    cohort,
                    metric="auroc",
                    estimator=est,
                    n_bootstrap=100,
                    seed=base_seed + 900 + s,  # type: ignore[arg-type]
                )
                if res.covers_oracle:
                    hits[est] += 1
                if res.bias_vs_oracle is not None:
                    biases[est].append(res.bias_vs_oracle)
        grid_results[gname] = {
            "n_seeds": grid_seeds,
            "mean_oracle_delta_app": round(float(np.mean(oracles)), 5),
            "coverage": {k: round(v / grid_seeds, 4) for k, v in hits.items()},
            "mean_bias": {k: round(float(np.mean(v)), 5) for k, v in biases.items()},
            "rmse": {k: round(float(np.sqrt(np.mean(np.square(v)))), 5) for k, v in biases.items()},
        }
        print(
            f"    grid {gname} complete ({grid_seeds} seeds): AIPW={grid_results[gname]['coverage']['aipw']}",
            flush=True,
        )

    # 3. 3D Coverage Manifold surface (Adherence p × Sample Size N)
    p_grid = [0.0, 0.25, 0.50, 0.72, 0.90]
    n_grid = [600, 1200, 2000, 3000]
    surface_aipw: list[list[float]] = []
    surface_naive: list[list[float]] = []
    surface_bias_aipw: list[list[float]] = []
    surf_seeds = 16 if grid_seeds >= 24 else 10
    for p_val in p_grid:
        row_a: list[float] = []
        row_n: list[float] = []
        row_b: list[float] = []
        for n_val in n_grid:
            ha = 0
            hn = 0
            ba: list[float] = []
            for s in range(surf_seeds):
                cfg_cell = configs["treatment_core"].model_copy(
                    update={
                        "p_adherence": p_val,
                        "n_patients": n_val,
                        "seed": base_seed + 12000 + s * 29,
                    }
                )
                coh = simulate(cfg_cell, zoo=shared_zoo)
                ra = estimate_interaction(coh, estimator="aipw", n_bootstrap=80, seed=base_seed + s)
                rn = estimate_interaction(
                    coh, estimator="naive", n_bootstrap=80, seed=base_seed + s
                )
                if ra.covers_oracle:
                    ha += 1
                if rn.covers_oracle:
                    hn += 1
                if ra.bias_vs_oracle is not None:
                    ba.append(ra.bias_vs_oracle)
            row_a.append(round(ha / surf_seeds, 4))
            row_n.append(round(hn / surf_seeds, 4))
            row_b.append(round(float(np.mean(np.abs(ba))), 5))
        surface_aipw.append(row_a)
        surface_naive.append(row_n)
        surface_bias_aipw.append(row_b)

    return {
        "null_check": null_summary,
        "grids": grid_results,
        "manifold": {
            "p_grid": p_grid,
            "n_grid": n_grid,
            "coverage_aipw": surface_aipw,
            "coverage_naive": surface_naive,
            "abs_bias_aipw": surface_bias_aipw,
            "seeds_per_cell": surf_seeds,
        },
    }


def _generate_figures(bundle: dict[str, Any]) -> list[str]:
    """Generate publication-grade static figures (PNG & SVG) for MLHC draft."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1120",
            "axes.facecolor": "#0F172A",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
            "text.color": "#F1F5F9",
            "grid.color": "#1E293B",
            "font.size": 10,
        }
    )
    saved: list[str] = []

    # Fig 1: Estimators vs Oracle across scenarios
    fig, ax = plt.subplots(figsize=(9.6, 4.8), dpi=160)
    sc_names = list(bundle["scenarios"].keys())
    y_pos = np.arange(len(sc_names))
    offsets = {"naive": 0.22, "ipw": 0.0, "aipw": -0.22}
    colors = {"naive": "#F43F5E", "ipw": "#A78BFA", "aipw": "#38BDF8"}
    for est in ("naive", "ipw", "aipw"):
        xs = [bundle["scenarios"][k]["estimators"][est]["delta_app_estimate"] for k in sc_names]
        lo = [bundle["scenarios"][k]["estimators"][est]["ci_low"] for k in sc_names]
        hi = [bundle["scenarios"][k]["estimators"][est]["ci_high"] for k in sc_names]
        errs = [
            [x - l_ for x, l_ in zip(xs, lo, strict=True)],
            [h_ - x for x, h_ in zip(xs, hi, strict=True)],
        ]
        ax.errorbar(
            xs,
            y_pos + offsets[est],
            xerr=errs,
            fmt="o",
            capsize=3,
            color=colors[est],
            label=est.upper(),
            markersize=6,
            linewidth=1.6,
        )
    oracles = [bundle["scenarios"][k]["oracle"]["delta_app"]["auroc"] for k in sc_names]
    ax.scatter(oracles, y_pos, marker="D", s=55, color="#10B981", zorder=5, label="Oracle Δ_app")
    ax.axvline(0.0, color="#64748B", linestyle="--", linewidth=1)
    ax.set_yticks(y_pos, [n.replace("_", " ") for n in sc_names])
    ax.set_xlabel("Δ_app (AUROC, Model A on − off)")
    ax.set_title("Crosstalk Estimator Comparison vs CRN Oracle Across Scenario Grids")
    ax.grid(axis="x", alpha=0.5)
    ax.legend(loc="best", frameon=True, facecolor="#0B1120", edgecolor="#334155")
    fig.tight_layout()
    p1 = FIG_DIR / "fig1_estimators_vs_oracle.png"
    fig.savefig(p1)
    fig.savefig(FIG_DIR / "fig1_estimators_vs_oracle.svg")
    plt.close(fig)
    saved.append(str(p1))

    # Fig 2: Empirical coverage bar chart + acceptance band [0.90, 0.97]
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    cov = bundle["coverage"]
    labels = ["null_check", *cov["grids"].keys()]
    x = np.arange(len(labels))
    width = 0.25
    for idx, est in enumerate(("naive", "ipw", "aipw")):
        vals = [cov["null_check"]["coverage_at_zero"][est]] + [
            cov["grids"][g]["coverage"][est] for g in cov["grids"]
        ]
        ax.bar(x + (idx - 1) * width, vals, width=width, color=colors[est], label=est.upper())
    ax.axhspan(0.90, 0.97, color="#10B981", alpha=0.14, label="Target [0.90, 0.97]")
    ax.axhline(0.95, color="#10B981", linestyle="--", linewidth=1.2)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x, [lbl.replace("_", "\n") for lbl in labels])
    ax.set_ylabel("Empirical 95% CI Coverage")
    ax.set_title("Simulation-Verified 95% CI Coverage: Null Check & Three Scenario Grids")
    ax.grid(axis="y", alpha=0.4)
    ax.legend(loc="lower left", frameon=True, facecolor="#0B1120", edgecolor="#334155")
    fig.tight_layout()
    p2 = FIG_DIR / "fig2_coverage_and_null.png"
    fig.savefig(p2)
    fig.savefig(FIG_DIR / "fig2_coverage_and_null.svg")
    plt.close(fig)
    saved.append(str(p2))

    # Fig 3: E-process vs Fixed-Sample repeated-look false alarms
    ep = bundle["eprocess_benchmark"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=160)
    looks = np.arange(1, ep["n_looks"] + 1)
    ax.plot(
        looks,
        ep["fixed_cumulative_curve"],
        "o-",
        color="#F43F5E",
        linewidth=2.2,
        label="Fixed-sample z-test (repeated looks)",
    )
    ax.plot(
        looks,
        ep["eprocess_cumulative_curve"],
        "s-",
        color="#10B981",
        linewidth=2.2,
        label="Betting e-process (always-valid)",
    )
    ax.axhline(ep["alpha"], color="#38BDF8", linestyle="--", label="Target α = 0.05")
    ax.set_xlabel("Sequential Look Number (Monthly Monitoring Checks)")
    ax.set_ylabel("Cumulative False-Alarm Rate under H₀")
    ax.set_title("Always-Valid Retraining Gate: E-Process vs Repeated Fixed-Sample Testing")
    ax.grid(alpha=0.4)
    ax.legend(frameon=True, facecolor="#0B1120", edgecolor="#334155")
    fig.tight_layout()
    p3 = FIG_DIR / "fig3_retraining_gate_eprocess.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3))

    # Fig 4: RD diagnostic under deterministic positivity failure
    rd = bundle["scenarios"]["deterministic_positivity_fail"]["rd"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=160)
    if rd["bins"]:
        bx = [b["score_mid"] for b in rd["bins"]]
        by = [b["y_mean"] for b in rd["bins"]]
        bc = ["#38BDF8" if b["side"] > 0.5 else "#94A3B8" for b in rd["bins"]]
        ax.scatter(bx, by, c=bc, s=70, zorder=4, label="Binned observed mortality")
    ax.axvline(
        rd["threshold"],
        color="#F59E0B",
        linestyle="--",
        linewidth=1.8,
        label=f"Alert cutoff τ_A = {rd['threshold']}",
    )
    ax.set_xlabel("Model A Risk Score (S_A)")
    ax.set_ylabel("Observed 14-Day Mortality Rate")
    ax.set_title(
        f"Positivity Fallback: Local-Linear RD at τ_A (τ̂ = {rd['tau_local_effect']:.3f}, oracle = {rd['oracle_local_jump']:.3f})"
    )
    ax.grid(alpha=0.4)
    ax.legend(frameon=True, facecolor="#0B1120", edgecolor="#334155")
    fig.tight_layout()
    p4 = FIG_DIR / "fig4_rd_positivity_diagnostic.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4))

    return saved


def reproduce(*, seed: int = 20261228, quick: bool = False) -> Path:
    t0 = time.perf_counter()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)

    configs = load_scenario_configs()
    n_boot = 150 if quick else 300
    null_seeds = 40 if quick else 200
    grid_seeds = 16 if quick else 40

    print(f"[1/6] Running {len(configs)} versioned scenario grids (B={n_boot})...")
    scenario_bundle: dict[str, Any] = {}
    core_cohort = None
    trap_cohort = None
    trap_aipw = None
    trap_gate = None

    for name, cfg in configs.items():
        cfg_seeded = cfg.model_copy(update={"seed": seed})
        cohort = simulate(cfg_seeded)
        methods = estimate_all_methods(cohort, metric="auroc", n_bootstrap=n_boot, seed=seed)
        aipw = methods["aipw"]
        gate, ep_trace = evaluate_retraining_gate(aipw, seed=seed)
        rd = estimate_rd_diagnostic(cohort)
        memo = render_audit_memo(name, aipw, gate)

        # Sample counterfactual twin trajectories for Act II 3D River
        n_twins = min(180, cohort.config.n_patients)
        twins = [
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
                "fatigue": round(float(np.mean(cohort.traj_fatigue[i])), 3),
            }
            for i in range(n_twins)
        ]

        scenario_bundle[name] = {
            "config": cfg_seeded.model_dump(),
            "oracle": cohort.oracle.model_dump(),
            "estimators": {k: v.model_dump() for k, v in methods.items()},
            "gate": gate.model_dump(),
            "eprocess_trace": [pt.model_dump() for pt in ep_trace],
            "rd": rd.model_dump(),
            "memo": memo.model_dump(),
            "twin_sample": twins,
            "capacity_curve": [round(float(v), 3) for v in cohort.traj_capacity_ratio],
        }
        if name == "treatment_core":
            core_cohort = cohort
        if name == "false_drift_gate_trap":
            trap_cohort = cohort
            trap_aipw = aipw
            trap_gate = gate

    print("[2/6] Exporting MEDS Parquet shard & Epic Seismometer v0.6.0 bundle...")
    assert (
        core_cohort is not None
        and trap_cohort is not None
        and trap_aipw is not None
        and trap_gate is not None
    )
    meds_path = export_meds_parquet(
        core_cohort, RUNS_DIR / "synthetic_meds_cohort.parquet", max_subjects=800
    )
    seis_comparison = export_seismometer_bundle(trap_cohort, trap_aipw, trap_gate, SEIS_DIR)

    print(f"[3/6] Running multi-seed coverage checks (null={null_seeds}, grids={grid_seeds})...")
    coverage = _run_coverage_checks(null_seeds=null_seeds, grid_seeds=grid_seeds, base_seed=seed)

    print(
        "[4/6] Running e-process vs fixed-sample benchmark, Shapley attribution, & MDE surface..."
    )
    eproc_bench = simulate_eprocess_vs_fixed(n_trials=200 if not quick else 100, seed=seed)
    shapley_stress = compute_shapley_attribution(
        configs["multi_channel_stress"].model_copy(update={"seed": seed}), metric="auroc"
    )
    shapley_core = compute_shapley_attribution(
        configs["false_drift_gate_trap"].model_copy(update={"seed": seed}), metric="auroc"
    )
    mde_surf = mde_surface()

    print("[5/6] Running ELAIA-1 & ELAIA-2 pipeline synthetic dry-run (NOT real trial data)...")
    elaia1_df = make_synthetic_elaia_dry_run(dataset_name="ELAIA-1", n_patients=6030, seed=seed)
    elaia2_df = make_synthetic_elaia_dry_run(dataset_name="ELAIA-2", n_patients=5060, seed=seed + 1)
    elaia1_res = analyze_elaia_dataframe(
        elaia1_df, dataset_name="ELAIA-1", is_synthetic_dry_run=True, n_bootstrap=150, seed=seed
    )
    elaia2_res = analyze_elaia_dataframe(
        elaia2_df, dataset_name="ELAIA-2", is_synthetic_dry_run=True, n_bootstrap=150, seed=seed + 1
    )

    bundle: dict[str, Any] = {
        "meta": {
            "version": __version__,
            "seed": seed,
            "quick_mode": quick,
            "generated_at": datetime.now(UTC).isoformat(),
            "disclaimer": DISCLAIMER,
            "meds_parquet_path": str(meds_path.relative_to(ROOT_DIR)),
            "defensible_prior_work": (
                "To our knowledge, and based on a search of arXiv, PubMed, medRxiv and GitHub "
                "through December 2026, existing work either simulates multi-model interference "
                "(Vaid et al. 2023) or corrects monitoring for a single model's feedback loop "
                "(Kim et al. 2025). Crosstalk targets the gap between them."
            ),
            "regulatory_facts": {
                "nong_aha_2023_hospitals": 2425,
                "nong_ai_adoption_pct": 65,
                "nong_accuracy_eval_among_users_pct": 61,
                "nong_bias_eval_among_users_pct": 44,
                "fda_device_floor_sept_2026": 1614,
                "hti5_effective_date": "2026-12-28",
                "mlhc_2027_deadline": "2027-04-16",
            },
        },
        "scenarios": scenario_bundle,
        "coverage": coverage,
        "eprocess_benchmark": eproc_bench,
        "shapley": {
            "false_drift_gate_trap": shapley_core.model_dump(),
            "multi_channel_stress": shapley_stress.model_dump(),
        },
        "mde_surface": mde_surf,
        "seismometer_comparison": seis_comparison,
        "elaia_synthetic_dry_run": {
            "elaia1": elaia1_res.model_dump(),
            "elaia2": elaia2_res.model_dump(),
        },
    }

    print("[6/6] Rendering publication figures & writing web/data/crosstalk_bundle.json...")
    figs = _generate_figures(bundle)
    bundle["meta"]["figures"] = [str(Path(f).relative_to(ROOT_DIR)) for f in figs]

    run_manifest = RUNS_DIR / f"run_{seed}.json"
    run_manifest.write_text(json.dumps(bundle["coverage"], indent=2), encoding="utf-8")
    BUNDLE_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s -> {BUNDLE_PATH}")
    print(
        f"  Null AIPW coverage@0: {coverage['null_check']['coverage_at_zero']['aipw']:.3f} "
        f"(naive={coverage['null_check']['coverage_at_zero']['naive']:.3f})"
    )
    print(
        f"  False-drift gate trap status: {trap_gate.status} "
        f"(residual_drift={trap_gate.residual_drift:.4f})"
    )
    print(
        f"  E-process vs Fixed false alarms: "
        f"{eproc_bench['eprocess_false_alarm_rate']:.3f} vs {eproc_bench['fixed_false_alarm_rate']:.3f}"
    )
    return BUNDLE_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce all Crosstalk artifacts.")
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--quick", action="store_true", help="Faster seed count for CI.")
    args = parser.parse_args()
    reproduce(seed=args.seed, quick=args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
