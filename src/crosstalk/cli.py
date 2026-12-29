"""Command-line entry point for Crosstalk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from crosstalk import DISCLAIMER, __version__
from crosstalk.estimators import estimate_all_methods, evaluate_retraining_gate
from crosstalk.reports import render_audit_memo
from crosstalk.sim import load_scenario_configs, simulate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crosstalk",
        description=f"Crosstalk v{__version__} — {DISCLAIMER}",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run a versioned scenario grid and print typed JSON.")
    run_p.add_argument("--scenario", default="false_drift_gate_trap")
    run_p.add_argument("--seed", type=int, default=20261228)
    run_p.add_argument("--bootstrap", type=int, default=200)
    run_p.add_argument(
        "--memo", type=Path, default=None, help="Optional path to write Markdown memo."
    )

    list_p = sub.add_parser("scenarios", help="List available versioned scenario grids.")
    _ = list_p

    args = parser.parse_args(argv)
    configs = load_scenario_configs()
    if args.cmd == "scenarios":
        for name, cfg in configs.items():
            print(f"{name:30s} — {cfg.description}")
        return 0

    if args.scenario not in configs:
        raise SystemExit(f"Unknown scenario '{args.scenario}'. Available: {list(configs)}")
    cfg = configs[args.scenario].model_copy(update={"seed": args.seed})
    cohort = simulate(cfg)
    methods = estimate_all_methods(
        cohort, metric="auroc", n_bootstrap=args.bootstrap, seed=args.seed
    )
    gate, _ = evaluate_retraining_gate(methods["aipw"], seed=args.seed)
    memo = render_audit_memo(args.scenario, methods["aipw"], gate)
    if args.memo is not None:
        args.memo.write_text(memo.markdown, encoding="utf-8")
    print(
        json.dumps(
            {
                "scenario": args.scenario,
                "oracle": cohort.oracle.model_dump(),
                "aipw": methods["aipw"].model_dump(),
                "gate": gate.model_dump(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
