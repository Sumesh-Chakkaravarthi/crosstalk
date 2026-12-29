"""Loader for versioned YAML scenario grids."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from crosstalk.schemas import SimulationConfig

DEFAULT_SCENARIO_PATH = Path(__file__).resolve().parents[3] / "configs/scenarios/default_grids.yaml"


def load_scenario_configs(path: Path | None = None) -> dict[str, SimulationConfig]:
    """Load validated SimulationConfig objects from YAML."""
    target = path or DEFAULT_SCENARIO_PATH
    raw: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8"))
    grids = raw.get("grids", {})
    configs: dict[str, SimulationConfig] = {}
    for name, params in grids.items():
        merged = dict(params)
        merged["scenario_name"] = name
        configs[name] = SimulationConfig.model_validate(merged)
    return configs
