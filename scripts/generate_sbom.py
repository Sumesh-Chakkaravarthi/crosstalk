"""Generate a CycloneDX 1.5 JSON SBOM from installed Python package metadata."""

from __future__ import annotations

import importlib.metadata as md
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from crosstalk import __version__

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT_DIR / "sbom" / "bom.cdx.json"


def generate_sbom(output_path: Path = OUT_PATH) -> Path:
    components = []
    for dist in sorted(md.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
        name = dist.metadata.get("Name")
        version = dist.metadata.get("Version")
        if not name or not version:
            continue
        pkg_license = (
            dist.metadata.get("License") or dist.metadata.get("License-Expression") or "UNKNOWN"
        )
        components.append(
            {
                "type": "library",
                "name": name,
                "version": version,
                "purl": f"pkg:pypi/{name.lower()}@{version}",
                "licenses": [{"expression": str(pkg_license).splitlines()[0][:80]}],
            }
        )

    bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(UTC).isoformat(),
            "component": {
                "type": "application",
                "name": "crosstalk-causal",
                "version": __version__,
                "description": "Research software only; not a medical device.",
            },
        },
        "components": components,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bom, indent=2), encoding="utf-8")
    print(f"Wrote CycloneDX SBOM ({len(components)} components) -> {output_path}")
    return output_path


if __name__ == "__main__":
    generate_sbom()
