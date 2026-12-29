"""Helper script documenting/fetching public Dryad ELAIA-1 & ELAIA-2 datasets locally.

Data governance:
- Downloaded files are stored under gitignored `data/elaia_raw/` and NEVER committed.
- Verify ELAIA-2's license directly on Dryad before redistributing any derived files.
- After download, run `python -m crosstalk.elaia.run_real` (or pass CSV paths to
  `crosstalk.elaia.analyze_elaia_dataframe`) to lock the SHA-256 pre-registration manifest.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

DATASETS = {
    "elaia1": {
        "doi": "10.5061/dryad.4f4qrfj95",
        "nct": "NCT02753751",
        "n_patients": 6030,
        "dryad_page": "https://datadryad.org/stash/dataset/doi:10.5061/dryad.4f4qrfj95",
        "dryad_api": "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.4f4qrfj95/download",
        "license_note": "Zenodo mirror lists CC0 1.0; confirm on Dryad.",
    },
    "elaia2": {
        "doi": "10.5061/dryad.kh189327p",
        "nct": "NCT02771977",
        "n_patients": 5060,
        "dryad_page": "https://datadryad.org/stash/dataset/doi:10.5061/dryad.kh189327p",
        "dryad_api": "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.kh189327p/download",
        "license_note": "License NOT pre-confirmed; verify directly on Dryad before redistributing derivatives.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    out_dir = Path("data/elaia_raw")
    print("Crosstalk ELAIA-1 / ELAIA-2 Dryad Manifest")
    print("=" * 48)
    print(json.dumps(DATASETS, indent=2))
    print(
        f"\nPlace downloaded CSVs in `{out_dir}/elaia1.csv` and `{out_dir}/elaia2.csv` "
        "(gitignored). Review data dictionaries carefully to confirm exact pre-randomization "
        "column names before locking the pre-registration manifest."
    )
    if out_dir.exists():
        for csv_path in sorted(out_dir.glob("*.csv")):
            print(f"Found local file: {csv_path} (sha256={sha256_file(csv_path)[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
