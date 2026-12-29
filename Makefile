PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy

.PHONY: install reproduce test test-fast lint typecheck sbom serve clean all

install:
	$(PYTHON) -m pip install -e ".[dev]"

reproduce:
	$(PYTHON) -m scripts.reproduce --seed 20261228

test-fast:
	$(PYTEST) -m "not slow"

test:
	$(PYTEST)

lint:
	$(RUFF) check src tests scripts
	$(RUFF) format --check src tests scripts

typecheck:
	$(MYPY) src/crosstalk

sbom:
	$(PYTHON) -m scripts.generate_sbom

serve:
	$(PYTHON) -m uvicorn crosstalk.api.app:app --host 127.0.0.1 --port 8080 --reload

all: lint typecheck test reproduce sbom

clean:
	rm -rf artifacts/runs/* artifacts/figures/* artifacts/seismometer/* web/data/*.json
