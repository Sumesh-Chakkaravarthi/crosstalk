# Crosstalk research software container.
# Governance: NEVER copy credentialed clinical datasets (MIMIC-IV, eICU, etc.)
# into this image. Each user must hold individual PhysioNet credentials.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE CHANGELOG.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY web ./web

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && python -m scripts.reproduce --seed 20261228 --quick \
    && python -m scripts.generate_sbom

RUN useradd --create-home --shell /bin/bash crosstalk
USER crosstalk

EXPOSE 8080
CMD ["uvicorn", "crosstalk.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
