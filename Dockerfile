# Reproducible image: base pinned by digest, every Python dependency pinned by version AND sha256.
FROM python:3.13.1-slim-bookworm@sha256:031ebf3cde9f3719d2db385233bcb18df5162038e9cda20e64e08f49f4b47a2f

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data

ENV PYTHONPATH=/app/src

RUN useradd --create-home --uid 10001 engine && chown -R engine /app
USER engine

# Default: run the invariant suite, then the end-to-end pricing run + benchmark.
CMD ["sh", "-c", "python -m pytest -q && python -m bondengine run --data data/sample --out out"]
