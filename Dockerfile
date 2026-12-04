# Reproducible runtime: pinned base image + hash-locked dependencies (pip --require-hashes).
FROM python:3.12.7-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.lock .
RUN pip install --require-hashes -r requirements.lock

COPY src/ src/
COPY tests/ tests/
COPY pyproject.toml .

# Default: simulate sample market -> walk-forward backtest -> valuation -> report (out/)
ENTRYPOINT ["python", "-m", "bondval"]
CMD ["run", "--data", "data/sample", "--out", "out"]
