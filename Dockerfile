FROM python:3.13.1-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app

WORKDIR /app

RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

COPY requirements.lock .
RUN pip install --no-cache-dir --no-deps -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/

RUN chown -R appuser:appgroup /app
USER appuser

CMD ["sh", "-c", "python -m pytest -q && python -m src.cli --sample data/sample_bonds.json --benchmark-size 10000 --seed 42"]
