FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EDUADAPT_CHECKPOINT=/app/models/default_run/checkpoints/best.pt

WORKDIR /app

COPY pyproject.toml README.md ./
COPY app ./app
COPY configs ./configs

RUN pip install --upgrade pip && pip install . \
    && python -m app.training --config configs/default.yaml --episodes 100 --output-dir /app/models/default_run

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
