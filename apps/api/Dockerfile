FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1 \
    HF_HOME=/app/data/hf_cache \
    DOCUMENT_STORAGE_PATH=/app/data/documents

WORKDIR /app

# Install minimal runtime shared libraries if needed by psycopg/pypdf, then clean apt cache
RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq5 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root runtime user and writable persistent directories
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser --shell /usr/sbin/nologin --create-home appuser \
    && mkdir -p /app/data/documents /app/data/hf_cache \
    && chown -R appuser:appuser /app

# Install backend package and dependencies (no secrets, no model weights baked in)
COPY apps/api/pyproject.toml apps/api/requirements.txt /app/apps/api/
COPY apps/api/app /app/apps/api/app
COPY alembic.ini /app/alembic.ini
COPY apps/api/alembic /app/apps/api/alembic

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir /app/apps/api \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

STOPSIGNAL SIGTERM

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# Single-process deployment: rate limiting, generation slots, and ingestion worker concurrency are process-local.
CMD ["uvicorn", "app.main:app", "--app-dir", "/app/apps/api", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
