# Hardened non-root container for Kaze Triage Agent (ASGI + IAP identity-binding wrapper)
# Keep /app owned by root:root (read-only code & guideline DB); only /app/data/runtime is writable by appuser.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    KAZE_OTEL_EXPORTER=cloud_trace \
    KAZE_ENABLE_CLOUD_DLP=true \
    KAZE_ENFORCE_IDENTITY_HEADER=true \
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=false \
    ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false \
    ADK_TELEMETRY_IGNORE_RUN_CONFIG=true

WORKDIR /app

RUN adduser --disabled-password --gecos "" --uid 10001 appuser

COPY pyproject.toml README.md ./
COPY kaze_triage_agent ./kaze_triage_agent
COPY mcp_guideline_server ./mcp_guideline_server
COPY data/guidelines_source ./data/guidelines_source
COPY data/synthetic_fixtures ./data/synthetic_fixtures
COPY scripts/build_guideline_db.py ./scripts/build_guideline_db.py

RUN pip install --upgrade pip && \
    pip install ".[gcp]" && \
    python -m mcp_guideline_server.builder --verify && \
    mkdir -p /app/data/runtime && \
    chown appuser:appuser /app/data/runtime && \
    chmod 700 /app/data/runtime

USER appuser

EXPOSE 8080

# Resolves session_db_url in-process from Secret Manager (never exposed in CLI argv)
CMD ["sh", "-c", "exec uvicorn --factory kaze_triage_agent.server:get_asgi_app --host 0.0.0.0 --port ${PORT:-8080}"]
