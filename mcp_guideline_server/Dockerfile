# Hardened, minimal non-root container for Kaze Clinical Guideline MCP Server
# Code and pre-indexed SQLite DB remain owned by root:root (read-only to appuser).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    KAZE_MCP_SERVER_TRANSPORT=streamable-http \
    PORT=8081

WORKDIR /app

RUN adduser --disabled-password --gecos "" --uid 10001 appuser

COPY mcp_guideline_server ./mcp_guideline_server
COPY data/guidelines_source ./data/guidelines_source

# Install minimal MCP-only runtime dependencies (no ADK / agent runtime)
RUN pip install --upgrade pip && \
    pip install "fastmcp>=2.10.0" "pydantic>=2.10.0" "google-cloud-discoveryengine>=0.13.0" && \
    python -m mcp_guideline_server.builder --verify

USER appuser

EXPOSE 8081

CMD ["sh", "-c", "exec python -m mcp_guideline_server.server --transport streamable-http --host 0.0.0.0 --port ${PORT:-8081}"]
