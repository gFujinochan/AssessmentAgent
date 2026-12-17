"""ADK McpToolset factory connecting Kaze agents to mcp_guideline_server securely.

Security controls:
  - ``stdio`` mode passes ONLY an explicit minimal allowlist of environment variables
    (never leaks ``GOOGLE_API_KEY``, DB URLs, or host secrets to the MCP child process).
  - ``http`` mode supports Google Cloud Run OIDC ID token authentication via
    ``header_provider`` when invoking internal Cloud Run MCP services.
"""

from __future__ import annotations

import os
import sys
from urllib.parse import urlparse

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.mcp_tool import (
    McpToolset,
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)
from mcp import StdioServerParameters

from kaze_triage_agent.config.settings import KazeSettings, get_settings
from kaze_triage_agent.observability.logging import get_logger

_ALLOWED_BASE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "TMPDIR")


def build_sanitized_mcp_env(settings: KazeSettings) -> dict[str, str]:
    """Build a minimal allowlisted environment dictionary for the local stdio MCP child process."""
    env: dict[str, str] = {}
    for key in _ALLOWED_BASE_ENV_KEYS:
        val = os.environ.get(key)
        if val:
            env[key] = val

    env["KAZE_GUIDELINE_DB_PATH"] = str(settings.guideline_db_path)
    env["KAZE_GUIDELINE_BACKEND"] = settings.guideline_backend

    # Pass GCP project identifiers ONLY when Vertex AI Search backend is explicitly enabled
    if settings.guideline_backend == "vertex_ai_search":
        if settings.google_cloud_project:
            env["GOOGLE_CLOUD_PROJECT"] = settings.google_cloud_project
        data_store_id = os.environ.get("KAZE_VERTEX_DATA_STORE_ID")
        if data_store_id:
            env["KAZE_VERTEX_DATA_STORE_ID"] = data_store_id

    return env


def _make_cloud_run_oidc_header_provider(audience: str):
    """Return a header_provider minting a Cloud Run OIDC ID token for authenticated HTTP MCP calls."""

    def _headers(_ctx: ReadonlyContext) -> dict[str, str]:
        try:
            from google.auth.transport.requests import Request
            from google.oauth2 import id_token

            token = id_token.fetch_id_token(Request(), audience)
            return {"Authorization": f"Bearer {token}"}
        except Exception as exc:
            get_logger("kaze.mcp_client").warning(
                "mcp_oidc_token_fetch_failed",
                audience=audience,
                reason=type(exc).__name__,
            )
            return {}

    return _headers


def create_guideline_mcp_toolset(
    settings: KazeSettings | None = None,
    *,
    tool_filter: list[str] | None = None,
) -> McpToolset:
    """Create an ADK McpToolset connected to the Kaze Clinical Guideline MCP server.

    Args:
        settings: Optional KazeSettings override.
        tool_filter: Optional subset of MCP tool names exposed to a given specialist agent.

    Returns:
        Configured ``McpToolset`` instance ready to attach to an ADK ``LlmAgent``.
    """
    cfg = settings or get_settings()

    if cfg.mcp_transport == "http":
        parsed = urlparse(cfg.mcp_server_url)
        audience = cfg.mcp_oidc_audience
        if not audience and parsed.scheme == "https" and (parsed.hostname or "").endswith(".run.app"):
            audience = f"{parsed.scheme}://{parsed.netloc}"

        header_provider = _make_cloud_run_oidc_header_provider(audience) if audience else None
        return McpToolset(
            connection_params=StreamableHTTPConnectionParams(
                url=cfg.mcp_server_url,
                timeout=15.0,
            ),
            header_provider=header_provider,
            tool_filter=tool_filter,
        )

    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=["-m", "mcp_guideline_server.server", "--transport", "stdio"],
                env=build_sanitized_mcp_env(cfg),
            ),
            timeout=15.0,
        ),
        tool_filter=tool_filter,
    )
