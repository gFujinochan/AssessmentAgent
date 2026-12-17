"""Strongly typed application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _validate_endpoint_tls(url: str, field_name: str) -> str:
    """Require HTTPS for any non-loopback remote URL to prevent cleartext transit."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"{field_name} must use http:// or https:// scheme.")
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"{field_name} must use https:// for non-loopback host '{hostname}'."
        )
    return url


class KazeSettings(BaseSettings):
    """Runtime settings for Kaze Triage Agent and its MCP/observability stack."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Authentication & GCP configuration
    google_genai_use_vertexai: bool = Field(
        default=False,
        alias="GOOGLE_GENAI_USE_VERTEXAI",
        description="Use Vertex AI instead of the Gemini Developer API.",
    )
    google_cloud_project: str | None = Field(
        default=None,
        alias="GOOGLE_CLOUD_PROJECT",
        description="GCP project ID used for Vertex AI, Secret Manager, Cloud DLP, and Cloud Trace.",
    )
    google_cloud_location: str = Field(
        default="us-central1",
        alias="GOOGLE_CLOUD_LOCATION",
        description="GCP region for Vertex AI and managed services.",
    )

    # Secret management
    secret_backend: Literal["env", "gcp_secret_manager"] = Field(
        default="env",
        alias="KAZE_SECRET_BACKEND",
        description="Secret resolution backend: local env vars or Google Cloud Secret Manager.",
    )
    gemini_api_key_secret_id: str = Field(
        default="kaze-gemini-api-key",
        alias="KAZE_GEMINI_API_KEY_SECRET_ID",
        description="Secret Manager secret ID storing the Gemini API key.",
    )
    session_db_url_secret_id: str = Field(
        default="kaze-session-db-url",
        alias="KAZE_SESSION_DB_URL_SECRET_ID",
        description="Secret Manager secret ID storing the Cloud SQL session DB URL.",
    )

    # Strategic model routing
    flash_model: str = Field(
        default="gemini-3.5-flash-lite",
        alias="KAZE_FLASH_MODEL",
        description="Fast low-latency Gemini model for routing, intake, compaction, self-eval, and actions.",
    )
    pro_model: str = Field(
        default="gemini-3.8-flash",
        alias="KAZE_PRO_MODEL",
        description="High-reasoning Gemini model for multi-factor clinical guideline synthesis.",
    )

    # Persistence & knowledge base paths
    session_db_url: str = Field(
        default=f"sqlite+aiosqlite:///{(PROJECT_ROOT / 'data' / 'runtime' / 'sessions.db').as_posix()}",
        alias="KAZE_SESSION_DB_URL",
        description="SQLAlchemy async URL for ADK DatabaseSessionService.",
    )
    memory_db_path: Path = Field(
        default=PROJECT_ROOT / "data" / "runtime" / "patient_memory.db",
        alias="KAZE_MEMORY_DB_PATH",
        description="SQLite database path for redacted longitudinal patient memory.",
    )
    guideline_db_path: Path = Field(
        default=PROJECT_ROOT / "data" / "guidelines.db",
        alias="KAZE_GUIDELINE_DB_PATH",
        description="Pre-indexed SQLite guideline knowledge base path.",
    )
    guideline_backend: Literal["sqlite", "vertex_ai_search"] = Field(
        default="sqlite",
        alias="KAZE_GUIDELINE_BACKEND",
        description="Guideline retrieval backend used by the MCP server.",
    )

    # MCP guideline server transport
    mcp_transport: Literal["stdio", "http"] = Field(
        default="stdio",
        alias="KAZE_MCP_TRANSPORT",
        description="Transport connecting ADK McpToolset to mcp_guideline_server.",
    )
    mcp_server_url: str = Field(
        default="http://127.0.0.1:8081/mcp",
        alias="KAZE_MCP_SERVER_URL",
        description="Streamable HTTP endpoint when KAZE_MCP_TRANSPORT=http (HTTPS required if remote).",
    )
    mcp_oidc_audience: str | None = Field(
        default=None,
        alias="KAZE_MCP_OIDC_AUDIENCE",
        description="Optional Cloud Run OIDC audience URL for authenticating remote MCP requests.",
    )

    # History compaction
    compaction_interval: int = Field(
        default=4,
        ge=1,
        alias="KAZE_COMPACTION_INTERVAL",
        description="Number of turns before ADK EventsCompactionConfig summarizes older history.",
    )
    compaction_overlap_size: int = Field(
        default=1,
        ge=0,
        alias="KAZE_COMPACTION_OVERLAP_SIZE",
        description="Number of recent events retained across compaction boundaries.",
    )

    # Safety guardrails & self-eval
    enable_model_armor: bool = Field(
        default=False,
        alias="KAZE_ENABLE_MODEL_ARMOR",
        description="Enable Google Cloud Model Armor prompt-injection screening when configured.",
    )
    model_armor_template: str | None = Field(
        default=None,
        alias="KAZE_MODEL_ARMOR_TEMPLATE",
        description="Full resource name of the Model Armor template.",
    )
    enable_llm_self_eval: bool = Field(
        default=True,
        alias="KAZE_ENABLE_LLM_SELF_EVAL",
        description="Enable Gemini Flash self-evaluation in ClinicalSafetyGuardrailPlugin.",
    )
    fail_closed_guardrails: bool = Field(
        default=False,
        alias="KAZE_FAIL_CLOSED_GUARDRAILS",
        description="Fail closed if external guardrail APIs (Model Armor / Self-Eval) error in production.",
    )

    # Observability & PII redaction
    log_level: str = Field(
        default="INFO",
        alias="KAZE_LOG_LEVEL",
        description="Minimum log level for structured JSON logs.",
    )
    otel_exporter: Literal["none", "console", "otlp", "cloud_trace"] = Field(
        default="none",
        alias="KAZE_OTEL_EXPORTER",
        description="OpenTelemetry span exporter target.",
    )
    otel_otlp_endpoint: str = Field(
        default="http://localhost:4318/v1/traces",
        alias="KAZE_OTEL_OTLP_ENDPOINT",
        description="OTLP HTTP endpoint when KAZE_OTEL_EXPORTER=otlp (HTTPS required if remote).",
    )
    otel_capture_content: bool = Field(
        default=False,
        alias="KAZE_OTEL_CAPTURE_CONTENT",
        description="Never capture raw prompt/response clinical payloads in OTel traces by default.",
    )
    enable_cloud_dlp: bool = Field(
        default=False,
        alias="KAZE_ENABLE_CLOUD_DLP",
        description="Enable Google Cloud Sensitive Data Protection (Cloud DLP) for PII redaction.",
    )

    @field_validator("mcp_server_url")
    @classmethod
    def _check_mcp_url(cls, value: str) -> str:
        return _validate_endpoint_tls(value, "KAZE_MCP_SERVER_URL")

    @field_validator("otel_otlp_endpoint")
    @classmethod
    def _check_otlp_url(cls, value: str) -> str:
        return _validate_endpoint_tls(value, "KAZE_OTEL_OTLP_ENDPOINT")


@lru_cache(maxsize=1)
def get_settings() -> KazeSettings:
    """Return cached KazeSettings instance."""
    return KazeSettings()
