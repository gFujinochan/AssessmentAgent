"""Secure secret resolution supporting Google Cloud Secret Manager and local env fallback.

Never hardcode API keys or credentials in source code. Validates GCP project and secret
identifiers strictly before constructing Secret Manager resource paths.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol

from dotenv import load_dotenv

from kaze_triage_agent.config.settings import KazeSettings, get_settings

_GCP_PROJECT_ID_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_GCP_SECRET_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,255}$")
_GCP_VERSION_RE = re.compile(r"^(?:latest|[1-9][0-9]{0,9})$")


class SecretResolutionError(RuntimeError):
    """Raised when a required secret cannot be resolved securely."""


class SecretBackendClient(Protocol):
    """Protocol for secret-manager client implementations (enables clean testing)."""

    def access_secret(self, project_id: str, secret_id: str, version: str = "latest") -> str:
        """Return secret string payload for the given secret identifier."""
        ...


def _validate_secret_coordinates(project_id: str, secret_id: str, version: str) -> None:
    if not _GCP_PROJECT_ID_RE.match(project_id):
        raise SecretResolutionError("Invalid GCP project_id format for Secret Manager lookup.")
    if not _GCP_SECRET_ID_RE.match(secret_id):
        raise SecretResolutionError("Invalid Secret Manager secret_id format.")
    if not _GCP_VERSION_RE.match(version):
        raise SecretResolutionError("Invalid Secret Manager version identifier.")


class GcpSecretManagerClient:
    """Thin wrapper around google-cloud-secret-manager with lazy import and input validation."""

    def access_secret(self, project_id: str, secret_id: str, version: str = "latest") -> str:
        _validate_secret_coordinates(project_id, secret_id, version)
        try:
            from google.cloud import secretmanager
        except ImportError as exc:
            raise SecretResolutionError(
                "google-cloud-secret-manager is not installed. Install with `pip install .[gcp]` "
                "or switch KAZE_SECRET_BACKEND=env for local development."
            ) from exc

        client = secretmanager.SecretManagerServiceClient()
        resource_name = f"projects/{project_id}/secrets/{secret_id}/versions/{version}"
        response = client.access_secret_version(request={"name": resource_name})
        return str(response.payload.data.decode("utf-8")).strip()


@dataclass
class SecretProvider:
    """Resolves application secrets via GCP Secret Manager or environment variables."""

    settings: KazeSettings
    gcp_client: SecretBackendClient | None = None
    _cache: dict[str, str] = field(default_factory=dict, repr=False)

    def get_secret(
        self,
        env_var_name: str,
        secret_id: str | None = None,
        *,
        required: bool = True,
    ) -> str | None:
        """Resolve a secret by name without ever logging its raw value.

        Args:
            env_var_name: Local environment variable name (e.g., ``GOOGLE_API_KEY``).
            secret_id: Secret Manager secret ID when ``secret_backend == "gcp_secret_manager"``.
            required: If True, raises ``SecretResolutionError`` when missing.

        Returns:
            The resolved secret string, or ``None`` if optional and unset.
        """
        cache_key = f"{self.settings.secret_backend}:{env_var_name}:{secret_id}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        value: str | None = None
        if self.settings.secret_backend == "gcp_secret_manager":
            project_id = self.settings.google_cloud_project
            if not project_id:
                raise SecretResolutionError(
                    "GOOGLE_CLOUD_PROJECT must be set when KAZE_SECRET_BACKEND=gcp_secret_manager."
                )
            resolved_secret_id = secret_id or env_var_name.lower().replace("_", "-")
            _validate_secret_coordinates(project_id, resolved_secret_id, "latest")
            client = self.gcp_client or GcpSecretManagerClient()
            value = client.access_secret(project_id=project_id, secret_id=resolved_secret_id)
        else:
            load_dotenv(override=False)
            raw = os.environ.get(env_var_name, "").strip()
            if raw and raw != "your-gemini-api-key-here":
                value = raw

        if not value:
            if required:
                raise SecretResolutionError(
                    f"Required secret '{env_var_name}' is not configured. "
                    "Set it in your gitignored .env file or configure GCP Secret Manager."
                )
            return None

        self._cache[cache_key] = value
        return value

    def inject_gemini_api_key(self) -> bool:
        """Ensure GOOGLE_API_KEY is injected into process env when not using Vertex AI.

        Returns:
            True if Vertex AI mode is active or an API key was resolved and injected;
            False when running in offline/test mode without credentials.
        """
        if self.settings.google_genai_use_vertexai:
            return True

        api_key = self.get_secret(
            env_var_name="GOOGLE_API_KEY",
            secret_id=self.settings.gemini_api_key_secret_id,
            required=False,
        )
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
            return True
        return False


def get_secret_provider(settings: KazeSettings | None = None) -> SecretProvider:
    """Create a SecretProvider bound to active settings."""
    return SecretProvider(settings=settings or get_settings())
