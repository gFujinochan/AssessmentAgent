"""Factory for ADK persistent DatabaseSessionService with Secret Manager & permission hardening."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

from google.adk.sessions import DatabaseSessionService

from kaze_triage_agent.config.secrets import get_secret_provider
from kaze_triage_agent.config.settings import KazeSettings, get_settings


def _ensure_sqlite_parent_dir(db_url: str) -> Path | None:
    """Create restricted parent directory (0o700) and pre-create local SQLite DB at 0o600."""
    for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
        if db_url.startswith(prefix):
            raw_path = db_url[len(prefix) :]
            if raw_path and raw_path != ":memory:":
                db_path = Path(raw_path).expanduser().resolve()
                db_path.parent.mkdir(parents=True, exist_ok=True)
                with contextlib.suppress(OSError):
                    os.chmod(db_path.parent, 0o700)
                if not db_path.exists():
                    with contextlib.suppress(OSError):
                        fd = os.open(db_path, os.O_CREAT | os.O_RDWR, 0o600)
                        os.close(fd)
                with contextlib.suppress(OSError):
                    os.chmod(db_path, 0o600)
                return db_path
            return None
    return None


def resolve_session_db_url(settings: KazeSettings) -> str:
    """Resolve session DB URL from Secret Manager when configured in GCP mode."""
    if settings.secret_backend == "gcp_secret_manager":
        provider = get_secret_provider(settings)
        secret_url = provider.get_secret(
            env_var_name="KAZE_SESSION_DB_URL",
            secret_id=settings.session_db_url_secret_id,
            required=False,
        )
        if secret_url:
            return secret_url
    return settings.session_db_url


def create_session_service(settings: KazeSettings | None = None) -> DatabaseSessionService:
    """Create an ADK DatabaseSessionService backed by SQLite locally or Cloud SQL in GCP."""
    cfg = settings or get_settings()
    db_url = resolve_session_db_url(cfg)
    _ensure_sqlite_parent_dir(db_url)
    return DatabaseSessionService(db_url=db_url)
