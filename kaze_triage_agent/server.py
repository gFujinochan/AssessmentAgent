"""Hardened production ASGI entrypoint wrapping ADK FastAPI with IAP identity binding.

Security properties:
  1. Configures structured JSON logging and PII-redacting OpenTelemetry BEFORE ADK initializes.
  2. Resolves ``session_db_url`` in-process via Secret Manager (never passed in CLI argv).
  3. Enforces per-user identity binding on ``/apps/.../users/{user_id}/...`` routes when
     ``KAZE_ENFORCE_IDENTITY_HEADER=true`` (Cloud Run behind IAP / API Gateway), returning
     HTTP 401 on missing identity and HTTP 403 on cross-user IDOR attempts.
"""

from __future__ import annotations

import os
import re
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from google.adk.cli.fast_api import get_fast_api_app

from kaze_triage_agent.config.secrets import get_secret_provider
from kaze_triage_agent.config.settings import PROJECT_ROOT, KazeSettings, get_settings
from kaze_triage_agent.memory.session_factory import resolve_session_db_url
from kaze_triage_agent.observability.logging import configure_structured_logging, get_logger
from kaze_triage_agent.observability.tracing import configure_tracing

_USER_ROUTE_RE = re.compile(r"/apps/[^/]+/users/([^/]+)(?:/|$)")


def extract_authenticated_subject(request: Request) -> str | None:
    """Extract authenticated user identity injected by Cloud IAP or API Gateway."""
    iap_email = request.headers.get("X-Goog-Authenticated-User-Email", "").strip()
    if iap_email:
        # Cloud IAP format: "accounts.google.com:user@example.com"
        return iap_email.split(":", 1)[-1].strip()
    gw_sub = request.headers.get("X-Authenticated-User-Id", "").strip()
    if gw_sub:
        return gw_sub
    return None


def create_production_app(
    settings: KazeSettings | None = None,
    *,
    enforce_identity_header: bool | None = None,
) -> FastAPI:
    """Construct the hardened FastAPI ASGI app for Cloud Run deployment."""
    cfg = settings or get_settings()

    # Initialize tracing & logging BEFORE ADK loads agents or telemetry
    configure_tracing(cfg)
    configure_structured_logging(cfg)
    get_secret_provider(cfg).inject_gemini_api_key()
    logger = get_logger("kaze.server")

    session_uri = resolve_session_db_url(cfg)
    enforce_auth = (
        enforce_identity_header
        if enforce_identity_header is not None
        else os.environ.get("KAZE_ENFORCE_IDENTITY_HEADER", "false").lower() == "true"
    )

    api_app = get_fast_api_app(
        agents_dir=str(PROJECT_ROOT),
        session_service_uri=session_uri,
        web=False,
    )

    @api_app.middleware("http")
    async def enforce_user_identity_binding(request: Request, call_next: Any) -> Any:
        if not enforce_auth:
            return await call_next(request)

        match = _USER_ROUTE_RE.search(request.url.path)
        if match:
            requested_user = match.group(1)
            auth_subject = extract_authenticated_subject(request)
            if not auth_subject:
                logger.warning("http_identity_missing", path=request.url.path)
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Authenticated user identity header is required."},
                )
            if requested_user != auth_subject:
                logger.warning("http_cross_user_idor_blocked", path=request.url.path)
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Access denied: path user_id does not match authenticated user."},
                )
        return await call_next(request)

    return api_app


def get_asgi_app() -> FastAPI:
    """Lazy ASGI app factory for uvicorn ``--factory``."""
    return create_production_app()
