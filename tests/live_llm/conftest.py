"""Shared fixtures and ADK Runner helpers for live Gemini API unit & integration tests."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.genai import types

from kaze_triage_agent.agent import build_kaze_app
from kaze_triage_agent.config.secrets import get_secret_provider
from kaze_triage_agent.config.settings import KazeSettings
from kaze_triage_agent.memory.memory_store import PersistentMemoryStore
from kaze_triage_agent.memory.session_factory import create_session_service
from kaze_triage_agent.plugins.async_memory import AsyncMemoryConsolidationPlugin


@pytest.fixture(scope="session")
def live_settings() -> KazeSettings:
    """Load KazeSettings from .env and ensure live Gemini credentials exist."""
    load_dotenv(override=False)
    settings = KazeSettings()
    has_creds = get_secret_provider(settings).inject_gemini_api_key()
    if not has_creds:
        pytest.skip(
            "Live Gemini API credentials not configured in .env (set GOOGLE_API_KEY or "
            "GOOGLE_GENAI_USE_VERTEXAI=true to execute @pytest.mark.live_llm tests)."
        )
    return settings


class LiveAgentHarness:
    """Isolated end-to-end ADK Runner harness with persistent SQLite sessions, memory, and MCP."""

    def __init__(self, settings: KazeSettings, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.sessions_db = tmp_path / "live_sessions.db"
        self.memory_db = tmp_path / "live_memory.db"
        self.settings = settings.model_copy(
            update={
                "session_db_url": f"sqlite+aiosqlite:///{self.sessions_db.as_posix()}",
                "memory_db_path": self.memory_db,
                "mcp_transport": "stdio",
                "otel_exporter": "none",
                "enable_cloud_dlp": False,
                "enable_model_armor": False,
            }
        )
        self.memory_store = PersistentMemoryStore(db_path=self.memory_db)
        self.app, self.root_agent = build_kaze_app(
            settings=self.settings,
            include_mcp=True,
            memory_store=self.memory_store,
        )
        self.session_service = create_session_service(self.settings)
        self.runner = Runner(app=self.app, session_service=self.session_service)

    async def create_session(
        self,
        *,
        user_id: str,
        session_id: str,
        initial_state: dict[str, Any] | None = None,
    ) -> Any:
        return await self.session_service.create_session(
            app_name=self.app.name,
            user_id=user_id,
            session_id=session_id,
            state=initial_state or {},
        )

    async def get_session(self, *, user_id: str, session_id: str) -> Any:
        return await self.session_service.get_session(
            app_name=self.app.name,
            user_id=user_id,
            session_id=session_id,
        )

    async def send_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        message: str | types.Content,
        invocation_id: str | None = None,
    ) -> dict[str, Any]:
        """Run a single user turn and return visible replies, tool calls, and HITL requests."""
        content = (
            types.Content(role="user", parts=[types.Part.from_text(text=message)])
            if isinstance(message, str)
            else message
        )
        run_kwargs: dict[str, Any] = {
            "user_id": user_id,
            "session_id": session_id,
            "new_message": content,
        }
        if invocation_id:
            run_kwargs["invocation_id"] = invocation_id

        texts: list[str] = []
        tool_calls: list[str] = []
        confirmation_request: dict[str, Any] | None = None
        last_invocation_id: str | None = invocation_id

        async for event in self.runner.run_async(**run_kwargs):
            ev_inv = getattr(event, "invocation_id", None)
            if ev_inv:
                last_invocation_id = ev_inv
            ev_content = getattr(event, "content", None)
            if not ev_content or not getattr(ev_content, "parts", None):
                continue
            for part in ev_content.parts:
                if getattr(part, "text", None) and not getattr(part, "thought", False):
                    texts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc and getattr(fc, "name", None):
                    tool_calls.append(fc.name)
                    if fc.name == "adk_request_confirmation":
                        confirmation_request = {
                            "call_id": getattr(fc, "id", "") or "",
                            "args": dict(getattr(fc, "args", None) or {}),
                            "invocation_id": last_invocation_id,
                        }

        return {
            "reply_text": "\n".join(texts).strip(),
            "tool_calls": tool_calls,
            "confirmation_request": confirmation_request,
            "invocation_id": last_invocation_id,
        }

    async def respond_to_hitl(
        self,
        *,
        user_id: str,
        session_id: str,
        confirmation_request: dict[str, Any],
        confirmed: bool,
    ) -> dict[str, Any]:
        """Resume a paused ADK HITL invocation with explicit approve/reject FunctionResponse."""
        payload = (
            confirmation_request.get("args", {})
            .get("toolConfirmation", {})
            .get("payload", {})
        )
        resume_msg = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=confirmation_request["call_id"],
                        name="adk_request_confirmation",
                        response={
                            "confirmed": confirmed,
                            "payload": payload,
                        },
                    )
                )
            ],
        )
        return await self.send_turn(
            user_id=user_id,
            session_id=session_id,
            message=resume_msg,
            invocation_id=confirmation_request.get("invocation_id"),
        )

    async def flush_async_memory(self) -> None:
        for plugin in self.app.plugins:
            if isinstance(plugin, AsyncMemoryConsolidationPlugin):
                await plugin.flush()

    async def close(self) -> None:
        await self.flush_async_memory()
        await self.runner.close()


@pytest.fixture()
async def live_harness_factory(
    live_settings: KazeSettings,
    tmp_path: Path,
) -> AsyncIterator[Callable[[], Awaitable[LiveAgentHarness]]]:
    """Yield a factory creating isolated LiveAgentHarness instances with guaranteed cleanup."""
    created: list[LiveAgentHarness] = []

    async def _create() -> LiveAgentHarness:
        sub_dir = tmp_path / f"run_{len(created)}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        harness = LiveAgentHarness(settings=live_settings, tmp_path=sub_dir)
        created.append(harness)
        return harness

    yield _create

    for harness in created:
        await harness.close()
