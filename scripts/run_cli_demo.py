"""Interactive Japanese CLI demo runner supporting ADK HITL pause/resume confirmation."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from typing import Any

from google.adk.runners import Runner
from google.genai import types

from kaze_triage_agent.agent import app
from kaze_triage_agent.config.secrets import get_secret_provider
from kaze_triage_agent.config.settings import get_settings
from kaze_triage_agent.memory.session_factory import create_session_service
from kaze_triage_agent.plugins.async_memory import AsyncMemoryConsolidationPlugin


def _find_confirmation_request(event: Any) -> tuple[str, dict[str, Any]] | None:
    """Detect ADK adk_request_confirmation synthetic function call in an event."""
    content = getattr(event, "content", None)
    if not content or not getattr(content, "parts", None):
        return None
    for part in content.parts:
        fc = getattr(part, "function_call", None)
        if fc and getattr(fc, "name", "") == "adk_request_confirmation":
            call_id = getattr(fc, "id", "") or ""
            args = dict(getattr(fc, "args", None) or {})
            return call_id, args
    return None


def _extract_text(event: Any) -> str:
    content = getattr(event, "content", None)
    if not content or not getattr(content, "parts", None):
        return ""
    texts = [p.text for p in content.parts if getattr(p, "text", None)]
    return "\n".join(texts).strip()


async def run_interactive_session() -> None:
    """Run an interactive Japanese triage session with persistent SQLite sessions and HITL."""
    settings = get_settings()
    has_creds = get_secret_provider(settings).inject_gemini_api_key()
    if not has_creds:
        sys.stderr.write(
            "ERROR: GOOGLE_API_KEY is not configured. Copy .env.example to .env and set "
            "GOOGLE_API_KEY (or set GOOGLE_GENAI_USE_VERTEXAI=true with ADC).\n"
        )
        raise SystemExit(1)

    session_service = create_session_service(settings)
    runner = Runner(app=app, session_service=session_service)

    user_id = "demo-user-001"
    session_id = f"sess-{uuid.uuid4().hex[:8]}"
    await session_service.create_session(
        app_name=app.name,
        user_id=user_id,
        session_id=session_id,
    )

    sys.stdout.write("=== Kaze Triage Agent (Interactive CLI Demo) ===\n")
    sys.stdout.write("日本語で症状を入力してください（終了: exit / quit）\n\n")

    try:
        while True:
            try:
                user_input = input("You> ").strip()
            except EOFError:
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "q"}:
                break

            pending_message: types.Content | None = types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_input)],
            )
            invocation_id: str | None = None

            while pending_message is not None:
                next_message: types.Content | None = None
                run_kwargs: dict[str, Any] = {
                    "user_id": user_id,
                    "session_id": session_id,
                    "new_message": pending_message,
                }
                if invocation_id:
                    run_kwargs["invocation_id"] = invocation_id

                async for event in runner.run_async(**run_kwargs):
                    text = _extract_text(event)
                    if text:
                        sys.stdout.write(f"\nKaze[{event.author}]> {text}\n")

                    conf_req = _find_confirmation_request(event)
                    if conf_req:
                        call_id, conf_args = conf_req
                        invocation_id = getattr(event, "invocation_id", None)
                        sys.stdout.write("\n--- [HUMAN-IN-THE-LOOP CONFIRMATION REQUIRED] ---\n")
                        sys.stdout.write(json.dumps(conf_args, ensure_ascii=False, indent=2) + "\n")
                        decision = input("Approve this action? [y/N]> ").strip().lower()
                        approved = decision in {"y", "yes", "はい"}
                        next_message = types.Content(
                            role="user",
                            parts=[
                                types.Part(
                                    function_response=types.FunctionResponse(
                                        id=call_id,
                                        name="adk_request_confirmation",
                                        response={
                                            "confirmed": approved,
                                            "payload": conf_args.get("toolConfirmation", {}).get("payload", {}),
                                        },
                                    )
                                )
                            ],
                        )
                pending_message = next_message
                sys.stdout.write("\n")
    finally:
        for plugin in app.plugins:
            if isinstance(plugin, AsyncMemoryConsolidationPlugin):
                await plugin.flush()


if __name__ == "__main__":
    asyncio.run(run_interactive_session())
