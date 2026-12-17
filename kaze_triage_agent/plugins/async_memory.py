"""ADK BasePlugin executing non-blocking async memory consolidation for authenticated users."""

from __future__ import annotations

import asyncio
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from kaze_triage_agent.memory.memory_store import PersistentMemoryStore
from kaze_triage_agent.observability.logging import get_logger
from kaze_triage_agent.observability.pii_redactor import (
    PiiRedactor,
    get_pii_redactor,
    pseudonymize_user_id,
)
from kaze_triage_agent.observability.tracing import get_tracer
from kaze_triage_agent.tools.intake_tools import resolve_authenticated_user_id


class AsyncMemoryConsolidationPlugin(BasePlugin):
    """Schedules non-blocking background consolidation of redacted clinical profile memory.

    Security invariants:
      - Fails closed (skips persistence) if no authenticated session user_id exists.
      - Never exports raw user_id to logs or OpenTelemetry spans (uses pseudonymized hash).
      - Logs background task failures instead of silently swallowing exceptions.
    """

    def __init__(
        self,
        memory_store: PersistentMemoryStore | None = None,
        redactor: PiiRedactor | None = None,
        *,
        target_agent_name: str = "kaze_triage_coordinator",
        name: str = "kaze_async_memory_consolidation_plugin",
    ) -> None:
        super().__init__(name=name)
        self.memory_store = memory_store or PersistentMemoryStore()
        self.redactor = redactor or get_pii_redactor()
        self.target_agent_name = target_agent_name
        self.logger = get_logger("kaze.async_memory")
        self.tracer = get_tracer("kaze_triage_agent")
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    def _on_task_done(self, task: asyncio.Task[Any]) -> None:
        self._pending_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self.logger.error(
                "async_memory_consolidation_failed",
                error_type=type(exc).__name__,
            )

    async def _consolidate_in_background(
        self,
        *,
        user_id: str,
        intake_snapshot: dict[str, Any],
        triage_snapshot: dict[str, Any] | None,
    ) -> None:
        pseudo_uid = pseudonymize_user_id(user_id)
        with self.tracer.start_as_current_span("kaze.memory.async_consolidate") as span:
            span.set_attribute("kaze.memory.user_pseudonym", pseudo_uid)
            # Run Cloud DLP asynchronously on free-text clinical lists before persisting
            allergies = [
                await self.redactor.redact_text_async(str(item))
                for item in (intake_snapshot.get("allergies") or [])
            ]
            comorbidities = [
                await self.redactor.redact_text_async(str(item))
                for item in (intake_snapshot.get("comorbidities") or [])
            ]
            symptoms = [
                await self.redactor.redact_text_async(str(item))
                for item in (intake_snapshot.get("primary_symptoms") or [])
            ]

            timeline_entry: dict[str, Any] | None = None
            if symptoms or intake_snapshot.get("peak_temperature_celsius") is not None:
                timeline_entry = {
                    "primary_symptoms": symptoms,
                    "peak_temperature_celsius": intake_snapshot.get("peak_temperature_celsius"),
                    "onset_hours": intake_snapshot.get("onset_hours"),
                    "triage_level": (triage_snapshot or {}).get("triage_level"),
                }

            profile = await asyncio.to_thread(
                self.memory_store.merge_and_save,
                user_id,
                allergies=allergies,
                comorbidities=comorbidities,
                timeline_entry=timeline_entry,
            )
            self.logger.info(
                "async_memory_consolidated",
                user_pseudonym=pseudo_uid,
                allergy_count=len(profile.allergies),
                comorbidity_count=len(profile.comorbidities),
                timeline_entries=len(profile.symptom_timeline),
            )

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        if agent.name != self.target_agent_name:
            return None

        intake = callback_context.state.get("intake")
        if not isinstance(intake, dict) or not intake:
            return None

        user_id = resolve_authenticated_user_id(callback_context)
        if not user_id:
            self.logger.warning("async_memory_skipped_unauthenticated")
            return None

        intake_copy = dict(intake)
        triage_raw = callback_context.state.get("triage_assessment")
        triage_copy = dict(triage_raw) if isinstance(triage_raw, dict) else None

        task = asyncio.create_task(
            self._consolidate_in_background(
                user_id=user_id,
                intake_snapshot=intake_copy,
                triage_snapshot=triage_copy,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._on_task_done)
        return None

    async def flush(self) -> None:
        """Wait for all scheduled background memory consolidation tasks to finish."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)
