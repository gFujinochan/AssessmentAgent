"""ADK BasePlugin for structured JSON logging, Intent-vs-Outcome capture, and OpenTelemetry tracing.

Ensures:
  - Explicit ``tool_intent`` and ``tool_outcome`` log pairs with redacted arguments/summaries
  - Reliable extraction and sticky monotonic retention of MCP red-flag evaluations
  - Concurrency-safe span tracking with guaranteed closure in error callbacks
  - Redacted OpenTelemetry error status descriptions (no raw PII in Cloud Trace)
"""

from __future__ import annotations

import json
import time
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry.trace import Span, StatusCode

from kaze_triage_agent.observability.logging import get_logger
from kaze_triage_agent.observability.pii_redactor import PiiRedactor, get_pii_redactor
from kaze_triage_agent.observability.tracing import get_tracer
from mcp_guideline_server.red_flag_rules import TRIAGE_SEVERITY_ORDER

_TOOL_INTENT_DESCRIPTIONS: dict[str, str] = {
    "load_patient_memory_context": "Load PII-redacted longitudinal health profile for authenticated session user",
    "record_structured_symptom_intake": "Validate, scrub, and merge incremental Japanese symptom intake into session state",
    "assess_intake_completeness": "Deterministically verify whether clinical intake is sufficient or requires follow-up questions",
    "evaluate_emergency_red_flags": "Deterministically screen symptoms and vitals for emergency 119 / #7119 red flags via MCP",
    "search_clinical_triage_guidelines": "Retrieve curated public cold/URI clinical guidelines with citations via MCP",
    "check_otc_caution_rules": "Check non-prescriptive OTC medication safety precautions for patient risk factors via MCP",
    "generate_japanese_previsit_memo": "Compile grounded, PII-redacted Japanese Pre-Visit Clinic Memo (問診メモ)",
    "search_synthetic_clinic_slots": "Query available synthetic telehealth clinic appointment slots",
    "submit_telehealth_appointment_booking": "Gate and execute synthetic telehealth booking behind tamper-resistant HITL confirmation",
    "dispatch_emergency_contact_alert": "Gate and execute synthetic emergency contact alert behind tamper-resistant HITL confirmation",
}


def _extract_mcp_result_payload(result: Any) -> dict[str, Any] | None:
    """Extract structured JSON payload from direct dict, FastMCP structuredContent, or MCP content[].text."""
    if not isinstance(result, dict):
        return None
    if "has_emergency_red_flag" in result:
        return result
    structured = result.get("structuredContent") or result.get("structured_content")
    if isinstance(structured, dict) and "has_emergency_red_flag" in structured:
        return structured
    content_items = result.get("content")
    if isinstance(content_items, list):
        for item in content_items:
            text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
            if isinstance(text, str) and text.strip().startswith("{"):
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict) and "has_emergency_red_flag" in parsed:
                        return parsed
                except json.JSONDecodeError:
                    continue
    return None


def _summarize_tool_outcome(result: Any) -> tuple[str, str]:
    """Extract a structured outcome status and concise safe summary from tool result."""
    if isinstance(result, dict):
        payload = _extract_mcp_result_payload(result) or result
        status = str(payload.get("status", "ok"))
        if "error_code" in payload:
            return f"error:{payload['error_code']}", str(payload.get("message", ""))
        if "recommended_floor_level" in payload:
            return (
                status,
                f"floor_level={payload['recommended_floor_level']}, emergency={payload.get('has_emergency_red_flag')}",
            )
        if "is_ready_for_triage" in payload:
            return (
                status,
                f"ready={payload['is_ready_for_triage']}, score={payload.get('completeness_score')}, missing={payload.get('missing_mandatory_fields')}",
            )
        if "booking_id" in payload:
            return status, f"booking_id={payload.get('booking_id')}, slot={payload.get('slot_id')}"
        if "alert_id" in payload:
            return status, f"alert_id={payload.get('alert_id')}, recipient={payload.get('recipient_label')}"
        if "total_matched" in payload:
            return status, f"guidelines_matched={payload['total_matched']}"
        if "caution_count" in payload:
            return status, f"otc_cautions={payload['caution_count']}"
        return status, f"keys={sorted(payload.keys())}"
    return "ok", type(result).__name__


class ObservabilityAndIntentPlugin(BasePlugin):
    """Captures structured JSON logs, explicit Intent vs. Outcome pairs, and OpenTelemetry spans."""

    def __init__(
        self,
        *,
        redactor: PiiRedactor | None = None,
        name: str = "kaze_observability_intent_plugin",
    ) -> None:
        super().__init__(name=name)
        self.redactor = redactor or get_pii_redactor()
        self.logger = get_logger("kaze.observability")
        self.tracer = get_tracer("kaze_triage_agent")
        self._agent_spans: dict[str, tuple[Span, float]] = {}
        self._tool_spans: dict[str, tuple[Span, float]] = {}

    def _tool_span_key(self, tool_context: ToolContext, tool_name: str) -> str:
        fc_id = getattr(tool_context, "function_call_id", None)
        if fc_id:
            return f"{tool_context.invocation_id}:{tool_name}:{fc_id}"
        return f"{tool_context.invocation_id}:{tool_name}"

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        key = f"{callback_context.invocation_id}:{agent.name}"
        span = self.tracer.start_span(
            f"kaze.agent.{agent.name}",
            attributes={
                "kaze.agent.name": agent.name,
                "kaze.invocation_id": callback_context.invocation_id,
            },
        )
        self._agent_spans[key] = (span, time.perf_counter())
        self.logger.info(
            "agent_intent",
            agent_name=agent.name,
            invocation_id=callback_context.invocation_id,
            intended_action=f"execute_agent:{agent.name}",
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        key = f"{callback_context.invocation_id}:{agent.name}"
        span_entry = self._agent_spans.pop(key, None)
        duration_ms = 0.0
        if span_entry:
            span, started = span_entry
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            span.set_attribute("kaze.duration_ms", duration_ms)
            span.set_status(StatusCode.OK)
            span.end()

        triage_level = (callback_context.state.get("triage_assessment") or {}).get("triage_level")
        self.logger.info(
            "agent_outcome",
            agent_name=agent.name,
            invocation_id=callback_context.invocation_id,
            outcome_status="completed",
            duration_ms=duration_ms,
            triage_level=triage_level,
        )
        return None

    async def on_agent_error_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
        error: Exception,
    ) -> None:
        """Guarantee agent OTel span closure and safe error logging on unexpected exceptions."""
        key = f"{callback_context.invocation_id}:{agent.name}"
        span_entry = self._agent_spans.pop(key, None)
        if span_entry:
            span, started = span_entry
            span.set_attribute("kaze.duration_ms", round((time.perf_counter() - started) * 1000.0, 2))
            span.set_status(StatusCode.ERROR, type(error).__name__)
            span.end()
        self.logger.error(
            "agent_outcome",
            agent_name=agent.name,
            invocation_id=callback_context.invocation_id,
            outcome_status=f"exception:{type(error).__name__}",
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        tool_name = tool.name
        span_key = self._tool_span_key(tool_context, tool_name)
        span = self.tracer.start_span(
            f"kaze.tool.{tool_name}",
            attributes={
                "kaze.tool.name": tool_name,
                "kaze.agent.name": tool_context.agent_name,
                "kaze.invocation_id": tool_context.invocation_id,
            },
        )
        self._tool_spans[span_key] = (span, time.perf_counter())

        redacted_args = self.redactor.redact_mapping(tool_args)
        intent_desc = _TOOL_INTENT_DESCRIPTIONS.get(
            tool_name, f"Invoke tool {tool_name} within {tool_context.agent_name}"
        )
        self.logger.info(
            "tool_intent",
            agent_name=tool_context.agent_name,
            invocation_id=tool_context.invocation_id,
            intended_tool=tool_name,
            intent_description=intent_desc,
            redacted_args=redacted_args,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        tool_name = tool.name
        span_key = self._tool_span_key(tool_context, tool_name)
        span_entry = self._tool_spans.pop(span_key, None)
        duration_ms = 0.0
        outcome_status, raw_summary = _summarize_tool_outcome(result)
        redacted_summary = self.redactor.redact_text(raw_summary)

        # Synchronize MCP red-flag evaluations monotonically into session state (sticky emergency floor)
        if tool_name == "evaluate_emergency_red_flags":
            payload = _extract_mcp_result_payload(result)
            if payload is not None:
                prev = tool_context.state.get("red_flags") or {}
                prev_emergency = bool(prev.get("has_emergency_red_flag", False))
                new_emergency = bool(payload.get("has_emergency_red_flag", False))
                prev_floor = str(prev.get("recommended_floor_level", "SELF_CARE_MONITOR"))
                new_floor = str(payload.get("recommended_floor_level", "SELF_CARE_MONITOR"))
                sticky_floor = (
                    new_floor
                    if TRIAGE_SEVERITY_ORDER.get(new_floor, 0)
                    >= TRIAGE_SEVERITY_ORDER.get(prev_floor, 0)
                    else prev_floor
                )
                if prev_emergency or new_emergency:
                    sticky_floor = "EMERGENCY_119"
                tool_context.state["red_flags"] = {
                    "has_emergency_red_flag": prev_emergency or new_emergency,
                    "recommended_floor_level": sticky_floor,
                    "emergency_numbers": payload.get("emergency_numbers", ["119", "#7119"]),
                }

        if span_entry:
            span, started = span_entry
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            span.set_attribute("kaze.duration_ms", duration_ms)
            span.set_attribute("kaze.outcome_status", outcome_status)
            if outcome_status.startswith("error"):
                span.set_status(StatusCode.ERROR, redacted_summary)
            else:
                span.set_status(StatusCode.OK)
            span.end()

        self.logger.info(
            "tool_outcome",
            agent_name=tool_context.agent_name,
            invocation_id=tool_context.invocation_id,
            tool_name=tool_name,
            outcome_status=outcome_status,
            duration_ms=duration_ms,
            redacted_result_summary=redacted_summary,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Guarantee tool OTel span closure and redacted error outcome logging when a tool raises."""
        tool_name = tool.name
        span_key = self._tool_span_key(tool_context, tool_name)
        span_entry = self._tool_spans.pop(span_key, None)
        duration_ms = 0.0
        err_type = type(error).__name__
        if span_entry:
            span, started = span_entry
            duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            span.set_attribute("kaze.duration_ms", duration_ms)
            span.set_status(StatusCode.ERROR, err_type)
            span.end()

        self.logger.error(
            "tool_outcome",
            agent_name=tool_context.agent_name,
            invocation_id=tool_context.invocation_id,
            tool_name=tool_name,
            outcome_status=f"exception:{err_type}",
            duration_ms=duration_ms,
        )
        return None
