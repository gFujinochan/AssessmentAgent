"""OpenTelemetry distributed tracing setup with immutable PII/PHI span & event redaction."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Status

from kaze_triage_agent.config.settings import KazeSettings, get_settings
from kaze_triage_agent.observability.pii_redactor import (
    _SENSITIVE_KEY_TOKENS,
    PiiRedactor,
)

_TRACING_CONFIGURED = False


def _scrub_span_attributes(
    attributes: Any,
    redactor: PiiRedactor,
) -> dict[str, Any]:
    """Scrub string attributes, sequence-of-string attributes, and sensitive keys."""
    if not attributes:
        return {}
    scrubbed: dict[str, Any] = {}
    for key, val in attributes.items():
        key_lower = str(key).lower()
        if any(token in key_lower for token in _SENSITIVE_KEY_TOKENS):
            scrubbed[key] = "[REDACTED_SENSITIVE_FIELD]"
        elif isinstance(val, str):
            scrubbed[key] = redactor.redact_text(val)
        elif isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
            scrubbed[key] = tuple(
                redactor.redact_text(item) if isinstance(item, str) else item for item in val
            )
        else:
            scrubbed[key] = val
    return scrubbed


class RedactingSpanProcessor(SpanProcessor):
    """Builds a fully scrubbed ReadableSpan copy (attributes, events, status) before export."""

    def __init__(self, inner: SpanProcessor, redactor: PiiRedactor | None = None) -> None:
        self._inner = inner
        # Always use fast local deterministic redaction on high-frequency telemetry spans
        self._redactor = redactor or PiiRedactor(enable_cloud_dlp=False)

    def on_start(self, span: Span, parent_context: otel_context.Context | None = None) -> None:
        self._inner.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        attrs = _scrub_span_attributes(span.attributes, self._redactor)

        scrubbed_events: list[Event] = []
        for ev in span.events or ():
            ev_attrs = _scrub_span_attributes(ev.attributes, self._redactor)
            scrubbed_events.append(
                Event(
                    name=self._redactor.redact_text(ev.name),
                    attributes=ev_attrs,
                    timestamp=ev.timestamp,
                )
            )

        status = span.status
        if status and status.description:
            status = Status(
                status_code=status.status_code,
                description=self._redactor.redact_text(status.description),
            )

        redacted_span = ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=attrs,
            events=scrubbed_events,
            links=span.links,
            kind=span.kind,
            status=status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )
        self._inner.on_end(redacted_span)

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


def configure_tracing(
    settings: KazeSettings | None = None,
    *,
    custom_exporter: SpanExporter | None = None,
    force: bool = False,
) -> TracerProvider:
    """Initialize OpenTelemetry TracerProvider with PII-redacting span processors."""
    global _TRACING_CONFIGURED
    cfg = settings or get_settings()

    # Disable both GenAI OTel and ADK legacy span content capture to keep PHI out of Cloud Trace
    if not cfg.otel_capture_content:
        os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = "false"
        os.environ["ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"] = "false"
        os.environ["ADK_TELEMETRY_IGNORE_RUN_CONFIG"] = "true"

    # Use fast local redactor for telemetry spans (Cloud DLP runs async at ingress/memory boundaries)
    local_redactor = PiiRedactor(enable_cloud_dlp=False)
    existing = trace.get_tracer_provider()
    if isinstance(existing, TracerProvider):
        if custom_exporter is not None:
            existing.add_span_processor(
                RedactingSpanProcessor(SimpleSpanProcessor(custom_exporter), local_redactor)
            )
        _TRACING_CONFIGURED = True
        return existing

    resource = Resource.create(
        {
            "service.name": "kaze-triage-agent",
            "service.version": "0.1.0",
            "deployment.environment": "gcp" if cfg.google_genai_use_vertexai else "local",
        }
    )
    provider = TracerProvider(resource=resource)

    if custom_exporter is not None:
        provider.add_span_processor(
            RedactingSpanProcessor(SimpleSpanProcessor(custom_exporter), local_redactor)
        )
    elif cfg.otel_exporter == "console":
        provider.add_span_processor(
            RedactingSpanProcessor(SimpleSpanProcessor(ConsoleSpanExporter()), local_redactor)
        )
    elif cfg.otel_exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            RedactingSpanProcessor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=cfg.otel_otlp_endpoint)),
                local_redactor,
            )
        )
    elif cfg.otel_exporter == "cloud_trace":
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

            provider.add_span_processor(
                RedactingSpanProcessor(
                    BatchSpanProcessor(CloudTraceSpanExporter(project_id=cfg.google_cloud_project)),
                    local_redactor,
                )
            )
        except ImportError:
            sys.stderr.write(
                '{"event":"cloud_trace_exporter_unavailable","action":"tracing_export_disabled"}\n'
            )

    trace.set_tracer_provider(provider)
    _TRACING_CONFIGURED = True
    return provider


def get_tracer(name: str = "kaze_triage_agent") -> trace.Tracer:
    """Return an OpenTelemetry tracer bound to Kaze Triage Agent."""
    configure_tracing()
    return trace.get_tracer(name)
