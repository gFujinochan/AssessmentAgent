"""Structured JSON logging powered by structlog with post-traceback PII scrubbing and trace IDs.

Both application structlog loggers and third-party stdlib loggers (SQLAlchemy, httpx,
google-adk, mcp) route through a dynamic stderr JSON handler with PII/PHI scrubbing
applied AFTER exception traceback formatting.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog
from opentelemetry import trace

from kaze_triage_agent.config.settings import KazeSettings, get_settings
from kaze_triage_agent.observability.pii_redactor import PiiRedactor

_CONFIGURED = False


class _DynamicStderrHandler(logging.Handler):
    """Writes formatted log records to the active ``sys.stderr`` (safe across test capture swaps)."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()
        except Exception:
            self.handleError(record)


def _inject_otel_trace_context(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Attach active OpenTelemetry trace_id and span_id to every JSON log entry."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span else None
    if ctx and ctx.is_valid:
        event_dict.setdefault("trace_id", f"{ctx.trace_id:032x}")
        event_dict.setdefault("span_id", f"{ctx.span_id:016x}")
    return event_dict


def _make_pii_processor(redactor: PiiRedactor) -> structlog.typing.Processor:
    def _scrub_event_dict(
        _logger: Any,
        _method_name: str,
        event_dict: MutableMapping[str, Any],
    ) -> MutableMapping[str, Any]:
        scrubbed = redactor.redact_mapping(dict(event_dict))
        event_dict.clear()
        event_dict.update(scrubbed)
        return event_dict

    return _scrub_event_dict


def configure_structured_logging(
    settings: KazeSettings | None = None,
    *,
    force: bool = False,
) -> None:
    """Configure structlog and stdlib logging to emit PII-redacted JSON logs."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    cfg = settings or get_settings()
    # Use fast local deterministic PII redactor in logging pipeline (Cloud DLP runs async at ingress/memory)
    redactor = PiiRedactor(enable_cloud_dlp=False)
    log_level = getattr(logging, cfg.log_level.upper(), logging.INFO)
    pii_processor = _make_pii_processor(redactor)

    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _inject_otel_trace_context,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        # IMPORTANT: PII processor runs AFTER format_exc_info so exception tracebacks are scrubbed
        pii_processor,
    ]

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
    )
    handler = _DynamicStderrHandler()
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )
    _CONFIGURED = True


def get_logger(name: str = "kaze_triage_agent") -> Any:
    """Return a bound structured JSON logger."""
    configure_structured_logging()
    return structlog.get_logger(name)
