"""Root ADK App assembly for Kaze Triage Agent.

Wires together:
  - Secure secret resolution (Secret Manager / local .env)
  - Structured JSON logging & OpenTelemetry tracing
  - 4-agent Coordinator + Specialist topology with Flash/Pro strategic model routing
  - ADK EventsCompactionConfig (History Compaction)
  - ADK ResumabilityConfig (Dual HITL confirmation pause/resume)
  - 3 Global BasePlugins (ClinicalSafetyGuardrail, ObservabilityAndIntent, AsyncMemoryConsolidation)
"""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini

from kaze_triage_agent.config.secrets import get_secret_provider
from kaze_triage_agent.config.settings import KazeSettings, get_settings
from kaze_triage_agent.memory.memory_store import PersistentMemoryStore
from kaze_triage_agent.observability.logging import configure_structured_logging
from kaze_triage_agent.observability.tracing import configure_tracing
from kaze_triage_agent.plugins.async_memory import AsyncMemoryConsolidationPlugin
from kaze_triage_agent.plugins.observability_intent import ObservabilityAndIntentPlugin
from kaze_triage_agent.plugins.safety_guardrail import ClinicalSafetyGuardrailPlugin
from kaze_triage_agent.prompts.coordinator import COORDINATOR_INSTRUCTION
from kaze_triage_agent.sub_agents.action_agent import create_action_agent
from kaze_triage_agent.sub_agents.intake_agent import create_intake_agent
from kaze_triage_agent.sub_agents.triage_agent import create_triage_agent
from kaze_triage_agent.tools.intake_tools import (
    assess_intake_completeness,
    load_patient_memory_context,
)


def build_kaze_app(
    settings: KazeSettings | None = None,
    *,
    include_mcp: bool = True,
    memory_store: PersistentMemoryStore | None = None,
) -> tuple[App, LlmAgent]:
    """Construct the complete Kaze Triage ADK App and root coordinator agent."""
    cfg = settings or get_settings()

    # Bootstrap secure secret injection, structured JSON logging, and OTel tracing
    get_secret_provider(cfg).inject_gemini_api_key()
    configure_structured_logging(cfg)
    configure_tracing(cfg)

    intake_agent = create_intake_agent(cfg, include_mcp=include_mcp)
    triage_agent = create_triage_agent(cfg, include_mcp=include_mcp)
    action_agent = create_action_agent(cfg)

    coordinator = LlmAgent(
        name="kaze_triage_coordinator",
        model=cfg.flash_model,
        description=(
            "Root Japanese-speaking care-navigation coordinator conducting interactive "
            "symptom intake with deterministic completeness checks and delegating to "
            "red-flag screening, Pro guideline reasoning, and HITL action specialists."
        ),
        instruction=COORDINATOR_INSTRUCTION,
        tools=[
            load_patient_memory_context,
            assess_intake_completeness,
        ],
        sub_agents=[
            intake_agent,
            triage_agent,
            action_agent,
        ],
    )

    safety_plugin = ClinicalSafetyGuardrailPlugin(cfg)
    observability_plugin = ObservabilityAndIntentPlugin()
    async_memory_plugin = AsyncMemoryConsolidationPlugin(
        memory_store=memory_store or PersistentMemoryStore(db_path=cfg.memory_db_path)
    )

    adk_app = App(
        name="kaze_triage_agent",
        root_agent=coordinator,
        plugins=[
            safety_plugin,
            observability_plugin,
            async_memory_plugin,
        ],
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=cfg.compaction_interval,
            overlap_size=cfg.compaction_overlap_size,
            summarizer=LlmEventSummarizer(llm=Gemini(model=cfg.flash_model)),
        ),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    return adk_app, coordinator


# Module-level exports discovered automatically by `adk web`, `adk run`, and `adk eval`
app, root_agent = build_kaze_app()
