"""Care action and Dual HITL confirmation executor specialist (Gemini 2.5 Flash)."""

from __future__ import annotations

from google.adk.agents import LlmAgent

from kaze_triage_agent.config.settings import KazeSettings, get_settings
from kaze_triage_agent.prompts.actions import ACTION_EXECUTOR_INSTRUCTION
from kaze_triage_agent.tools.action_tools import (
    dispatch_emergency_contact_alert,
    search_synthetic_clinic_slots,
    submit_telehealth_appointment_booking,
)


def create_action_agent(settings: KazeSettings | None = None) -> LlmAgent:
    """Create the Flash-powered care action executor enforcing Dual HITL confirmation gates."""
    cfg = settings or get_settings()
    return LlmAgent(
        name="care_action_executor",
        model=cfg.flash_model,
        description=(
            "Searches synthetic telehealth clinic slots and executes high-stakes outbound "
            "actions (telehealth booking and emergency contact alerts) behind explicit "
            "Human-in-the-Loop confirmation gates."
        ),
        instruction=ACTION_EXECUTOR_INSTRUCTION,
        tools=[
            search_synthetic_clinic_slots,
            submit_telehealth_appointment_booking,
            dispatch_emergency_contact_alert,
        ],
    )
