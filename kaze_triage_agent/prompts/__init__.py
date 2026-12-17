"""System instruction constitution and specialist agent prompts."""

from kaze_triage_agent.prompts.actions import ACTION_EXECUTOR_INSTRUCTION
from kaze_triage_agent.prompts.constitution import CLINICAL_SAFETY_CONSTITUTION
from kaze_triage_agent.prompts.coordinator import COORDINATOR_INSTRUCTION
from kaze_triage_agent.prompts.intake import INTAKE_SPECIALIST_INSTRUCTION
from kaze_triage_agent.prompts.triage import TRIAGE_REASONER_INSTRUCTION

__all__ = [
    "ACTION_EXECUTOR_INSTRUCTION",
    "CLINICAL_SAFETY_CONSTITUTION",
    "COORDINATOR_INSTRUCTION",
    "INTAKE_SPECIALIST_INSTRUCTION",
    "TRIAGE_REASONER_INSTRUCTION",
]
