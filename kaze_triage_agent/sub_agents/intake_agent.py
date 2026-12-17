"""Symptom intake and deterministic red-flag screening specialist (Gemini 2.5 Flash)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset

from kaze_triage_agent.config.settings import KazeSettings, get_settings
from kaze_triage_agent.prompts.intake import INTAKE_SPECIALIST_INSTRUCTION
from kaze_triage_agent.tools.intake_tools import (
    assess_intake_completeness,
    record_structured_symptom_intake,
)
from kaze_triage_agent.tools.mcp_client import create_guideline_mcp_toolset


def create_intake_agent(
    settings: KazeSettings | None = None,
    *,
    include_mcp: bool = True,
) -> LlmAgent:
    """Create the Flash-powered symptom intake and red-flag screening specialist."""
    cfg = settings or get_settings()
    tools: list[Callable[..., Any] | BaseTool | BaseToolset] = [
        record_structured_symptom_intake,
        assess_intake_completeness,
    ]
    if include_mcp:
        tools.append(
            create_guideline_mcp_toolset(
                cfg,
                tool_filter=["evaluate_emergency_red_flags"],
            )
        )

    return LlmAgent(
        name="symptom_intake_specialist",
        model=cfg.flash_model,
        description=(
            "Extracts structured cold/URI symptom intake from Japanese user utterances, "
            "runs deterministic emergency red-flag screening FIRST via MCP, and assesses "
            "intake completeness to drive interactive follow-up questions."
        ),
        instruction=INTAKE_SPECIALIST_INSTRUCTION,
        tools=tools,
    )
