"""Guideline-grounded triage reasoning specialist (Gemini 2.5 Pro)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset

from kaze_triage_agent.config.settings import KazeSettings, get_settings
from kaze_triage_agent.prompts.triage import TRIAGE_REASONER_INSTRUCTION
from kaze_triage_agent.tools.mcp_client import create_guideline_mcp_toolset
from kaze_triage_agent.tools.memo_tools import generate_japanese_previsit_memo


def create_triage_agent(
    settings: KazeSettings | None = None,
    *,
    include_mcp: bool = True,
) -> LlmAgent:
    """Create the Pro-powered clinical guideline synthesis and triage specialist."""
    cfg = settings or get_settings()
    tools: list[Callable[..., Any] | BaseTool | BaseToolset] = [generate_japanese_previsit_memo]
    if include_mcp:
        tools.append(
            create_guideline_mcp_toolset(
                cfg,
                tool_filter=[
                    "search_clinical_triage_guidelines",
                    "check_otc_caution_rules",
                ],
            )
        )

    return LlmAgent(
        name="guideline_triage_reasoner",
        model=cfg.pro_model,
        description=(
            "Performs multi-factor cold/URI care-navigation reasoning using Gemini Pro "
            "grounded in pre-indexed public guidelines and OTC caution rules via MCP, "
            "and generates a PII-redacted Japanese Pre-Visit Memo (問診メモ)."
        ),
        instruction=TRIAGE_REASONER_INSTRUCTION,
        tools=tools,
    )
