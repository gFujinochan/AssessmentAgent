"""Guided error response schema providing explicit LLM recovery instructions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolErrorResponse(BaseModel):
    """Structured error returned to the LLM with actionable recovery steps."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str = Field(..., description="Stable machine-readable error identifier.")
    message: str = Field(..., description="Clear human-readable description of what failed.")
    missing_or_invalid_fields: list[str] = Field(
        default_factory=list,
        description="List of missing or invalid argument names.",
    )
    recovery_instructions: str = Field(
        ...,
        description="Explicit instruction telling the LLM how to recover safely without guessing.",
    )
