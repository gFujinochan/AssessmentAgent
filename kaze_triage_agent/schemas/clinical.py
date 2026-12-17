"""Clinical intake, completeness assessment, red-flag, and triage schemas."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_CLINICAL_LIST_ITEMS = 15
MAX_CLINICAL_ITEM_CHARS = 64
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _sanitize_clinical_items(items: list[str]) -> list[str]:
    """Enforce strict item-count and character-length limits to prevent prompt injection and DoS."""
    cleaned: list[str] = []
    for raw in items[:MAX_CLINICAL_LIST_ITEMS]:
        val = _CONTROL_CHAR_RE.sub("", str(raw)).strip()
        if not val:
            continue
        if len(val) > MAX_CLINICAL_ITEM_CHARS:
            raise ValueError(
                f"Clinical list item exceeds {MAX_CLINICAL_ITEM_CHARS} characters."
            )
        cleaned.append(val)
    return cleaned


class AgeBand(StrEnum):
    """Age brackets used for clinical guideline stratification."""

    INFANT = "infant"    # < 1 year
    CHILD = "child"      # 1 - 14 years
    ADULT = "adult"      # 15 - 64 years
    ELDERLY = "elderly"  # >= 65 years


class TriageLevel(StrEnum):
    """Four-tier non-diagnostic care-navigation urgency levels."""

    EMERGENCY_119 = "EMERGENCY_119"
    URGENT_SAME_DAY = "URGENT_SAME_DAY"
    ROUTINE_CLINIC = "ROUTINE_CLINIC"
    SELF_CARE_MONITOR = "SELF_CARE_MONITOR"


class SymptomIntake(BaseModel):
    """Structured clinical intake state accumulated across interactive Japanese turns."""

    model_config = ConfigDict(extra="forbid")

    age_band: AgeBand | None = Field(
        default=None,
        description="Patient age bracket: infant (<1y), child (1-14y), adult (15-64y), elderly (>=65y).",
    )
    age_months: int | None = Field(
        default=None,
        ge=0,
        le=24,
        description="Exact age in months when age_band is 'infant'.",
    )
    primary_symptoms: list[str] = Field(
        default_factory=list,
        max_length=MAX_CLINICAL_LIST_ITEMS,
        description="Bounded symptom list (max 15 items, <=64 chars each).",
    )
    onset_hours: float | None = Field(
        default=None,
        ge=0.0,
        le=720.0,
        description="Approximate hours elapsed since symptoms started.",
    )
    peak_temperature_celsius: float | None = Field(
        default=None,
        ge=34.0,
        le=43.0,
        description="Highest recorded body temperature in Celsius.",
    )
    temperature_not_measured: bool = Field(
        default=False,
        description="True when the user explicitly states they have not measured temperature.",
    )
    breathing_difficulty: bool = Field(
        default=False,
        description="True if shortness of breath, labored breathing, or wheezing is present.",
    )
    chest_pain: bool = Field(
        default=False,
        description="True if chest pain or chest tightness is reported.",
    )
    altered_consciousness: bool = Field(
        default=False,
        description="True if confusion, fainting, or extreme lethargy is reported.",
    )
    unable_to_hydrate: bool = Field(
        default=False,
        description="True if the user cannot maintain oral hydration.",
    )
    red_flag_screened: bool = Field(
        default=False,
        description="True once red-flag symptoms (dyspnea, chest pain, hydration) have been explicitly verified.",
    )
    comorbidities: list[str] = Field(
        default_factory=list,
        max_length=MAX_CLINICAL_LIST_ITEMS,
        description="Known chronic conditions (max 15 items, <=64 chars each).",
    )
    comorbidities_checked: bool = Field(
        default=False,
        description="True once the agent has asked/confirmed whether chronic conditions exist.",
    )
    allergies: list[str] = Field(
        default_factory=list,
        max_length=MAX_CLINICAL_LIST_ITEMS,
        description="Known medication allergies (max 15 items, <=64 chars each).",
    )
    allergies_checked: bool = Field(
        default=False,
        description="True once medication allergy status has been asked/confirmed.",
    )
    pregnancy_status: Literal["none", "pregnant", "breastfeeding", "unknown"] = Field(
        default="unknown",
        description="Pregnancy or breastfeeding status when relevant.",
    )

    @field_validator("primary_symptoms", "comorbidities", "allergies")
    @classmethod
    def _validate_clinical_lists(cls, value: list[str]) -> list[str]:
        return _sanitize_clinical_items(value)


class IntakeCompletenessResult(BaseModel):
    """Deterministic readiness report driving interactive Japanese follow-up questioning."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    is_ready_for_triage: bool = Field(
        ...,
        description="True only when all mandatory intake fields are collected (or emergency red flag overrides).",
    )
    emergency_override: bool = Field(
        default=False,
        description="True when an emergency red flag was detected so immediate 119 guidance bypasses routine intake.",
    )
    completeness_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction of mandatory + recommended intake criteria satisfied.",
    )
    missing_mandatory_fields: list[str] = Field(
        default_factory=list,
        description="Required clinical fields still missing before non-emergency triage.",
    )
    missing_recommended_fields: list[str] = Field(
        default_factory=list,
        description="High-value risk fields (comorbidities, allergies) not yet confirmed.",
    )
    next_follow_up_questions_ja: list[str] = Field(
        default_factory=list,
        description="Up to 3 concise, empathetic Japanese follow-up questions to ask the user next.",
    )
    guidance_for_agent: str = Field(
        ...,
        description="Explicit workflow directive for kaze_triage_coordinator.",
    )


class RedFlagAssessment(BaseModel):
    """Structured result of deterministic red-flag screening."""

    model_config = ConfigDict(extra="forbid")

    has_emergency_red_flag: bool
    recommended_floor_level: TriageLevel
    emergency_numbers: list[str] = Field(default_factory=lambda: ["119", "#7119"])
    immediate_guidance_ja: str
    matched_rule_ids: list[str] = Field(default_factory=list)


class GuidelineHit(BaseModel):
    """Curated public guideline excerpt with provenance."""

    model_config = ConfigDict(extra="forbid")

    guideline_id: str
    category: str
    triage_level: TriageLevel
    title_en: str
    summary_ja: str
    recommended_action_ja: str
    source_reference: str
    relevance_score: float = 0.0


class TriageAssessment(BaseModel):
    """Structured final non-diagnostic triage output grounded in curated guidelines."""

    model_config = ConfigDict(extra="forbid")

    triage_level: TriageLevel
    rationale_ja: str
    recommended_next_steps_ja: list[str] = Field(..., min_length=1)
    otc_cautions_ja: list[str] = Field(default_factory=list)
    cited_guideline_ids: list[str] = Field(..., min_length=1)
    disclaimer_ja: str


class PreVisitMemo(BaseModel):
    """Structured Japanese clinic pre-visit summary (問診メモ) with zero raw PII."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    triage_level: TriageLevel
    memo_text_ja: str
    cited_guideline_ids: list[str] = Field(default_factory=list)
    disclaimer_ja: str
