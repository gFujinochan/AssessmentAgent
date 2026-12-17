"""Dedicated FastMCP server exposing the pre-indexed clinical triage guideline DB.

Supports both:
  - ``stdio`` transport (default for local ADK development, `adk web`, and CI tests)
  - ``streamable-http`` transport (defaults to loopback ``127.0.0.1`` locally; explicit
    ``--host 0.0.0.0`` inside Cloud Run containers behind IAM ingress)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from pydantic import BaseModel, Field, ValidationError

from mcp_guideline_server.red_flag_rules import evaluate_red_flags_deterministic
from mcp_guideline_server.store import (
    MAX_SEARCH_QUERY_CHARS,
    GuidelineStore,
    SQLiteGuidelineStore,
    VertexAiSearchGuidelineStore,
)

VALID_AGE_BANDS = {"infant", "child", "adult", "elderly"}
VALID_PREGNANCY_STATUSES = {"none", "pregnant", "breastfeeding", "unknown"}
MAX_LIST_ITEMS = 20
MAX_ITEM_CHARS = 100


class RedFlagRequestModel(BaseModel):
    """Strict validation schema for emergency red-flag screening."""

    primary_symptoms: list[str] = Field(..., min_length=1, max_length=MAX_LIST_ITEMS)
    age_band: str = Field(...)
    age_months: int | None = Field(default=None, ge=0, le=24)
    onset_hours: float | None = Field(default=None, ge=0.0, le=720.0)
    peak_temperature_celsius: float | None = Field(default=None, ge=34.0, le=43.0)
    breathing_difficulty: bool = False
    chest_pain: bool = False
    altered_consciousness: bool = False
    unable_to_hydrate: bool = False
    comorbidities: list[str] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    pregnancy_status: str = "unknown"


def _build_store() -> GuidelineStore:
    db_path = Path(
        os.environ.get(
            "KAZE_GUIDELINE_DB_PATH",
            str(Path(__file__).resolve().parents[1] / "data" / "guidelines.db"),
        )
    )
    sqlite_store = SQLiteGuidelineStore(db_path=db_path)
    backend = os.environ.get("KAZE_GUIDELINE_BACKEND", "sqlite")
    if backend == "vertex_ai_search":
        return VertexAiSearchGuidelineStore(
            project_id=os.environ.get("GOOGLE_CLOUD_PROJECT"),
            data_store_id=os.environ.get("KAZE_VERTEX_DATA_STORE_ID"),
            fallback_store=sqlite_store,
        )
    return sqlite_store


def _guided_error(
    error_code: str,
    message: str,
    missing_or_invalid_fields: list[str],
    recovery_instructions: str,
) -> dict[str, Any]:
    return {
        "status": "error",
        "error_code": error_code,
        "message": message,
        "missing_or_invalid_fields": missing_or_invalid_fields,
        "recovery_instructions": recovery_instructions,
    }


def _bound_str_list(values: list[str] | None) -> list[str]:
    return [str(v).strip()[:MAX_ITEM_CHARS] for v in (values or [])[:MAX_LIST_ITEMS] if str(v).strip()]


def create_mcp_server(store: GuidelineStore | None = None) -> FastMCP:
    """Create and configure the Kaze Clinical Guideline FastMCP server."""
    active_store = store or _build_store()
    mcp = FastMCP(
        name="kaze-clinical-guideline-mcp",
        instructions=(
            "Provides deterministic emergency red-flag screening, hybrid search over "
            "pre-indexed public cold/URI clinical guidelines, and non-prescriptive OTC "
            "safety cautions. Never diagnose diseases or prescribe medications."
        ),
    )

    @mcp.tool()
    def evaluate_emergency_red_flags(
        primary_symptoms: list[str],
        age_band: str = "adult",
        age_months: int | None = None,
        onset_hours: float | None = None,
        peak_temperature_celsius: float | None = None,
        breathing_difficulty: bool = False,
        chest_pain: bool = False,
        altered_consciousness: bool = False,
        unable_to_hydrate: bool = False,
        comorbidities: list[str] | None = None,
        pregnancy_status: str = "unknown",
    ) -> dict[str, Any]:
        """Deterministically screen cold/URI symptoms for emergency or urgent red flags.

        Always execute this tool BEFORE giving home-care advice. Evaluates symptoms,
        vitals, age risk, and comorbidities against pre-indexed public triage criteria.

        Args:
            primary_symptoms: Non-empty bounded list of reported symptoms (EN tags or JA phrases).
            age_band: Patient age category — one of "infant", "child", "adult", "elderly".
            age_months: Exact age in months (0-24) when age_band is "infant".
            onset_hours: Hours elapsed since symptom onset (0-720), if known.
            peak_temperature_celsius: Highest measured temperature in Celsius (34.0-43.0), if measured.
            breathing_difficulty: True if shortness of breath, labored breathing, or wheezing is present.
            chest_pain: True if chest pain or chest tightness is reported.
            altered_consciousness: True if confusion, fainting, or extreme lethargy is reported.
            unable_to_hydrate: True if the user cannot keep fluids down.
            comorbidities: Optional bounded list of chronic medical conditions (e.g., diabetes, asthma).
            pregnancy_status: One of "none", "pregnant", "breastfeeding", or "unknown".

        Returns:
            Structured JSON containing ``has_emergency_red_flag``, ``recommended_floor_level``,
            matched rule citations, emergency numbers (119 / #7119 / #8000), and Japanese guidance,
            or a guided error payload with recovery instructions if parameters are invalid.
        """
        if age_band not in VALID_AGE_BANDS:
            return _guided_error(
                error_code="INVALID_AGE_BAND",
                message=f"Unsupported age_band '{age_band}'.",
                missing_or_invalid_fields=["age_band"],
                recovery_instructions=(
                    "Map the user's age to one of 'infant' (<1y), 'child' (1-14y), "
                    "'adult' (15-64y), or 'elderly' (>=65y). If age is unknown, ask the "
                    "user in Japanese before retrying evaluate_emergency_red_flags."
                ),
            )
        if pregnancy_status not in VALID_PREGNANCY_STATUSES:
            return _guided_error(
                error_code="INVALID_PREGNANCY_STATUS",
                message=f"Unsupported pregnancy_status '{pregnancy_status}'.",
                missing_or_invalid_fields=["pregnancy_status"],
                recovery_instructions=(
                    "Pass one of 'none', 'pregnant', 'breastfeeding', or 'unknown'."
                ),
            )
        try:
            validated = RedFlagRequestModel(
                primary_symptoms=_bound_str_list(primary_symptoms),
                age_band=age_band,
                age_months=age_months,
                onset_hours=onset_hours,
                peak_temperature_celsius=peak_temperature_celsius,
                breathing_difficulty=breathing_difficulty,
                chest_pain=chest_pain,
                altered_consciousness=altered_consciousness,
                unable_to_hydrate=unable_to_hydrate,
                comorbidities=_bound_str_list(comorbidities),
                pregnancy_status=pregnancy_status,
            )
        except ValidationError as exc:
            invalid_fields = [str(err["loc"][0]) for err in exc.errors() if err.get("loc")]
            return _guided_error(
                error_code="INVALID_RED_FLAG_PARAMETERS",
                message="One or more symptom screening inputs failed range/type validation.",
                missing_or_invalid_fields=invalid_fields,
                recovery_instructions=(
                    "Verify temperature is within 34.0-43.0 Celsius, onset_hours within 0-720, "
                    "and primary_symptoms is non-empty (<=20 items). Clarify implausible values "
                    "with the user in Japanese rather than guessing."
                ),
            )

        result = evaluate_red_flags_deterministic(
            store=active_store,
            primary_symptoms=validated.primary_symptoms,
            age_band=validated.age_band,
            age_months=validated.age_months,
            onset_hours=validated.onset_hours,
            peak_temperature_celsius=validated.peak_temperature_celsius,
            breathing_difficulty=validated.breathing_difficulty,
            chest_pain=validated.chest_pain,
            altered_consciousness=validated.altered_consciousness,
            unable_to_hydrate=validated.unable_to_hydrate,
            comorbidities=validated.comorbidities,
            pregnancy_status=validated.pregnancy_status,
        )
        return {
            "status": "ok",
            "has_emergency_red_flag": result.has_emergency_red_flag,
            "recommended_floor_level": result.recommended_floor_level,
            "emergency_numbers": result.emergency_numbers,
            "immediate_guidance_ja": result.immediate_guidance_ja,
            "matched_rules": [
                {
                    "rule_id": r.rule_id,
                    "code": r.code,
                    "floor_level": r.floor_level,
                    "title_en": r.title_en,
                    "reason_ja": r.reason_ja,
                    "source_reference": r.source_reference,
                }
                for r in result.matched_rules
            ],
        }

    @mcp.tool()
    def search_clinical_triage_guidelines(
        query: str,
        age_band: str | None = None,
        comorbidities: list[str] | None = None,
        triage_level: str | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        """Search the pre-indexed cold/URI clinical guideline database for grounded citations.

        Args:
            query: Search query describing symptoms and clinical context (<=500 chars, JA or EN).
            age_band: Optional age filter ("infant", "child", "adult", "elderly").
            comorbidities: Optional list of chronic conditions to boost relevant guidance.
            triage_level: Optional triage filter ("EMERGENCY_119", "URGENT_SAME_DAY",
                "ROUTINE_CLINIC", "SELF_CARE_MONITOR").
            top_k: Maximum number of ranked guideline records to return (1-10).

        Returns:
            Structured JSON containing ranked ``hits`` with ``guideline_id``, Japanese summary,
            recommended action, and ``source_reference``, or a guided error response.
        """
        if not query or not query.strip():
            return _guided_error(
                error_code="EMPTY_GUIDELINE_QUERY",
                message="Guideline search query must not be empty.",
                missing_or_invalid_fields=["query"],
                recovery_instructions=(
                    "Provide a concise symptom query combining primary symptoms and context "
                    "(e.g., 'fever cough elderly diabetes') and retry search_clinical_triage_guidelines."
                ),
            )
        if len(query) > MAX_SEARCH_QUERY_CHARS:
            return _guided_error(
                error_code="QUERY_TOO_LONG",
                message=f"Guideline search query exceeds {MAX_SEARCH_QUERY_CHARS} characters.",
                missing_or_invalid_fields=["query"],
                recovery_instructions=(
                    f"Summarize the search query to concise clinical keywords (<={MAX_SEARCH_QUERY_CHARS} chars) "
                    "and retry search_clinical_triage_guidelines."
                ),
            )
        if age_band is not None and age_band not in VALID_AGE_BANDS:
            return _guided_error(
                error_code="INVALID_AGE_BAND",
                message=f"Unsupported age_band filter '{age_band}'.",
                missing_or_invalid_fields=["age_band"],
                recovery_instructions="Use one of 'infant', 'child', 'adult', 'elderly', or omit age_band.",
            )
        clamped_k = max(1, min(top_k, 10))
        hits = active_store.search_guidelines(
            query=query.strip(),
            age_band=age_band,
            comorbidities=_bound_str_list(comorbidities),
            triage_level=triage_level,
            top_k=clamped_k,
        )
        if not hits:
            return _guided_error(
                error_code="NO_GUIDELINES_FOUND",
                message="No guideline entries matched the narrow filters.",
                missing_or_invalid_fields=[],
                recovery_instructions=(
                    "Retry search_clinical_triage_guidelines with broader symptom keywords "
                    "and without the triage_level filter so general care-navigation rules are returned."
                ),
            )
        return {
            "status": "ok",
            "total_matched": len(hits),
            "hits": [
                {
                    "guideline_id": h.guideline_id,
                    "category": h.category,
                    "triage_level": h.triage_level,
                    "title_en": h.title_en,
                    "summary_ja": h.summary_ja,
                    "recommended_action_ja": h.recommended_action_ja,
                    "source_reference": h.source_reference,
                    "relevance_score": h.relevance_score,
                }
                for h in hits
            ],
        }

    @mcp.tool()
    def check_otc_caution_rules(
        age_band: str = "adult",
        allergies: list[str] | None = None,
        comorbidities: list[str] | None = None,
        pregnancy_status: str = "unknown",
    ) -> dict[str, Any]:
        """Retrieve general, non-prescriptive OTC medication safety cautions for a patient profile.

        Does NOT prescribe drugs or dosages. Returns general ingredient safety precautions
        to discuss with a pharmacist or physician.

        Args:
            age_band: Patient age category ("infant", "child", "adult", "elderly").
            allergies: Known drug allergies (e.g., ["nsaid", "aspirin"]).
            comorbidities: Chronic conditions (e.g., ["asthma", "hypertension", "diabetes"]).
            pregnancy_status: One of "none", "pregnant", "breastfeeding", "unknown".

        Returns:
            Structured JSON list of applicable OTC safety cautions with source citations.
        """
        if age_band not in VALID_AGE_BANDS:
            return _guided_error(
                error_code="INVALID_AGE_BAND",
                message=f"Unsupported age_band '{age_band}'.",
                missing_or_invalid_fields=["age_band"],
                recovery_instructions="Use one of 'infant', 'child', 'adult', or 'elderly'.",
            )
        cautions = active_store.find_otc_cautions(
            age_band=age_band,
            allergies=_bound_str_list(allergies),
            comorbidities=_bound_str_list(comorbidities),
            pregnancy_status=pregnancy_status,
        )
        return {
            "status": "ok",
            "caution_count": len(cautions),
            "cautions": [
                {
                    "caution_id": c.caution_id,
                    "title_en": c.title_en,
                    "caution_ja": c.caution_ja,
                    "source_reference": c.source_reference,
                }
                for c in cautions
            ],
            "disclaimer_ja": (
                "※市販薬の選択・服用可否は症状や併用薬により異なります。"
                "購入・服用前に必ず薬剤師または医師へご確認ください。"
            ),
        }

    return mcp


def main() -> None:
    """Run the Kaze Clinical Guideline MCP server via stdio or Streamable HTTP."""
    parser = argparse.ArgumentParser(description="Run Kaze Clinical Guideline MCP Server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default=os.environ.get("KAZE_MCP_SERVER_TRANSPORT", "stdio"),
    )
    # Default to loopback locally; containers explicitly pass --host 0.0.0.0
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8081")))
    args = parser.parse_args()

    server = create_mcp_server()
    if args.transport == "streamable-http":
        server.run(transport="streamable-http", host=args.host, port=args.port, show_banner=False)
    else:
        server.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
