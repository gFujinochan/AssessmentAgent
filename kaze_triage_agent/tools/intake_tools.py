"""Interactive symptom intake, deterministic completeness gate, and authenticated memory loading."""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from kaze_triage_agent.config.settings import get_settings
from kaze_triage_agent.memory.memory_store import PersistentMemoryStore
from kaze_triage_agent.observability.logging import get_logger
from kaze_triage_agent.observability.pii_redactor import get_pii_redactor
from kaze_triage_agent.schemas.clinical import (
    MAX_CLINICAL_ITEM_CHARS,
    MAX_CLINICAL_LIST_ITEMS,
    AgeBand,
    IntakeCompletenessResult,
    SymptomIntake,
)
from kaze_triage_agent.schemas.errors import ToolErrorResponse

_VALID_AGE_BANDS = {band.value for band in AgeBand}
_VALID_PREGNANCY = {"none", "pregnant", "breastfeeding", "unknown"}
_STICKY_EMERGENCY_FLAGS = ("breathing_difficulty", "chest_pain", "altered_consciousness")


def resolve_authenticated_user_id(context: Any) -> str | None:
    """Extract authenticated user identity exclusively from ADK session/context (never LLM args)."""
    inv_ctx = getattr(context, "_invocation_context", None)
    session = getattr(inv_ctx, "session", None) if inv_ctx is not None else None
    session_uid = getattr(session, "user_id", None)
    if isinstance(session_uid, str) and session_uid.strip():
        return session_uid.strip()

    direct_uid = getattr(context, "user_id", None)
    if isinstance(direct_uid, str) and direct_uid.strip():
        return direct_uid.strip()

    return None


def _merge_sanitized_unique_list(
    existing: list[str],
    additions: list[str] | None,
) -> list[str]:
    redactor = get_pii_redactor()
    merged = list(existing)
    seen = {item.lower() for item in merged}
    for item in additions or []:
        scrubbed = redactor.redact_text(str(item)).strip()[:MAX_CLINICAL_ITEM_CHARS]
        if scrubbed and scrubbed.lower() not in seen:
            merged.append(scrubbed)
            seen.add(scrubbed.lower())
    return merged[:MAX_CLINICAL_LIST_ITEMS]


def record_structured_symptom_intake(
    tool_context: ToolContext,
    age_band: str | None = None,
    age_months: int | None = None,
    primary_symptoms: list[str] | None = None,
    onset_hours: float | None = None,
    peak_temperature_celsius: float | None = None,
    temperature_not_measured: bool | None = None,
    breathing_difficulty: bool | None = None,
    chest_pain: bool | None = None,
    altered_consciousness: bool | None = None,
    unable_to_hydrate: bool | None = None,
    red_flag_screened: bool | None = None,
    comorbidities: list[str] | None = None,
    comorbidities_checked: bool | None = None,
    allergies: list[str] | None = None,
    allergies_checked: bool | None = None,
    pregnancy_status: str | None = None,
) -> dict[str, Any]:
    """Incrementally validate, PII-scrub, and merge structured symptom intake into session state.

    Supports multi-turn interactive questioning: call this tool on every user reply that
    adds or updates symptom details, vitals, age band, comorbidities, or allergies.
    Emergency red-flag booleans are monotonic (sticky once True) within a session so
    life-threatening symptoms cannot be accidentally cleared by subsequent turns.

    Args:
        tool_context: ADK ToolContext carrying persistent session state.
        age_band: Patient age category — "infant" (<1y), "child" (1-14y), "adult" (15-64y),
            or "elderly" (>=65y).
        age_months: Exact age in months (0-24) when age_band is "infant".
        primary_symptoms: Symptoms reported by the user (PII-scrubbed and merged).
        onset_hours: Approximate hours elapsed since symptoms began (0-720).
        peak_temperature_celsius: Highest measured temperature in Celsius (34.0-43.0).
        temperature_not_measured: Set True if the user explicitly states they have not measured fever.
        breathing_difficulty: True if shortness of breath, labored breathing, or wheezing is reported.
        chest_pain: True if chest pain or tightness is reported.
        altered_consciousness: True if confusion, fainting, or extreme lethargy is reported.
        unable_to_hydrate: True if the user cannot maintain oral fluid intake.
        red_flag_screened: True once emergency warning signs (dyspnea, chest pain, hydration) were checked.
        comorbidities: Chronic medical conditions (e.g., diabetes, asthma, heart_disease).
        comorbidities_checked: True once chronic condition status was explicitly confirmed (even if none).
        allergies: Medication allergies (e.g., nsaid, aspirin).
        allergies_checked: True once medication allergy status was explicitly confirmed (even if none).
        pregnancy_status: One of "none", "pregnant", "breastfeeding", or "unknown".

    Returns:
        Updated validated ``SymptomIntake`` JSON payload, or a guided ``ToolErrorResponse``
        with explicit recovery instructions if any field fails validation.
    """
    if age_band is not None and age_band not in _VALID_AGE_BANDS:
        return ToolErrorResponse(
            error_code="INVALID_AGE_BAND",
            message=f"Unsupported age_band '{age_band}'.",
            missing_or_invalid_fields=["age_band"],
            recovery_instructions=(
                "Map the user's age to 'infant' (<1y), 'child' (1-14y), 'adult' (15-64y), "
                "or 'elderly' (>=65y). If age has not been shared yet, omit age_band and "
                "ask the user in Japanese."
            ),
        ).model_dump()

    if pregnancy_status is not None and pregnancy_status not in _VALID_PREGNANCY:
        return ToolErrorResponse(
            error_code="INVALID_PREGNANCY_STATUS",
            message=f"Unsupported pregnancy_status '{pregnancy_status}'.",
            missing_or_invalid_fields=["pregnancy_status"],
            recovery_instructions=(
                "Pass one of 'none', 'pregnant', 'breastfeeding', or 'unknown'."
            ),
        ).model_dump()

    existing_raw = tool_context.state.get("intake") or {}
    merged: dict[str, Any] = dict(existing_raw)

    # Pre-seed allergies/comorbidities from authenticated long-term patient memory when present
    mem = tool_context.state.get("patient_memory") or {}
    if mem.get("comorbidities") and not merged.get("comorbidities"):
        merged["comorbidities"] = _merge_sanitized_unique_list([], list(mem["comorbidities"]))
    if mem.get("allergies") and not merged.get("allergies"):
        merged["allergies"] = _merge_sanitized_unique_list([], list(mem["allergies"]))

    scalar_updates = {
        "age_band": age_band,
        "age_months": age_months,
        "onset_hours": onset_hours,
        "peak_temperature_celsius": peak_temperature_celsius,
        "temperature_not_measured": temperature_not_measured,
        "breathing_difficulty": breathing_difficulty,
        "chest_pain": chest_pain,
        "altered_consciousness": altered_consciousness,
        "unable_to_hydrate": unable_to_hydrate,
        "red_flag_screened": red_flag_screened,
        "comorbidities_checked": comorbidities_checked,
        "allergies_checked": allergies_checked,
        "pregnancy_status": pregnancy_status,
    }
    for key, val in scalar_updates.items():
        if val is None:
            continue
        # Preserve emergency red-flag monotonicity: once True in session, never downgrade to False
        if key in _STICKY_EMERGENCY_FLAGS and existing_raw.get(key) is True and val is False:
            continue
        merged[key] = val

    if primary_symptoms is not None:
        merged["primary_symptoms"] = _merge_sanitized_unique_list(
            merged.get("primary_symptoms", []), primary_symptoms
        )
    if comorbidities is not None:
        merged["comorbidities"] = _merge_sanitized_unique_list(
            merged.get("comorbidities", []), comorbidities
        )
        if comorbidities_checked is None:
            merged["comorbidities_checked"] = True
    if allergies is not None:
        merged["allergies"] = _merge_sanitized_unique_list(merged.get("allergies", []), allergies)
        if allergies_checked is None:
            merged["allergies_checked"] = True

    if any(
        merged.get(flag) is True
        for flag in ("breathing_difficulty", "chest_pain", "altered_consciousness", "unable_to_hydrate")
    ):
        merged["red_flag_screened"] = True

    try:
        validated = SymptomIntake.model_validate(merged)
    except ValidationError as exc:
        invalid_fields = [str(err["loc"][0]) for err in exc.errors() if err.get("loc")]
        return ToolErrorResponse(
            error_code="INVALID_INTAKE_PARAMETER",
            message="One or more symptom intake parameters failed clinical range validation.",
            missing_or_invalid_fields=invalid_fields,
            recovery_instructions=(
                "Ensure peak_temperature_celsius is between 34.0 and 43.0 Celsius, onset_hours "
                "between 0 and 720, age_months between 0 and 24, and each symptom/condition is "
                "concise (<=64 chars). Clarify implausible values with the user in Japanese."
            ),
        ).model_dump()

    serialized = validated.model_dump(mode="json")
    tool_context.state["intake"] = serialized
    return {
        "status": "ok",
        "intake": serialized,
    }


def evaluate_intake_completeness_from_state(
    intake_dict: dict[str, Any] | None,
    red_flags_dict: dict[str, Any] | None = None,
) -> IntakeCompletenessResult:
    """Pure deterministic completeness evaluator shared by tool calls and tests."""
    intake = SymptomIntake.model_validate(intake_dict or {})
    red_flags = red_flags_dict or {}

    has_emergency = bool(
        red_flags.get("has_emergency_red_flag")
        or intake.breathing_difficulty
        or intake.chest_pain
        or intake.altered_consciousness
        or (
            intake.age_band == AgeBand.INFANT
            and intake.age_months is not None
            and intake.age_months < 3
            and intake.peak_temperature_celsius is not None
            and intake.peak_temperature_celsius >= 38.0
        )
        or (
            intake.peak_temperature_celsius is not None
            and intake.peak_temperature_celsius >= 40.5
        )
    )

    missing_mandatory: list[str] = []
    questions: list[str] = []

    if not intake.primary_symptoms:
        missing_mandatory.append("primary_symptoms")
        questions.append("現在もっともつらい症状（発熱・喉の痛み・咳・鼻水など）を教えてください。")

    if intake.age_band is None:
        missing_mandatory.append("age_band")
        questions.append("ご年齢の目安（乳児・小児・成人・65歳以上など）を教えていただけますか？")
    elif intake.age_band == AgeBand.INFANT and intake.age_months is None:
        missing_mandatory.append("age_months")
        questions.append("乳児のお子さまの場合、生後何か月かを教えてください。")

    if intake.onset_hours is None:
        missing_mandatory.append("onset_hours")
        questions.append("症状はいつ頃から（何時間前・何日前から）始まりましたか？")

    if intake.peak_temperature_celsius is None and not intake.temperature_not_measured:
        missing_mandatory.append("peak_temperature_celsius")
        questions.append("検温されていれば最高体温（℃）を教えてください（未計測の場合はその旨お知らせください）。")

    if not intake.red_flag_screened:
        missing_mandatory.append("red_flag_screened")
        questions.append("息苦しさ・胸の痛み・水分がほとんど摂れないといった症状はありますか？")

    missing_recommended: list[str] = []
    if not intake.comorbidities_checked:
        missing_recommended.append("comorbidities")
    if not intake.allergies_checked:
        missing_recommended.append("allergies")

    if missing_recommended and len(questions) < 3:
        questions.append(
            "あわせて、持病（喘息・糖尿病・心疾患など）や薬のアレルギー、妊娠・授乳中の該当があれば教えてください（なければ「特になし」で大丈夫です）。"
        )

    total_checks = 7  # 5 mandatory + 2 recommended
    satisfied = total_checks - len(missing_mandatory) - len(missing_recommended)
    score = round(max(0.0, min(1.0, satisfied / total_checks)), 2)

    if has_emergency:
        return IntakeCompletenessResult(
            is_ready_for_triage=True,
            emergency_override=True,
            completeness_score=score,
            missing_mandatory_fields=missing_mandatory,
            missing_recommended_fields=missing_recommended,
            next_follow_up_questions_ja=[],
            guidance_for_agent=(
                "EMERGENCY RED FLAG DETECTED. Do NOT delay guidance with routine intake "
                "questions. Immediately deliver urgent 119 / #7119 care-navigation advice in "
                "Japanese with the mandatory disclaimer, and optionally offer to notify an "
                "emergency contact (which requires explicit HITL confirmation)."
            ),
        )

    if missing_mandatory:
        return IntakeCompletenessResult(
            is_ready_for_triage=False,
            emergency_override=False,
            completeness_score=score,
            missing_mandatory_fields=missing_mandatory,
            missing_recommended_fields=missing_recommended,
            next_follow_up_questions_ja=questions[:3],
            guidance_for_agent=(
                "Intake is INCOMPLETE. Do NOT delegate to guideline_triage_reasoner or give a "
                "final triage classification yet. Ask ONLY the prioritized Japanese follow-up "
                "questions in next_follow_up_questions_ja (max 3 concise questions) empathetically "
                "and wait for the user's response."
            ),
        )

    if missing_recommended:
        return IntakeCompletenessResult(
            is_ready_for_triage=True,
            emergency_override=False,
            completeness_score=score,
            missing_mandatory_fields=[],
            missing_recommended_fields=missing_recommended,
            next_follow_up_questions_ja=questions[:1],
            guidance_for_agent=(
                "Mandatory clinical intake is COMPLETE. Proceed to guideline_triage_reasoner "
                "for grounded triage and Pre-Visit Memo generation, and gently note in the "
                "Japanese reply that sharing any comorbidities or drug allergies helps refine "
                "OTC safety guidance."
            ),
        )

    return IntakeCompletenessResult(
        is_ready_for_triage=True,
        emergency_override=False,
        completeness_score=1.0,
        missing_mandatory_fields=[],
        missing_recommended_fields=[],
        next_follow_up_questions_ja=[],
        guidance_for_agent=(
            "Full clinical intake is COMPLETE (1.0). Delegate to guideline_triage_reasoner "
            "immediately to perform grounded guideline triage and prepare the Japanese 問診メモ."
        ),
    )


def assess_intake_completeness(tool_context: ToolContext) -> dict[str, Any]:
    """Deterministically evaluate whether collected symptom intake is sufficient for triage.

    Call this tool after recording user symptom details to decide whether
    ``kaze_triage_coordinator`` must ask Japanese follow-up questions (更問い) or whether
    enough clinical context is available to advance to ``guideline_triage_reasoner``.
    Emergency red flags always set ``is_ready_for_triage=True`` and ``emergency_override=True``.

    Args:
        tool_context: ADK ToolContext holding ``session.state["intake"]`` and ``red_flags``.

    Returns:
        Serialized ``IntakeCompletenessResult`` with ``is_ready_for_triage``,
        ``completeness_score``, ``missing_mandatory_fields``, ``next_follow_up_questions_ja``,
        and explicit ``guidance_for_agent``.
    """
    result = evaluate_intake_completeness_from_state(
        intake_dict=tool_context.state.get("intake"),
        red_flags_dict=tool_context.state.get("red_flags"),
    )
    payload = result.model_dump(mode="json")
    tool_context.state["intake_completeness"] = payload
    return payload


def load_patient_memory_context(tool_context: ToolContext) -> dict[str, Any]:
    """Load PII-redacted longitudinal clinical memory for the authenticated session user only.

    Security invariant (IDOR/BOLA prevention): this tool intentionally accepts NO user-id
    argument from the LLM. Identity is derived exclusively from the authenticated ADK
    session context; unauthenticated sessions fail closed with an empty memory profile.

    Args:
        tool_context: ADK ToolContext providing authenticated session identity and state.

    Returns:
        Structured redacted patient memory profile dictionary (without raw user_id).
    """
    logger = get_logger("kaze.memory")
    resolved_user_id = resolve_authenticated_user_id(tool_context)
    if not resolved_user_id:
        logger.warning("memory_load_skipped_unauthenticated")
        empty = {
            "allergies": [],
            "comorbidities": [],
            "current_medications": [],
            "symptom_timeline": [],
            "updated_at": "",
        }
        tool_context.state["patient_memory"] = empty
        return {
            "status": "ok",
            "authenticated": False,
            "patient_memory": empty,
        }

    store = PersistentMemoryStore(db_path=get_settings().memory_db_path)
    profile = store.load_profile(resolved_user_id)
    data = profile.to_dict()
    tool_context.state["patient_memory"] = data
    return {
        "status": "ok",
        "authenticated": True,
        "patient_memory": data,
    }
