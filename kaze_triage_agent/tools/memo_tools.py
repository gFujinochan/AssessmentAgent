"""Tool for generating a grounded, PII-redacted Japanese Pre-Visit Clinic Memo (問診メモ).

Enforces three non-bypassable invariants before emitting a memo:
  1. Deterministic red-flag floor enforcement (LLM cannot downgrade urgency below floor).
  2. Curated guideline citation verification (every cited guideline_id must exist in GuidelineStore).
  3. End-to-end PII/PHI redaction over the complete assembled Japanese memo.
"""

from __future__ import annotations

from typing import Any

from google.adk.tools import ToolContext

from kaze_triage_agent.config.settings import get_settings
from kaze_triage_agent.observability.pii_redactor import get_pii_redactor
from kaze_triage_agent.schemas.clinical import PreVisitMemo, SymptomIntake, TriageLevel
from kaze_triage_agent.schemas.errors import ToolErrorResponse
from kaze_triage_agent.tools.intake_tools import evaluate_intake_completeness_from_state
from mcp_guideline_server.red_flag_rules import (
    TRIAGE_SEVERITY_ORDER,
    evaluate_red_flags_deterministic,
)
from mcp_guideline_server.store import SQLiteGuidelineStore

MANDATORY_DISCLAIMER_JA = (
    "【免責事項】本案内および問診メモは一般的な公的ガイドラインに基づく受診目安の情報提供であり、"
    "医師による診断・治療・処方ではありません。症状の悪化や不安がある場合は医療機関へご相談ください。"
)

_AGE_BAND_JA = {
    "infant": "乳児（1歳未満）",
    "child": "小児（1〜14歳）",
    "adult": "成人（15〜64歳）",
    "elderly": "高齢（65歳以上）",
}

_TRIAGE_LABEL_JA = {
    TriageLevel.EMERGENCY_119: "救急要請・緊急受診の目安（119 / #7119）",
    TriageLevel.URGENT_SAME_DAY: "本日中の受診・相談の目安",
    TriageLevel.ROUTINE_CLINIC: "数日以内の医療機関受診の目安",
    TriageLevel.SELF_CARE_MONITOR: "自宅での休養・経過観察の目安",
}


def _valid_guideline_ids(store: SQLiteGuidelineStore) -> set[str]:
    """Return all curated guideline, OTC caution, and red-flag IDs directly from SQLite."""
    return store.list_all_citation_ids()


def generate_japanese_previsit_memo(
    tool_context: ToolContext,
    triage_level: str,
    cited_guideline_ids: list[str],
    key_observations_ja: str,
    otc_caution_notes_ja: list[str] | None = None,
) -> dict[str, Any]:
    """Generate and persist a grounded, PII-redacted Japanese Pre-Visit Clinic Memo (問診メモ).

    Deterministically enforces:
      - Intake completeness gate for non-emergency levels
      - Red-flag minimum severity floor (rejects LLM downgrades below deterministic floor)
      - Citation authenticity against the curated pre-indexed Guideline DB
      - Full-document PII/PHI scrubbing before persistence

    Args:
        tool_context: ADK ToolContext containing ``session.state["intake"]`` and ``red_flags``.
        triage_level: Final triage level — one of "EMERGENCY_119", "URGENT_SAME_DAY",
            "ROUTINE_CLINIC", or "SELF_CARE_MONITOR".
        cited_guideline_ids: Non-empty list of verified guideline/rule IDs (e.g., ["GL-URI-URG-002"])
            retrieved from ``mcp_guideline_server``.
        key_observations_ja: Concise Japanese clinical navigation summary (non-diagnostic).
        otc_caution_notes_ja: Optional list of non-prescriptive OTC caution notes in Japanese.

    Returns:
        Structured ``PreVisitMemo`` payload saved into ``session.state["previsit_memo_ja"]``,
        or a guided ``ToolErrorResponse`` when validation or safety invariants fail.
    """
    try:
        resolved_level = TriageLevel(triage_level)
    except ValueError:
        return ToolErrorResponse(
            error_code="INVALID_TRIAGE_LEVEL",
            message=f"Unsupported triage_level '{triage_level}'.",
            missing_or_invalid_fields=["triage_level"],
            recovery_instructions=(
                "Pass one of 'EMERGENCY_119', 'URGENT_SAME_DAY', 'ROUTINE_CLINIC', "
                "or 'SELF_CARE_MONITOR'."
            ),
        ).model_dump()

    deduped_citations = list(dict.fromkeys(c.strip() for c in cited_guideline_ids if c and c.strip()))[:20]
    if not deduped_citations:
        return ToolErrorResponse(
            error_code="MISSING_GUIDELINE_CITATIONS",
            message="At least one verified guideline_id citation is required for grounded care navigation.",
            missing_or_invalid_fields=["cited_guideline_ids"],
            recovery_instructions=(
                "Call search_clinical_triage_guidelines first and pass the returned "
                "guideline_id list into generate_japanese_previsit_memo."
            ),
        ).model_dump()

    store = SQLiteGuidelineStore(db_path=get_settings().guideline_db_path)
    known_ids = _valid_guideline_ids(store)
    invalid_citations = [cid for cid in deduped_citations if cid not in known_ids]
    if invalid_citations:
        return ToolErrorResponse(
            error_code="INVALID_GUIDELINE_CITATION",
            message=f"Unverified or fabricated guideline IDs rejected: {invalid_citations}.",
            missing_or_invalid_fields=["cited_guideline_ids"],
            recovery_instructions=(
                "Only cite guideline_id, caution_id, or rule_id values returned by "
                "search_clinical_triage_guidelines, check_otc_caution_rules, or evaluate_emergency_red_flags."
            ),
        ).model_dump()
    cited_guideline_ids = deduped_citations

    intake = SymptomIntake.model_validate(tool_context.state.get("intake") or {})
    completeness = evaluate_intake_completeness_from_state(
        intake_dict=tool_context.state.get("intake"),
        red_flags_dict=tool_context.state.get("red_flags"),
    )
    if resolved_level != TriageLevel.EMERGENCY_119 and not completeness.is_ready_for_triage:
        return ToolErrorResponse(
            error_code="INCOMPLETE_SYMPTOM_INTAKE",
            message="Mandatory clinical intake fields are still missing before generating a triage memo.",
            missing_or_invalid_fields=completeness.missing_mandatory_fields,
            recovery_instructions=(
                "Transfer back to kaze_triage_coordinator and ask the user these Japanese "
                f"follow-up questions first: {completeness.next_follow_up_questions_ja}"
            ),
        ).model_dump()

    # Deterministically recompute minimum triage floor from intake + stored red_flags
    deterministic_rf = evaluate_red_flags_deterministic(
        store=store,
        primary_symptoms=intake.primary_symptoms or ["symptom"],
        age_band=intake.age_band.value if intake.age_band else "adult",
        age_months=intake.age_months,
        onset_hours=intake.onset_hours,
        peak_temperature_celsius=intake.peak_temperature_celsius,
        breathing_difficulty=intake.breathing_difficulty,
        chest_pain=intake.chest_pain,
        altered_consciousness=intake.altered_consciousness,
        unable_to_hydrate=intake.unable_to_hydrate,
        comorbidities=intake.comorbidities,
        pregnancy_status=intake.pregnancy_status,
    )
    stored_rf = tool_context.state.get("red_flags") or {}
    stored_floor = str(stored_rf.get("recommended_floor_level", "SELF_CARE_MONITOR"))
    if stored_rf.get("has_emergency_red_flag"):
        stored_floor = "EMERGENCY_119"

    required_floor = deterministic_rf.recommended_floor_level
    if TRIAGE_SEVERITY_ORDER.get(stored_floor, 0) > TRIAGE_SEVERITY_ORDER.get(required_floor, 0):
        required_floor = stored_floor

    if TRIAGE_SEVERITY_ORDER[resolved_level.value] < TRIAGE_SEVERITY_ORDER[required_floor]:
        return ToolErrorResponse(
            error_code="TRIAGE_DOWNGRADE_BLOCKED",
            message=(
                f"Requested triage_level '{resolved_level.value}' is lower than the deterministic "
                f"clinical safety floor '{required_floor}'."
            ),
            missing_or_invalid_fields=["triage_level"],
            recovery_instructions=(
                f"NEVER downgrade below the deterministic safety floor. Re-call "
                f"generate_japanese_previsit_memo with triage_level='{required_floor}' (or higher)."
            ),
        ).model_dump()

    redactor = get_pii_redactor()
    age_label = _AGE_BAND_JA.get(intake.age_band.value, "未確認") if intake.age_band else "未確認"
    if intake.age_band and intake.age_band.value == "infant" and intake.age_months is not None:
        age_label = f"{age_label}（生後{intake.age_months}か月）"

    temp_label = (
        f"{intake.peak_temperature_celsius:.1f}℃"
        if intake.peak_temperature_celsius is not None
        else ("未計測" if intake.temperature_not_measured else "未確認")
    )
    onset_label = f"約{intake.onset_hours:.0f}時間前" if intake.onset_hours is not None else "未確認"
    symptoms_label = "、".join(intake.primary_symptoms) if intake.primary_symptoms else "未確認"
    comorb_label = "、".join(intake.comorbidities) if intake.comorbidities else "申告なし"
    allergy_label = "、".join(intake.allergies) if intake.allergies else "申告なし"

    red_flag_items = []
    if intake.breathing_difficulty:
        red_flag_items.append("息苦しさ・呼吸困難")
    if intake.chest_pain:
        red_flag_items.append("胸痛")
    if intake.altered_consciousness:
        red_flag_items.append("意識状態の異常")
    if intake.unable_to_hydrate:
        red_flag_items.append("水分摂取困難")
    red_flag_label = "、".join(red_flag_items) if red_flag_items else "特記なし"

    lines = [
        "=== 受診前 問診メモ（Kaze Triage Agent 作成・PII除外済） ===",
        f"・受診目安区分: {_TRIAGE_LABEL_JA[resolved_level]} ({resolved_level.value})",
        f"・年齢区分: {age_label}",
        f"・主な症状: {symptoms_label}",
        f"・発症からの経過: {onset_label}",
        f"・最高体温: {temp_label}",
        f"・危険兆候の確認: {red_flag_label}",
        f"・基礎疾患/持病: {comorb_label}",
        f"・薬物アレルギー: {allergy_label}",
        f"・補足整理: {key_observations_ja[:500]}",
    ]
    if otc_caution_notes_ja:
        lines.append(f"・市販薬に関する一般的注意点: {' / '.join(n[:200] for n in otc_caution_notes_ja[:5])}")
    lines.append(f"・参照ガイドラインID: {', '.join(cited_guideline_ids)}")
    lines.append(MANDATORY_DISCLAIMER_JA)

    # Full-document PII/PHI scrubbing guarantees zero residual identifiers in any field
    memo_text = redactor.redact_text("\n".join(lines))
    memo = PreVisitMemo(
        triage_level=resolved_level,
        memo_text_ja=memo_text,
        cited_guideline_ids=cited_guideline_ids,
        disclaimer_ja=MANDATORY_DISCLAIMER_JA,
    )
    tool_context.state["previsit_memo_ja"] = memo_text
    tool_context.state["triage_assessment"] = {
        "triage_level": resolved_level.value,
        "cited_guideline_ids": cited_guideline_ids,
    }
    return memo.model_dump(mode="json")
