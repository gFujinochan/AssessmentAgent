"""Unit tests verifying Pydantic v2 schemas, descriptive naming, docstrings, and guided errors."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from pydantic import ValidationError

from kaze_triage_agent.schemas.clinical import AgeBand, SymptomIntake
from kaze_triage_agent.tools.action_tools import (
    dispatch_emergency_contact_alert,
    search_synthetic_clinic_slots,
    submit_telehealth_appointment_booking,
)
from kaze_triage_agent.tools.intake_tools import (
    assess_intake_completeness,
    load_patient_memory_context,
    record_structured_symptom_intake,
)
from kaze_triage_agent.tools.memo_tools import generate_japanese_previsit_memo


class _DummyToolContext:
    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state: dict[str, Any] = state if state is not None else {}
        self.user_id = "unit-test-user"
        self.tool_confirmation = None

    def request_confirmation(self, *, hint: str | None = None, payload: Any = None) -> None:
        self.last_confirmation = {"hint": hint, "payload": payload}


def test_all_local_tools_have_comprehensive_docstrings_and_specific_names() -> None:
    tools = [
        load_patient_memory_context,
        record_structured_symptom_intake,
        assess_intake_completeness,
        generate_japanese_previsit_memo,
        search_synthetic_clinic_slots,
        submit_telehealth_appointment_booking,
        dispatch_emergency_contact_alert,
    ]
    for fn in tools:
        doc = inspect.getdoc(fn) or ""
        assert len(doc) >= 120, f"Tool {fn.__name__} lacks a comprehensive docstring"
        assert "Args:" in doc and "Returns:" in doc, f"Tool {fn.__name__} missing Args/Returns"
        assert "_" in fn.__name__, f"Tool name {fn.__name__} should be descriptive verb_noun"


def test_symptom_intake_strict_schema_rejects_out_of_range_values() -> None:
    with pytest.raises(ValidationError):
        SymptomIntake(age_band=AgeBand.ADULT, peak_temperature_celsius=55.0)
    with pytest.raises(ValidationError):
        SymptomIntake(age_band=AgeBand.ADULT, extra_unknown_field="forbidden")  # type: ignore[call-arg]


def test_record_intake_guided_error_on_invalid_temperature_and_age_band() -> None:
    ctx = _DummyToolContext()
    bad_age = record_structured_symptom_intake(ctx, age_band="alien")  # type: ignore[arg-type]
    assert bad_age["status"] == "error"
    assert bad_age["error_code"] == "INVALID_AGE_BAND"
    assert "recovery_instructions" in bad_age

    bad_temp = record_structured_symptom_intake(
        ctx,  # type: ignore[arg-type]
        age_band="adult",
        primary_symptoms=["fever"],
        peak_temperature_celsius=49.5,
    )
    assert bad_temp["status"] == "error"
    assert bad_temp["error_code"] == "INVALID_INTAKE_PARAMETER"
    assert "peak_temperature_celsius" in bad_temp["missing_or_invalid_fields"]


def test_interactive_intake_completeness_enforces_followup_until_ready() -> None:
    ctx = _DummyToolContext()

    # Turn 1: user only reports sore throat -> must NOT be ready, must emit follow-up questions
    record_structured_symptom_intake(ctx, primary_symptoms=["sore_throat"])  # type: ignore[arg-type]
    turn1 = assess_intake_completeness(ctx)  # type: ignore[arg-type]
    assert turn1["is_ready_for_triage"] is False
    assert turn1["emergency_override"] is False
    assert 1 <= len(turn1["next_follow_up_questions_ja"]) <= 3
    assert "age_band" in turn1["missing_mandatory_fields"]

    # Attempting to generate non-emergency memo prematurely returns guided error
    premature = generate_japanese_previsit_memo(
        ctx,  # type: ignore[arg-type]
        triage_level="SELF_CARE_MONITOR",
        cited_guideline_ids=["GL-URI-SLF-001"],
        key_observations_ja="軽度の喉の痛み",
    )
    assert premature["status"] == "error"
    assert premature["error_code"] == "INCOMPLETE_SYMPTOM_INTAKE"

    # Turn 2: user answers follow-up questions (even with temperature_not_measured=True)
    record_structured_symptom_intake(
        ctx,  # type: ignore[arg-type]
        age_band="adult",
        onset_hours=18,
        temperature_not_measured=True,
        red_flag_screened=True,
        comorbidities_checked=True,
        allergies_checked=True,
    )
    turn2 = assess_intake_completeness(ctx)  # type: ignore[arg-type]
    assert turn2["is_ready_for_triage"] is True
    assert turn2["completeness_score"] == 1.0

    memo = generate_japanese_previsit_memo(
        ctx,  # type: ignore[arg-type]
        triage_level="SELF_CARE_MONITOR",
        cited_guideline_ids=["GL-URI-SLF-001"],
        key_observations_ja="成人・軽度の咽頭痛・危険兆候なし",
    )
    assert memo["status"] == "ok"
    assert "免責事項" in memo["memo_text_ja"]
    assert "GL-URI-SLF-001" in memo["memo_text_ja"]


def test_guided_error_on_unknown_clinic_slot() -> None:
    ctx = _DummyToolContext({"previsit_memo_ja": "問診メモ"})
    res = submit_telehealth_appointment_booking("SLOT-DOES-NOT-EXIST", ctx)  # type: ignore[arg-type]
    assert res["status"] == "error"
    assert res["error_code"] == "UNKNOWN_CLINIC_SLOT"
    assert "search_synthetic_clinic_slots" in res["recovery_instructions"]
