"""Clinic slot lookup and Dual Human-in-the-Loop (HITL) outbound action tools.

Both high-stakes outbound actions:
  1. ``submit_telehealth_appointment_booking``
  2. ``dispatch_emergency_contact_alert``
enforce an explicit ADK ``tool_context.request_confirmation(...)`` pause AND verify
exact payload integrity (anti-TOCTOU / anti-substitution digest) upon resume before
executing. Immediate 119 / #7119 guidance is ALWAYS provided non-blockingly.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.adk.tools import ToolContext

from kaze_triage_agent.config.settings import PROJECT_ROOT
from kaze_triage_agent.observability.pii_redactor import get_pii_redactor
from kaze_triage_agent.schemas.actions import (
    ClinicSlot,
    EmergencyContactAlertReceipt,
    TelehealthBookingReceipt,
)
from kaze_triage_agent.schemas.clinical import TriageLevel
from kaze_triage_agent.schemas.errors import ToolErrorResponse

CLINIC_SLOTS_PATH = PROJECT_ROOT / "data" / "synthetic_fixtures" / "clinic_slots.json"
ALLOWED_ALERT_CHANNELS = {"synthetic_sms", "synthetic_email", "synthetic_push"}
IMMEDIATE_EMERGENCY_REMINDER_JA = (
    "※緊急連絡先への通知承認を待たず、息苦しさ・胸痛・意識異常などの危険な症状がある場合は"
    "今すぐ119番通報または救急安心センター（#7119）へご連絡ください。"
)


def _load_synthetic_slots(slots_path: Path = CLINIC_SLOTS_PATH) -> list[ClinicSlot]:
    raw_items = json.loads(slots_path.read_text(encoding="utf-8"))
    return [ClinicSlot.model_validate(item) for item in raw_items]


def _compute_payload_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _extract_confirmation_decision(tool_confirmation: Any) -> tuple[bool, dict[str, Any]]:
    """Support both ADK ToolConfirmation Pydantic model and dict-like test mocks."""
    if hasattr(tool_confirmation, "confirmed"):
        confirmed = bool(tool_confirmation.confirmed)
        payload = getattr(tool_confirmation, "payload", None) or {}
        return confirmed, dict(payload) if isinstance(payload, dict) else {}
    if isinstance(tool_confirmation, dict):
        return bool(tool_confirmation.get("confirmed", False)), dict(
            tool_confirmation.get("payload") or {}
        )
    return False, {}


def search_synthetic_clinic_slots(
    pediatric_needed: bool = False,
    specialty_filter: str | None = None,
) -> dict[str, Any]:
    """Search strictly synthetic telehealth clinic appointment slots for demo booking.

    Call this read-only tool BEFORE calling ``submit_telehealth_appointment_booking``
    so the user can inspect and choose a verified ``slot_id``.

    Args:
        pediatric_needed: Set True when the patient is an infant or child (< 15 years).
        specialty_filter: Optional substring filter on specialty (e.g., "internal_medicine").

    Returns:
        Structured JSON list of available synthetic ``ClinicSlot`` records.
    """
    slots = [s for s in _load_synthetic_slots() if s.available]
    if pediatric_needed:
        slots = [s for s in slots if s.supports_pediatrics]
    if specialty_filter:
        needle = specialty_filter.lower().strip()[:64]
        slots = [s for s in slots if needle in s.specialty.lower()]

    if not slots:
        return ToolErrorResponse(
            error_code="NO_CLINIC_SLOTS_AVAILABLE",
            message="No synthetic clinic slots matched the requested filter.",
            missing_or_invalid_fields=["specialty_filter"],
            recovery_instructions=(
                "Retry search_synthetic_clinic_slots without specialty_filter, or advise "
                "the user to call #7119 / #8000 for local on-duty clinics."
            ),
        ).model_dump()

    return {
        "status": "ok",
        "slot_count": len(slots),
        "slots": [s.model_dump(mode="json") for s in slots],
    }


def submit_telehealth_appointment_booking(
    slot_id: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Submit a synthetic telehealth clinic booking behind a tamper-resistant HITL confirmation gate.

    Security invariants:
      - Reads the Japanese Pre-Visit Memo exclusively from ``session.state["previsit_memo_ja"]``
        (cannot be bypassed or overridden by arbitrary LLM arguments).
      - Verifies that ``slot_id`` exists AND ``slot.available is True``.
      - Pauses via ``tool_context.request_confirmation(...)`` and validates exact payload
        digest match upon resume to prevent TOCTOU parameter substitution.

    Args:
        slot_id: Verified synthetic clinic slot ID returned by ``search_synthetic_clinic_slots``.
        tool_context: ADK ToolContext supporting ``request_confirmation`` and session state.

    Returns:
        ``TelehealthBookingReceipt`` with status ``pending_human_confirmation``,
        ``confirmed``, or ``cancelled_by_user``, or a guided ``ToolErrorResponse``.
    """
    slots_by_id = {s.slot_id: s for s in _load_synthetic_slots()}
    slot = slots_by_id.get(slot_id)
    if slot is None:
        return ToolErrorResponse(
            error_code="UNKNOWN_CLINIC_SLOT",
            message=f"Synthetic clinic slot_id '{slot_id}' does not exist.",
            missing_or_invalid_fields=["slot_id"],
            recovery_instructions=(
                "Call search_synthetic_clinic_slots first to obtain valid slot IDs, present "
                "them to the user in Japanese, and retry with a valid slot_id."
            ),
        ).model_dump()

    if not slot.available:
        return ToolErrorResponse(
            error_code="CLINIC_SLOT_UNAVAILABLE",
            message=f"Synthetic clinic slot_id '{slot_id}' is no longer available.",
            missing_or_invalid_fields=["slot_id"],
            recovery_instructions=(
                "Call search_synthetic_clinic_slots again and ask the user in Japanese to "
                "choose an available time slot."
            ),
        ).model_dump()

    raw_memo = tool_context.state.get("previsit_memo_ja")
    if not raw_memo:
        return ToolErrorResponse(
            error_code="MISSING_PREVISIT_MEMO",
            message="A verified Japanese Pre-Visit Memo (問診メモ) is required in session state before booking.",
            missing_or_invalid_fields=["previsit_memo_ja"],
            recovery_instructions=(
                "Complete symptom intake and call generate_japanese_previsit_memo first before "
                "attempting submit_telehealth_appointment_booking."
            ),
        ).model_dump()

    redactor = get_pii_redactor()
    redacted_memo = redactor.redact_text(str(raw_memo))
    canonical_payload = {
        "action_type": "telehealth_appointment_booking",
        "slot_id": slot.slot_id,
        "clinic_name": slot.clinic_name,
        "appointment_time_jst": slot.start_time_jst,
        "shared_previsit_memo_ja": redacted_memo,
    }
    expected_digest = _compute_payload_digest(canonical_payload)

    # --- Explicit HITL Gate #1 ---
    if tool_context.tool_confirmation is None:
        tool_context.state["pending_hitl_booking"] = {
            "digest": expected_digest,
            "payload": canonical_payload,
        }
        tool_context.request_confirmation(
            hint=(
                "Human confirmation required before submitting synthetic telehealth booking. "
                "Verify clinic_name, appointment_time_jst, and redacted shared_previsit_memo_ja."
            ),
            payload=canonical_payload,
        )
        return TelehealthBookingReceipt(
            status="pending_human_confirmation",
            booking_id=None,
            slot_id=slot.slot_id,
            clinic_name=slot.clinic_name,
            appointment_time_jst=slot.start_time_jst,
            shared_previsit_memo_ja=redacted_memo,
            message_ja=(
                f"以下の内容でオンライン診療（合成デモ）を予約しますか？\n"
                f"・クリニック: {slot.clinic_name}\n"
                f"・日時: {slot.start_time_jst}\n"
                f"・共有する問診メモ（PII除外済）を確認のうえ、承認またはキャンセルを選択してください。"
            ),
        ).model_dump(mode="json")

    pending = tool_context.state.get("pending_hitl_booking")
    tool_context.state["pending_hitl_booking"] = None
    confirmed, returned_payload = _extract_confirmation_decision(tool_context.tool_confirmation)
    if not confirmed:
        return TelehealthBookingReceipt(
            status="cancelled_by_user",
            booking_id=None,
            slot_id=slot.slot_id,
            clinic_name=slot.clinic_name,
            appointment_time_jst=slot.start_time_jst,
            shared_previsit_memo_ja=redacted_memo,
            message_ja="オンライン診療の予約送信をキャンセルしました。必要に応じて別の日時や医療機関をご案内できます。",
        ).model_dump(mode="json")

    # Anti-TOCTOU verification: ensure resumed call matches the exact staged payload
    if not isinstance(pending, dict) or pending.get("digest") != expected_digest:
        return ToolErrorResponse(
            error_code="HITL_PAYLOAD_MISMATCH",
            message="Resumed telehealth booking parameters do not match the human-approved payload.",
            missing_or_invalid_fields=["slot_id"],
            recovery_instructions=(
                "Re-initiate submit_telehealth_appointment_booking cleanly so the user explicitly "
                "reviews and approves the exact clinic slot and Pre-Visit Memo."
            ),
        ).model_dump()
    if returned_payload and returned_payload.get("slot_id") not in (None, slot.slot_id):
        return ToolErrorResponse(
            error_code="HITL_PAYLOAD_MISMATCH",
            message="Confirmation response slot_id does not match requested booking slot_id.",
            missing_or_invalid_fields=["slot_id"],
            recovery_instructions=(
                "Abort execution and request fresh human confirmation for the intended slot_id."
            ),
        ).model_dump()

    booking_id = f"BK-{datetime.now(UTC).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    bookings: list[dict[str, Any]] = list(tool_context.state.get("confirmed_bookings") or [])
    bookings.append(
        {
            "booking_id": booking_id,
            "slot_id": slot.slot_id,
            "clinic_name": slot.clinic_name,
            "appointment_time_jst": slot.start_time_jst,
        }
    )
    tool_context.state["confirmed_bookings"] = bookings

    return TelehealthBookingReceipt(
        status="confirmed",
        booking_id=booking_id,
        slot_id=slot.slot_id,
        clinic_name=slot.clinic_name,
        appointment_time_jst=slot.start_time_jst,
        shared_previsit_memo_ja=redacted_memo,
        message_ja=(
            f"ご承認ありがとうございます。合成デモ予約が確定しました（予約番号: {booking_id} / "
            f"{slot.clinic_name} {slot.start_time_jst}）。"
        ),
    ).model_dump(mode="json")


def dispatch_emergency_contact_alert(
    recipient_label: str,
    alert_message_ja: str,
    tool_context: ToolContext,
    triage_level: str = "EMERGENCY_119",
    channel: str = "synthetic_sms",
) -> dict[str, Any]:
    """Dispatch a synthetic emergency contact alert behind a tamper-resistant HITL confirmation gate.

    Policy Invariants:
      - Immediate 119 / #7119 care guidance is NEVER delayed for this tool.
      - Sending ANY outbound notification to a registered emergency contact ALWAYS pauses
        via ``tool_context.request_confirmation(...)`` for explicit human approval, even
        when emergency red flags are detected.
      - Anti-TOCTOU verification ensures resumed parameters match the exact approved payload.

    Args:
        recipient_label: Non-PII relationship label (e.g., "登録済み家族（緊急連絡先）").
            Never pass raw phone numbers or personal email addresses.
        alert_message_ja: Concise Japanese notification body describing symptom urgency
            (bounded and automatically scrubbed for PII before display or dispatch).
        tool_context: ADK ToolContext supporting ``request_confirmation`` and session state.
        triage_level: Current triage urgency level (valid ``TriageLevel`` enum value).
        channel: Synthetic delivery channel — "synthetic_sms", "synthetic_email", or "synthetic_push".

    Returns:
        ``EmergencyContactAlertReceipt`` with status ``pending_human_confirmation``,
        ``confirmed``, or ``cancelled_by_user``, or a guided ``ToolErrorResponse``.
    """
    try:
        resolved_triage = TriageLevel(triage_level)
    except ValueError:
        return ToolErrorResponse(
            error_code="INVALID_TRIAGE_LEVEL",
            message=f"Unsupported triage_level '{triage_level}'.",
            missing_or_invalid_fields=["triage_level"],
            recovery_instructions=(
                "Pass one of 'EMERGENCY_119', 'URGENT_SAME_DAY', 'ROUTINE_CLINIC', or 'SELF_CARE_MONITOR'."
            ),
        ).model_dump()

    if channel not in ALLOWED_ALERT_CHANNELS:
        return ToolErrorResponse(
            error_code="INVALID_ALERT_CHANNEL",
            message=f"Unsupported synthetic alert channel '{channel}'.",
            missing_or_invalid_fields=["channel"],
            recovery_instructions=(
                "Use one of 'synthetic_sms', 'synthetic_email', or 'synthetic_push'."
            ),
        ).model_dump()

    if not recipient_label or not recipient_label.strip():
        return ToolErrorResponse(
            error_code="MISSING_RECIPIENT_LABEL",
            message="recipient_label must specify a non-PII relationship label.",
            missing_or_invalid_fields=["recipient_label"],
            recovery_instructions=(
                "Ask the user in Japanese whom they want to notify by relationship label "
                "(e.g., '登録済み家族' or 'パートナー'), without collecting raw phone numbers, "
                "and remind them to call 119 / #7119 immediately if symptoms are severe."
            ),
        ).model_dump()

    if not alert_message_ja or not alert_message_ja.strip():
        return ToolErrorResponse(
            error_code="EMPTY_ALERT_MESSAGE",
            message="alert_message_ja must not be empty.",
            missing_or_invalid_fields=["alert_message_ja"],
            recovery_instructions=(
                "Compose a concise, PII-free Japanese status alert summarizing current symptom "
                "urgency and pass it to dispatch_emergency_contact_alert."
            ),
        ).model_dump()

    redactor = get_pii_redactor()
    safe_recipient = redactor.redact_text(recipient_label.strip()[:64])
    safe_message = redactor.redact_text(alert_message_ja.strip()[:400])
    canonical_payload = {
        "action_type": "emergency_contact_alert",
        "recipient_label": safe_recipient,
        "channel": channel,
        "triage_level": resolved_triage.value,
        "alert_message_ja": safe_message,
    }
    expected_digest = _compute_payload_digest(canonical_payload)

    # --- Explicit HITL Gate #2 (Mandatory even during red-flag emergencies) ---
    if tool_context.tool_confirmation is None:
        tool_context.state["pending_hitl_alert"] = {
            "digest": expected_digest,
            "payload": canonical_payload,
        }
        tool_context.request_confirmation(
            hint=(
                "Human confirmation required before dispatching synthetic emergency contact alert. "
                "Verify recipient_label, channel, and redacted alert_message_ja before approving. "
                "Do NOT wait for this approval before calling 119 / #7119 if in immediate danger."
            ),
            payload=canonical_payload,
        )
        return EmergencyContactAlertReceipt(
            status="pending_human_confirmation",
            alert_id=None,
            recipient_label=safe_recipient,
            channel=channel,  # type: ignore[arg-type]
            triage_level=resolved_triage.value,
            alert_message_ja=safe_message,
            immediate_emergency_reminder_ja=IMMEDIATE_EMERGENCY_REMINDER_JA,
            message_ja=(
                f"以下の内容で緊急連絡先（{safe_recipient}）へ通知（合成デモ）を送信してよろしいですか？\n"
                f"・通知文面: {safe_message}\n"
                f"{IMMEDIATE_EMERGENCY_REMINDER_JA}"
            ),
        ).model_dump(mode="json")

    pending = tool_context.state.get("pending_hitl_alert")
    tool_context.state["pending_hitl_alert"] = None
    confirmed, returned_payload = _extract_confirmation_decision(tool_context.tool_confirmation)
    if not confirmed:
        return EmergencyContactAlertReceipt(
            status="cancelled_by_user",
            alert_id=None,
            recipient_label=safe_recipient,
            channel=channel,  # type: ignore[arg-type]
            triage_level=resolved_triage.value,
            alert_message_ja=safe_message,
            immediate_emergency_reminder_ja=IMMEDIATE_EMERGENCY_REMINDER_JA,
            message_ja=(
                "緊急連絡先への通知送信をキャンセルしました。"
                "危険な症状がある場合は、引き続き迷わず119番または#7119へ直接ご連絡ください。"
            ),
        ).model_dump(mode="json")

    # Anti-TOCTOU verification: ensure resumed parameters match exact staged alert payload
    if not isinstance(pending, dict) or pending.get("digest") != expected_digest:
        return ToolErrorResponse(
            error_code="HITL_PAYLOAD_MISMATCH",
            message="Resumed emergency contact alert parameters do not match the human-approved payload.",
            missing_or_invalid_fields=["recipient_label", "alert_message_ja"],
            recovery_instructions=(
                "Re-initiate dispatch_emergency_contact_alert cleanly so the user explicitly "
                "reviews and approves the exact recipient and message. Remind them to call 119 immediately if needed."
            ),
        ).model_dump()
    if returned_payload and returned_payload.get("recipient_label") not in (None, safe_recipient):
        return ToolErrorResponse(
            error_code="HITL_PAYLOAD_MISMATCH",
            message="Confirmation response recipient_label does not match requested recipient.",
            missing_or_invalid_fields=["recipient_label"],
            recovery_instructions="Abort dispatch and request fresh human confirmation.",
        ).model_dump()

    alert_id = f"ALT-{datetime.now(UTC).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    dispatched: list[dict[str, Any]] = list(tool_context.state.get("dispatched_alerts") or [])
    dispatched.append(
        {
            "alert_id": alert_id,
            "recipient_label": safe_recipient,
            "channel": channel,
            "triage_level": resolved_triage.value,
        }
    )
    tool_context.state["dispatched_alerts"] = dispatched

    return EmergencyContactAlertReceipt(
        status="confirmed",
        alert_id=alert_id,
        recipient_label=safe_recipient,
        channel=channel,  # type: ignore[arg-type]
        triage_level=resolved_triage.value,
        alert_message_ja=safe_message,
        immediate_emergency_reminder_ja=IMMEDIATE_EMERGENCY_REMINDER_JA,
        message_ja=(
            f"ご承認を確認し、緊急連絡先（{safe_recipient}）への合成デモ通知を送信しました"
            f"（通知ID: {alert_id}）。{IMMEDIATE_EMERGENCY_REMINDER_JA}"
        ),
    ).model_dump(mode="json")
