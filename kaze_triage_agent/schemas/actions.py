"""Pydantic v2 schemas for synthetic telehealth clinic booking and emergency contact alerts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ClinicSlot(BaseModel):
    """Synthetic telehealth appointment slot available for demo booking."""

    model_config = ConfigDict(extra="forbid")

    slot_id: str
    clinic_name: str
    specialty: str
    modality: str
    start_time_jst: str
    supports_pediatrics: bool
    language: str = "ja"
    available: bool = True


class TelehealthBookingReceipt(BaseModel):
    """Structured result for HITL-gated synthetic telehealth appointment submission."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["pending_human_confirmation", "confirmed", "cancelled_by_user"]
    booking_id: str | None = Field(default=None, description="Synthetic booking reference once confirmed.")
    slot_id: str
    clinic_name: str
    appointment_time_jst: str
    shared_previsit_memo_ja: str
    message_ja: str


class EmergencyContactAlertReceipt(BaseModel):
    """Structured result for HITL-gated synthetic emergency contact notification."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["pending_human_confirmation", "confirmed", "cancelled_by_user"]
    alert_id: str | None = Field(default=None, description="Synthetic dispatch reference once confirmed.")
    recipient_label: str = Field(..., description="Non-PII relationship label (e.g., 登録済み家族).")
    channel: Literal["synthetic_sms", "synthetic_email", "synthetic_push"] = "synthetic_sms"
    triage_level: str
    alert_message_ja: str
    immediate_emergency_reminder_ja: str
    message_ja: str
