"""Unit tests for PII/PHI redaction and structured JSON logging."""

from __future__ import annotations

import json

from kaze_triage_agent.observability.logging import configure_structured_logging, get_logger
from kaze_triage_agent.observability.pii_redactor import PiiRedactor


def test_pii_redactor_scrubs_japanese_and_english_identifiers() -> None:
    redactor = PiiRedactor(enable_cloud_dlp=False)
    raw = (
        "氏名: 佐藤花子、連絡先 080-9876-5432、固定 03-1234-5678、"
        "メール hanako.sato@example.org、住所 東京都港区六本木6-10-1 〒106-6108、"
        "生年月日: 1988-05-12、保険証番号 INS-99887766"
    )
    scrubbed = redactor.redact_text(raw)

    for forbidden in (
        "佐藤花子",
        "080-9876-5432",
        "03-1234-5678",
        "hanako.sato@example.org",
        "六本木6-10-1",
        "106-6108",
        "1988-05-12",
        "INS-99887766",
    ):
        assert forbidden not in scrubbed

    assert "[REDACTED_NAME]" in scrubbed
    assert "[REDACTED_PHONE]" in scrubbed
    assert "[REDACTED_EMAIL]" in scrubbed
    assert "[REDACTED_POSTAL_CODE]" in scrubbed
    assert "[REDACTED_HEALTH_ID]" in scrubbed


def test_pii_redactor_scrubs_sensitive_dictionary_keys() -> None:
    redactor = PiiRedactor(enable_cloud_dlp=False)
    payload = {
        "patient_name": "Hanako Sato",
        "contact_phone": "090-1111-2222",
        "api_key": "fake-secret-token",
        "notes": "熱が38.5℃あります。連絡は taro@example.com まで。",
    }
    cleaned = redactor.redact_mapping(payload)
    assert cleaned["patient_name"] == "[REDACTED_SENSITIVE_FIELD]"
    assert cleaned["contact_phone"] == "[REDACTED_SENSITIVE_FIELD]"
    assert cleaned["api_key"] == "[REDACTED_SENSITIVE_FIELD]"
    assert "taro@example.com" not in cleaned["notes"]
    assert "38.5℃" in cleaned["notes"]


def test_structured_json_logger_emits_valid_redacted_json(capsys: object) -> None:
    configure_structured_logging(force=True)
    logger = get_logger("test.json")
    logger.info(
        "tool_intent",
        intended_tool="submit_telehealth_appointment_booking",
        patient_note="電話 090-5555-6666 メール secret@example.com",
    )
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    lines = [line for line in captured.err.splitlines() if line.strip()]
    assert lines, "Expected JSON log line on stderr"
    parsed = json.loads(lines[-1])
    assert parsed["event"] == "tool_intent"
    assert parsed["level"] == "info"
    assert "090-5555-6666" not in parsed["patient_note"]
    assert "secret@example.com" not in parsed["patient_note"]
