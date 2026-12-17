"""Active PII/PHI & secret redaction pipeline supporting async Cloud DLP and local JP/EN scrubbing."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import re
import secrets
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

from kaze_triage_agent.config.settings import KazeSettings, get_settings

# Normalize full-width ASCII digits/letters/symbols while preserving Japanese symbols like ℃
_FULLWIDTH_TO_ASCII = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ＠．＿＋－／",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@._+-/",
)

_HYPHEN = r"[-\sー−―‐]"

# Ordered linear-time regex rules covering secrets, Japanese/English PII, and PHI
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        "[REDACTED_SECRET]",
    ),
    (
        "bearer_token",
        re.compile(r"(?i)Bearer\s+[A-Za-z0-9._\-]{16,}"),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        "db_url_credentials",
        re.compile(r"(?i)(postgresql|postgres|mysql|sqlite)\+?[a-z0-9]*://[^:\s/]+:[^@\s/]+@"),
        r"\1://[REDACTED_CREDENTIALS]@",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "jp_mobile_phone_hyphen_or_e164",
        re.compile(rf"(?<!\d)(?:\+81{_HYPHEN}?)?0?[789]0{_HYPHEN}?\d{{4}}{_HYPHEN}?\d{{4}}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
    (
        "jp_landline_phone",
        re.compile(rf"(?<!\d)(?:\+81{_HYPHEN}?)?0\d{{1,4}}{_HYPHEN}\d{{1,4}}{_HYPHEN}\d{{4}}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
    (
        "jp_unhyphenated_landline",
        re.compile(r"(?<!\d)0(?:3|6|[1-9]\d{1,2})\d{7,8}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
    (
        "us_intl_phone",
        re.compile(r"(?<!\d)(?:\+\d{1,3}[-\s]?)?\(?\d{3}\)?[-\s]\d{3}[-\s]\d{4}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
    (
        "credit_card",
        re.compile(rf"(?<!\d)(?:\d{{4}}{_HYPHEN}?){{3}}\d{{4}}(?!\d)"),
        "[REDACTED_CARD]",
    ),
    (
        "jp_my_number",
        re.compile(
            rf"(?:マイナンバー|個人番号)\s*[:：]?\s*\d{{4}}{_HYPHEN}?\d{{4}}{_HYPHEN}?\d{{4}}|\b\d{{4}}{_HYPHEN}\d{{4}}{_HYPHEN}\d{{4}}\b"
        ),
        "[REDACTED_MY_NUMBER]",
    ),
    (
        "jp_my_number_12digits",
        re.compile(r"(?<!\d)\d{12}(?!\d)"),
        "[REDACTED_MY_NUMBER]",
    ),
    (
        "jp_postal_code",
        re.compile(rf"〒?\s?\d{{3}}{_HYPHEN}\d{{4}}"),
        "[REDACTED_POSTAL_CODE]",
    ),
    (
        "jp_address",
        re.compile(
            r"(?:東京都|北海道|(?:京都|大阪)府|[^\s、。]{2,3}県)[^\s、。,.\n]{3,40}"
        ),
        "[REDACTED_ADDRESS]",
    ),
    (
        "dob_iso_or_jp",
        re.compile(
            r"(?:生年月日|DOB|Birthdate)\s*[:：]\s*(?:[0-9]{4}[-/年][0-9]{1,2}[-/月][0-9]{1,2}日?|(?:明治|大正|昭和|平成|令和)(?:\d{1,2}|元)年\d{1,2}月\d{1,2}日)",
            re.IGNORECASE,
        ),
        "[REDACTED_DOB]",
    ),
    (
        "jp_era_birthdate",
        re.compile(r"(?:明治|大正|昭和|平成|令和)(?:\d{1,2}|元)年\d{1,2}月\d{1,2}日(?:生|生まれ)?"),
        "[REDACTED_DOB]",
    ),
    (
        "insurance_or_patient_id",
        re.compile(
            r"(?:保険証番号|被保険者番号|被保険者記号|記号|患者ID|診察券番号|Patient\s*ID)\s*[:：]?\s*[A-Za-z0-9\-]{3,20}",
            re.IGNORECASE,
        ),
        "[REDACTED_HEALTH_ID]",
    ),
    (
        "labeled_name",
        re.compile(
            r"(?:氏名|お名前|名前|Full\s*Name|Name)\s*[:：]\s*[^\n、。,;()（）]{1,24}",
            re.IGNORECASE,
        ),
        "[REDACTED_NAME]",
    ),
    (
        "jp_self_intro_name",
        re.compile(r"(?:私は|私の名前は|名前は)\s*[^\s、。はがを]{2,12}(?:と申します|といいます|です)"),
        "[REDACTED_NAME]",
    ),
]

# Substring tokens matched case-insensitively against mapping/attribute keys
_SENSITIVE_KEY_TOKENS = (
    "patient_name",
    "full_name",
    "phone",
    "email",
    "address",
    "postal",
    "birth",
    "dob",
    "insurance",
    "my_number",
    "api_key",
    "authorization",
    "password",
    "secret",
    "token",
    "credential",
    "session_db_url",
)

# Static telemetry metadata keys that never need external Cloud DLP calls
_STATIC_TELEMETRY_KEYS = {
    "event",
    "level",
    "timestamp",
    "trace_id",
    "span_id",
    "agent_name",
    "intended_tool",
    "tool_name",
    "invocation_id",
    "triage_level",
    "outcome_status",
    "user_pseudonym",
}

_DLP_LOCK = threading.Lock()
_CACHED_DLP_CLIENT: Any | None = None
_PROCESS_PSEUDONYM_KEY = os.environ.get("KAZE_PSEUDONYM_SALT") or secrets.token_hex(32)


def pseudonymize_user_id(user_id: str | None) -> str:
    """Return a keyed HMAC-SHA256 pseudonym safe for logs and OTel spans (non-dictionary-reversible)."""
    if not user_id or not user_id.strip():
        return "usr_anonymous"
    key = (os.environ.get("KAZE_PSEUDONYM_SALT") or _PROCESS_PSEUDONYM_KEY).encode("utf-8")
    digest = hmac.new(key, user_id.strip().encode("utf-8"), hashlib.sha256).hexdigest()[:12]
    return f"usr_{digest}"


@dataclass
class PiiRedactor:
    """Active PII/PHI & secret scrubber with thread-safe cached Google Cloud DLP integration."""

    enable_cloud_dlp: bool = False
    gcp_project_id: str | None = None
    dlp_fallback_count: int = field(default=0, init=False)

    def _get_dlp_client(self) -> Any:
        global _CACHED_DLP_CLIENT
        with _DLP_LOCK:
            if _CACHED_DLP_CLIENT is None:
                from google.cloud import dlp_v2

                _CACHED_DLP_CLIENT = dlp_v2.DlpServiceClient()
            return _CACHED_DLP_CLIENT

    def _redact_with_cloud_dlp(self, text: str) -> str | None:
        if not self.enable_cloud_dlp or not self.gcp_project_id:
            return None
        try:
            dlp_client = self._get_dlp_client()
            parent = f"projects/{self.gcp_project_id}/locations/global"
            inspect_config = {
                "info_types": [
                    {"name": "PERSON_NAME"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "STREET_ADDRESS"},
                    {"name": "DATE_OF_BIRTH"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "JAPAN_PASSPORT"},
                    {"name": "JAPAN_INDIVIDUAL_NUMBER"},
                ]
            }
            deidentify_config: dict[str, Any] = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            }
                        }
                    ]
                }
            }
            response = dlp_client.deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": inspect_config,
                    "item": {"value": text},
                }
            )
            return str(response.item.value)
        except Exception as exc:
            self.dlp_fallback_count += 1
            sys.stderr.write(
                f'{{"event":"cloud_dlp_fallback","reason":"{type(exc).__name__}","fallback_count":{self.dlp_fallback_count}}}\n'
            )
            return None

    def redact_text(self, text: str, *, allow_cloud_dlp: bool = True) -> str:
        """Scrub PII/PHI and secrets via full-width normalization, optional Cloud DLP, and local rules."""
        if not text:
            return text

        normalized = text.translate(_FULLWIDTH_TO_ASCII)
        cleaned = (
            (self._redact_with_cloud_dlp(normalized) or normalized)
            if allow_cloud_dlp
            else normalized
        )
        for _name, pattern, replacement in _PII_PATTERNS:
            cleaned = pattern.sub(replacement, cleaned)
        return cleaned

    async def redact_text_async(self, text: str) -> str:
        """Non-blocking async redaction offloading Cloud DLP gRPC calls to a worker thread."""
        if not text:
            return text
        if self.enable_cloud_dlp and self.gcp_project_id:
            return await asyncio.to_thread(self.redact_text, text, allow_cloud_dlp=True)
        return self.redact_text(text, allow_cloud_dlp=False)

    def redact_mapping(self, data: Any, *, allow_cloud_dlp: bool = False) -> Any:
        """Recursively scrub PII/PHI and secrets from dicts, lists, strings, and Exception objects."""
        if isinstance(data, str):
            return self.redact_text(data, allow_cloud_dlp=allow_cloud_dlp)
        if isinstance(data, BaseException):
            return self.redact_text(f"{type(data).__name__}: {data}", allow_cloud_dlp=allow_cloud_dlp)
        if isinstance(data, dict):
            redacted: dict[str, Any] = {}
            for key, value in data.items():
                key_str = str(key)
                key_lower = key_str.lower()
                if any(token in key_lower for token in _SENSITIVE_KEY_TOKENS):
                    redacted[key] = "[REDACTED_SENSITIVE_FIELD]"
                elif key_lower in _STATIC_TELEMETRY_KEYS and isinstance(value, str):
                    redacted[key] = self.redact_text(value, allow_cloud_dlp=False)
                else:
                    redacted[key] = self.redact_mapping(value, allow_cloud_dlp=allow_cloud_dlp)
            return redacted
        if isinstance(data, list):
            return [self.redact_mapping(item, allow_cloud_dlp=allow_cloud_dlp) for item in data]
        if isinstance(data, tuple):
            return tuple(self.redact_mapping(item, allow_cloud_dlp=allow_cloud_dlp) for item in data)
        return data


def get_pii_redactor(settings: KazeSettings | None = None) -> PiiRedactor:
    """Create a PiiRedactor configured from KazeSettings."""
    cfg = settings or get_settings()
    return PiiRedactor(
        enable_cloud_dlp=cfg.enable_cloud_dlp,
        gcp_project_id=cfg.google_cloud_project,
    )
