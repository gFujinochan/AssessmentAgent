"""Persistent PII-redacted longitudinal patient memory store with atomic SQLite writes.

Stores non-identifying clinical context across sessions (known medication allergies,
chronic comorbidities, current medications, and timestamped symptom progression entries).
All text passes through PiiRedactor BEFORE hitting SQLite, writes execute inside a
single ``BEGIN IMMEDIATE`` transaction, and local DB files are restricted to ``0o600``.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kaze_triage_agent.config.settings import get_settings
from kaze_triage_agent.observability.pii_redactor import PiiRedactor, get_pii_redactor

MAX_MEMORY_ITEMS = 15
MAX_MEMORY_ITEM_CHARS = 64


@dataclass
class PatientMemoryProfile:
    """Redacted longitudinal clinical profile stored per authenticated user ID."""

    user_id: str
    allergies: list[str] = field(default_factory=list)
    comorbidities: list[str] = field(default_factory=list)
    current_medications: list[str] = field(default_factory=list)
    symptom_timeline: list[dict[str, Any]] = field(default_factory=list)
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "allergies": self.allergies,
            "comorbidities": self.comorbidities,
            "current_medications": self.current_medications,
            "symptom_timeline": self.symptom_timeline,
            "updated_at": self.updated_at,
        }


class PersistentMemoryStore:
    """SQLite-backed persistent patient memory with mandatory PII redaction and atomic writes."""

    def __init__(
        self,
        db_path: Path | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        self.db_path = db_path or get_settings().memory_db_path
        self.redactor = redactor or get_pii_redactor()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _restrict_file_permissions(self) -> None:
        if self.db_path.exists():
            with contextlib.suppress(OSError):
                os.chmod(self.db_path, 0o600)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS patient_memory (
                    user_id TEXT PRIMARY KEY,
                    allergies_json TEXT NOT NULL,
                    comorbidities_json TEXT NOT NULL,
                    medications_json TEXT NOT NULL,
                    timeline_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        self._restrict_file_permissions()

    def load_profile(self, user_id: str) -> PatientMemoryProfile:
        """Load persisted redacted clinical profile for an authenticated user ID."""
        clean_uid = user_id.strip()
        if not clean_uid:
            raise ValueError("Authenticated user_id must not be empty.")

        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM patient_memory WHERE user_id = ?",
                (clean_uid,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            return PatientMemoryProfile(user_id=clean_uid)

        return PatientMemoryProfile(
            user_id=row["user_id"],
            allergies=json.loads(row["allergies_json"]),
            comorbidities=json.loads(row["comorbidities_json"]),
            current_medications=json.loads(row["medications_json"]),
            symptom_timeline=json.loads(row["timeline_json"]),
            updated_at=row["updated_at"],
        )

    def merge_and_save(
        self,
        user_id: str,
        *,
        allergies: list[str] | None = None,
        comorbidities: list[str] | None = None,
        current_medications: list[str] | None = None,
        timeline_entry: dict[str, Any] | None = None,
        max_timeline_entries: int = 20,
    ) -> PatientMemoryProfile:
        """Scrub PII/PHI and atomically merge durable clinical memory inside a single transaction."""
        clean_uid = user_id.strip()
        if not clean_uid:
            raise ValueError("Authenticated user_id must not be empty.")

        def _merge_unique(base: list[str], additions: list[str] | None) -> list[str]:
            merged = list(base)
            seen = {item.lower() for item in merged}
            for raw in additions or []:
                cleaned = self.redactor.redact_text(str(raw)).strip()[:MAX_MEMORY_ITEM_CHARS]
                if cleaned and cleaned.lower() not in seen:
                    merged.append(cleaned)
                    seen.add(cleaned.lower())
            return merged[:MAX_MEMORY_ITEMS]

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM patient_memory WHERE user_id = ?",
                (clean_uid,),
            ).fetchone()

            existing_allergies: list[str] = json.loads(row["allergies_json"]) if row else []
            existing_comorb: list[str] = json.loads(row["comorbidities_json"]) if row else []
            existing_meds: list[str] = json.loads(row["medications_json"]) if row else []
            existing_timeline: list[dict[str, Any]] = json.loads(row["timeline_json"]) if row else []

            updated_allergies = _merge_unique(existing_allergies, allergies)
            updated_comorbidities = _merge_unique(existing_comorb, comorbidities)
            updated_meds = _merge_unique(existing_meds, current_medications)

            updated_timeline = list(existing_timeline)
            if timeline_entry:
                scrubbed_entry = self.redactor.redact_mapping(timeline_entry)
                scrubbed_entry.setdefault("recorded_at", datetime.now(UTC).isoformat())
                updated_timeline.append(scrubbed_entry)
                updated_timeline = updated_timeline[-max_timeline_entries:]

            now_iso = datetime.now(UTC).isoformat()
            conn.execute(
                """
                INSERT INTO patient_memory (
                    user_id, allergies_json, comorbidities_json,
                    medications_json, timeline_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    allergies_json = excluded.allergies_json,
                    comorbidities_json = excluded.comorbidities_json,
                    medications_json = excluded.medications_json,
                    timeline_json = excluded.timeline_json,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_uid,
                    json.dumps(updated_allergies, ensure_ascii=False),
                    json.dumps(updated_comorbidities, ensure_ascii=False),
                    json.dumps(updated_meds, ensure_ascii=False),
                    json.dumps(updated_timeline, ensure_ascii=False),
                    now_iso,
                ),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        self._restrict_file_permissions()
        return PatientMemoryProfile(
            user_id=clean_uid,
            allergies=updated_allergies,
            comorbidities=updated_comorbidities,
            current_medications=updated_meds,
            symptom_timeline=updated_timeline,
            updated_at=now_iso,
        )
