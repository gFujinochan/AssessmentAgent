"""Self-contained compiler building the pre-indexed SQLite guideline knowledge base.

Lives inside ``mcp_guideline_server`` so packaged wheels and minimal MCP containers
have zero runtime dependency on the top-level ``scripts/`` directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "data" / "guidelines_source"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "guidelines.db"
EMBEDDING_DIM = 128
MAX_EMBEDDING_INPUT_CHARS = 2000


def compute_char_ngram_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Compute a deterministic, bounded L2-normalized hashed character-trigram vector.

    Bounds input length to ``MAX_EMBEDDING_INPUT_CHARS`` to prevent CPU exhaustion on
    adversarially long queries while preserving bilingual (Japanese + English) fidelity.
    """
    normalized = " ".join(text[:MAX_EMBEDDING_INPUT_CHARS].lower().split())
    if not normalized:
        return [0.0] * dim

    padded = f"  {normalized}  "
    vec = [0.0] * dim
    for i in range(len(padded) - 2):
        gram = padded[i : i + 3]
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest, "little") % dim
        vec[bucket] += 1.0

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [round(v / norm, 6) for v in vec]


def build_guideline_database(
    source_dir: Path = SOURCE_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Compile curated JSON guideline files into a fresh SQLite database."""
    uri_path = source_dir / "uri_triage_guidelines.json"
    otc_path = source_dir / "otc_caution_rules.json"
    rf_path = source_dir / "red_flag_criteria.json"

    uri_records = json.loads(uri_path.read_text(encoding="utf-8"))
    otc_records = json.loads(otc_path.read_text(encoding="utf-8"))
    rf_records = json.loads(rf_path.read_text(encoding="utf-8"))

    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(
            """
            CREATE TABLE guidelines (
                guideline_id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                triage_level TEXT NOT NULL,
                age_bands_json TEXT NOT NULL,
                symptom_tags_json TEXT NOT NULL,
                title_en TEXT NOT NULL,
                summary_ja TEXT NOT NULL,
                recommended_action_ja TEXT NOT NULL,
                source_reference TEXT NOT NULL,
                last_reviewed TEXT NOT NULL,
                embedding_json TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE guidelines_fts USING fts5(
                guideline_id UNINDEXED,
                title_en,
                symptom_tags,
                summary_ja,
                recommended_action_ja,
                tokenize='trigram'
            );

            CREATE TABLE otc_cautions (
                caution_id TEXT PRIMARY KEY,
                risk_factors_json TEXT NOT NULL,
                title_en TEXT NOT NULL,
                caution_ja TEXT NOT NULL,
                source_reference TEXT NOT NULL
            );

            CREATE TABLE red_flag_rules (
                rule_id TEXT PRIMARY KEY,
                code TEXT NOT NULL,
                floor_level TEXT NOT NULL,
                title_en TEXT NOT NULL,
                reason_ja TEXT NOT NULL,
                immediate_guidance_ja TEXT NOT NULL,
                source_reference TEXT NOT NULL
            );
            """
        )

        for rec in uri_records:
            tags_str = " ".join(rec["symptom_tags"])
            embed_input = (
                f"{rec['title_en']} {tags_str} {rec['summary_ja']} {rec['recommended_action_ja']}"
            )
            embedding = compute_char_ngram_embedding(embed_input)
            conn.execute(
                """
                INSERT INTO guidelines (
                    guideline_id, category, triage_level, age_bands_json, symptom_tags_json,
                    title_en, summary_ja, recommended_action_ja, source_reference,
                    last_reviewed, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["guideline_id"],
                    rec["category"],
                    rec["triage_level"],
                    json.dumps(rec["age_bands"], ensure_ascii=False),
                    json.dumps(rec["symptom_tags"], ensure_ascii=False),
                    rec["title_en"],
                    rec["summary_ja"],
                    rec["recommended_action_ja"],
                    rec["source_reference"],
                    rec["last_reviewed"],
                    json.dumps(embedding),
                ),
            )
            conn.execute(
                """
                INSERT INTO guidelines_fts (
                    guideline_id, title_en, symptom_tags, summary_ja, recommended_action_ja
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rec["guideline_id"],
                    rec["title_en"],
                    tags_str,
                    rec["summary_ja"],
                    rec["recommended_action_ja"],
                ),
            )

        for rec in otc_records:
            conn.execute(
                """
                INSERT INTO otc_cautions (
                    caution_id, risk_factors_json, title_en, caution_ja, source_reference
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rec["caution_id"],
                    json.dumps(rec["risk_factors"], ensure_ascii=False),
                    rec["title_en"],
                    rec["caution_ja"],
                    rec["source_reference"],
                ),
            )

        for rec in rf_records:
            conn.execute(
                """
                INSERT INTO red_flag_rules (
                    rule_id, code, floor_level, title_en, reason_ja,
                    immediate_guidance_ja, source_reference
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["rule_id"],
                    rec["code"],
                    rec["floor_level"],
                    rec["title_en"],
                    rec["reason_ja"],
                    rec["immediate_guidance_ja"],
                    rec["source_reference"],
                ),
            )

        conn.commit()
    finally:
        conn.close()

    # Atomic replace prevents partial DB visibility across concurrent workers
    tmp_path.replace(db_path)

    return {
        "guidelines": len(uri_records),
        "otc_cautions": len(otc_records),
        "red_flag_rules": len(rf_records),
    }


def main() -> None:
    """CLI entrypoint for building and optionally verifying the guideline database."""
    parser = argparse.ArgumentParser(description="Build pre-indexed Kaze guideline SQLite DB.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--verify", action="store_true", help="Verify table counts after build.")
    args = parser.parse_args()

    counts = build_guideline_database(source_dir=args.source_dir, db_path=args.db_path)
    if args.verify and any(v <= 0 for v in counts.values()):
        raise SystemExit(f"Verification failed — empty table detected: {counts}")
    print(json.dumps({"status": "ok", "db_path": str(args.db_path), "counts": counts}))


if __name__ == "__main__":
    main()
