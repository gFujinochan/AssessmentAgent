"""Guideline knowledge store implementations (SQLite FTS5 + vector hybrid, plus Vertex AI Search adapter)."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from mcp_guideline_server.builder import (
    DEFAULT_DB_PATH,
    build_guideline_database,
    compute_char_ngram_embedding,
)

MAX_SEARCH_QUERY_CHARS = 500
_FTS_UNSAFE_RE = re.compile(r'["\'\*\^\(\)\{\}\[\]:;\x00-\x1f\x7f]+')


@dataclass(frozen=True)
class GuidelineRecord:
    """Structured guideline record retrieved from the persistent store."""

    guideline_id: str
    category: str
    triage_level: str
    age_bands: list[str]
    symptom_tags: list[str]
    title_en: str
    summary_ja: str
    recommended_action_ja: str
    source_reference: str
    last_reviewed: str
    relevance_score: float = 0.0


@dataclass(frozen=True)
class OtcCautionRecord:
    """Structured non-prescriptive OTC medication safety caution."""

    caution_id: str
    risk_factors: list[str]
    title_en: str
    caution_ja: str
    source_reference: str


@dataclass(frozen=True)
class RedFlagRuleRecord:
    """Structured deterministic emergency/urgent red-flag rule."""

    rule_id: str
    code: str
    floor_level: str
    title_en: str
    reason_ja: str
    immediate_guidance_ja: str
    source_reference: str


class GuidelineStore(Protocol):
    """Backend-agnostic protocol for retrieving curated clinical triage guidelines."""

    def search_guidelines(
        self,
        query: str,
        *,
        age_band: str | None = None,
        comorbidities: list[str] | None = None,
        triage_level: str | None = None,
        top_k: int = 5,
    ) -> list[GuidelineRecord]:
        """Search indexed clinical guidelines using hybrid lexical + semantic ranking."""
        ...

    def find_otc_cautions(
        self,
        *,
        age_band: str,
        allergies: list[str],
        comorbidities: list[str],
        pregnancy_status: str = "unknown",
    ) -> list[OtcCautionRecord]:
        """Retrieve applicable non-prescriptive OTC safety cautions."""
        ...

    def list_red_flag_rules(self) -> dict[str, RedFlagRuleRecord]:
        """Return all deterministic red-flag rules keyed by rule code."""
        ...


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def sanitize_fts5_tokens(query: str) -> list[str]:
    """Strip FTS5 metacharacters BEFORE enforcing minimum trigram token length (>= 3)."""
    tokens: list[str] = []
    for raw in query[:MAX_SEARCH_QUERY_CHARS].split():
        cleaned = _FTS_UNSAFE_RE.sub("", raw).strip()
        if len(cleaned) >= 3:
            tokens.append(cleaned)
    return tokens[:8]


class SQLiteGuidelineStore:
    """Pre-indexed SQLite guideline store combining FTS5 trigram search and vector similarity."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        if not self.db_path.exists():
            build_guideline_database(db_path=self.db_path)

    def _connect(self) -> sqlite3.Connection:
        # Open read-only URI when DB exists so concurrent read-only containers never fail on writes
        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def search_guidelines(
        self,
        query: str,
        *,
        age_band: str | None = None,
        comorbidities: list[str] | None = None,
        triage_level: str | None = None,
        top_k: int = 5,
    ) -> list[GuidelineRecord]:
        """Rank guidelines by combining FTS5 hits, tag overlap, and char-ngram cosine similarity."""
        bounded_query = query[:MAX_SEARCH_QUERY_CHARS]
        comorbidities = [c[:64] for c in (comorbidities or [])[:15]]
        enriched_query = " ".join(
            part for part in [bounded_query, age_band or "", *comorbidities] if part
        )
        query_vec = compute_char_ngram_embedding(enriched_query)
        query_terms = {t.lower() for t in enriched_query.replace(",", " ").split() if len(t) >= 2}

        with self._connect() as conn:
            fts_scores: dict[str, float] = {}
            sanitized_tokens = sanitize_fts5_tokens(bounded_query)
            if sanitized_tokens:
                fts_expr = " OR ".join(f'"{tok}"' for tok in sanitized_tokens)
                try:
                    fts_rows = conn.execute(
                        """
                        SELECT guideline_id, bm25(guidelines_fts) AS rank
                        FROM guidelines_fts
                        WHERE guidelines_fts MATCH ?
                        ORDER BY rank
                        LIMIT 20
                        """,
                        (fts_expr,),
                    ).fetchall()
                    for row in fts_rows:
                        fts_scores[row["guideline_id"]] = 1.0 / (1.0 + abs(float(row["rank"])))
                except sqlite3.OperationalError:
                    fts_scores = {}

            rows = conn.execute("SELECT * FROM guidelines").fetchall()

        scored: list[GuidelineRecord] = []
        for row in rows:
            age_bands: list[str] = json.loads(row["age_bands_json"])
            symptom_tags: list[str] = json.loads(row["symptom_tags_json"])

            if age_band and age_band not in age_bands:
                continue
            if triage_level and row["triage_level"] != triage_level:
                continue

            embedding: list[float] = json.loads(row["embedding_json"])
            vec_score = _cosine_similarity(query_vec, embedding)
            lexical_score = fts_scores.get(row["guideline_id"], 0.0)

            tag_set = {t.lower() for t in symptom_tags}
            tag_overlap = sum(
                1.0
                for term in query_terms
                if term in tag_set or any(term in tag or tag in term for tag in tag_set)
            )
            tag_score = min(tag_overlap / max(len(query_terms), 1), 1.0)

            comorb_bonus = 0.0
            for c in comorbidities:
                c_low = c.lower().strip()
                if c_low and any(c_low in tag or tag in c_low for tag in tag_set):
                    comorb_bonus += 0.25

            combined = round(
                0.45 * vec_score + 0.30 * lexical_score + 0.25 * tag_score + comorb_bonus, 4
            )
            scored.append(
                GuidelineRecord(
                    guideline_id=row["guideline_id"],
                    category=row["category"],
                    triage_level=row["triage_level"],
                    age_bands=age_bands,
                    symptom_tags=symptom_tags,
                    title_en=row["title_en"],
                    summary_ja=row["summary_ja"],
                    recommended_action_ja=row["recommended_action_ja"],
                    source_reference=row["source_reference"],
                    last_reviewed=row["last_reviewed"],
                    relevance_score=combined,
                )
            )

        scored.sort(key=lambda r: r.relevance_score, reverse=True)
        return scored[: max(1, top_k)]

    def find_otc_cautions(
        self,
        *,
        age_band: str,
        allergies: list[str],
        comorbidities: list[str],
        pregnancy_status: str = "unknown",
    ) -> list[OtcCautionRecord]:
        """Match general OTC safety cautions for patient risk profile (always includes duplicate-ingredient rule)."""
        normalized_signals: set[str] = {"general", age_band.lower().strip()}
        if age_band in {"infant", "child"}:
            normalized_signals.add("pediatric")
        if pregnancy_status in {"pregnant", "breastfeeding"}:
            normalized_signals.add(pregnancy_status)
        for item in [*allergies[:15], *comorbidities[:15]]:
            token = item.lower().strip()[:64]
            if token:
                normalized_signals.add(token)

        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM otc_cautions").fetchall()

        matched: list[OtcCautionRecord] = []
        for row in rows:
            risk_factors: list[str] = json.loads(row["risk_factors_json"])
            risk_set = {rf.lower() for rf in risk_factors}
            if any(
                sig in risk_set or any(sig in rf or rf in sig for rf in risk_set)
                for sig in normalized_signals
            ):
                matched.append(
                    OtcCautionRecord(
                        caution_id=row["caution_id"],
                        risk_factors=risk_factors,
                        title_en=row["title_en"],
                        caution_ja=row["caution_ja"],
                        source_reference=row["source_reference"],
                    )
                )
        return matched

    def list_red_flag_rules(self) -> dict[str, RedFlagRuleRecord]:
        """Return deterministic red-flag metadata indexed by rule code."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM red_flag_rules").fetchall()
        return {
            row["code"]: RedFlagRuleRecord(
                rule_id=row["rule_id"],
                code=row["code"],
                floor_level=row["floor_level"],
                title_en=row["title_en"],
                reason_ja=row["reason_ja"],
                immediate_guidance_ja=row["immediate_guidance_ja"],
                source_reference=row["source_reference"],
            )
            for row in rows
        }

    def list_all_citation_ids(self) -> set[str]:
        """Return the exact set of all curated guideline, OTC caution, and red-flag IDs in the DB."""
        with self._connect() as conn:
            gl_ids = {r[0] for r in conn.execute("SELECT guideline_id FROM guidelines").fetchall()}
            otc_ids = {r[0] for r in conn.execute("SELECT caution_id FROM otc_cautions").fetchall()}
            rf_ids = {r[0] for r in conn.execute("SELECT rule_id FROM red_flag_rules").fetchall()}
        return gl_ids | otc_ids | rf_ids


class VertexAiSearchGuidelineStore:
    """Optional GCP Vertex AI Search adapter falling back cleanly to SQLite when unconfigured."""

    def __init__(
        self,
        project_id: str | None,
        data_store_id: str | None,
        location: str = "global",
        fallback_store: SQLiteGuidelineStore | None = None,
    ) -> None:
        self.project_id = project_id
        self.data_store_id = data_store_id
        self.location = location
        self.fallback = fallback_store or SQLiteGuidelineStore()

    def search_guidelines(
        self,
        query: str,
        *,
        age_band: str | None = None,
        comorbidities: list[str] | None = None,
        triage_level: str | None = None,
        top_k: int = 5,
    ) -> list[GuidelineRecord]:
        bounded_query = query[:MAX_SEARCH_QUERY_CHARS]
        if not self.project_id or not self.data_store_id:
            return self.fallback.search_guidelines(
                bounded_query,
                age_band=age_band,
                comorbidities=comorbidities,
                triage_level=triage_level,
                top_k=top_k,
            )
        try:
            from google.cloud import discoveryengine_v1 as discoveryengine

            client = discoveryengine.SearchServiceClient()
            serving_config = (
                f"projects/{self.project_id}/locations/{self.location}/collections/default_collection"
                f"/dataStores/{self.data_store_id}/servingConfigs/default_config"
            )
            request = discoveryengine.SearchRequest(
                serving_config=serving_config,
                query=bounded_query,
                page_size=top_k,
            )
            response = client.search(request=request)
            hits: list[GuidelineRecord] = []
            for item in response.results:
                data: dict[str, Any] = dict(item.document.struct_data)
                hits.append(
                    GuidelineRecord(
                        guideline_id=str(data.get("guideline_id", item.document.id)),
                        category=str(data.get("category", "general")),
                        triage_level=str(data.get("triage_level", "ROUTINE_CLINIC")),
                        age_bands=list(data.get("age_bands", ["adult"])),
                        symptom_tags=list(data.get("symptom_tags", [])),
                        title_en=str(data.get("title_en", "")),
                        summary_ja=str(data.get("summary_ja", "")),
                        recommended_action_ja=str(data.get("recommended_action_ja", "")),
                        source_reference=str(data.get("source_reference", "Vertex AI Search")),
                        last_reviewed=str(data.get("last_reviewed", "")),
                        relevance_score=1.0,
                    )
                )
            return hits or self.fallback.search_guidelines(
                bounded_query,
                age_band=age_band,
                comorbidities=comorbidities,
                triage_level=triage_level,
                top_k=top_k,
            )
        except Exception:
            return self.fallback.search_guidelines(
                bounded_query,
                age_band=age_band,
                comorbidities=comorbidities,
                triage_level=triage_level,
                top_k=top_k,
            )

    def find_otc_cautions(
        self,
        *,
        age_band: str,
        allergies: list[str],
        comorbidities: list[str],
        pregnancy_status: str = "unknown",
    ) -> list[OtcCautionRecord]:
        return self.fallback.find_otc_cautions(
            age_band=age_band,
            allergies=allergies,
            comorbidities=comorbidities,
            pregnancy_status=pregnancy_status,
        )

    def list_red_flag_rules(self) -> dict[str, RedFlagRuleRecord]:
        return self.fallback.list_red_flag_rules()
