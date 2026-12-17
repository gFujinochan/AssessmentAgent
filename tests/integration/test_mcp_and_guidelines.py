"""Integration tests for pre-indexed Guideline DB, red-flag engine, and FastMCP server."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_guideline_server.server import create_mcp_server
from mcp_guideline_server.store import SQLiteGuidelineStore
from scripts.build_guideline_db import build_guideline_database


@pytest.fixture()
def guideline_db_path(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_guidelines.db"
    counts = build_guideline_database(db_path=db_path)
    assert counts["guidelines"] >= 10
    assert counts["otc_cautions"] >= 6
    assert counts["red_flag_rules"] >= 10
    return db_path


def test_hybrid_guideline_search_returns_grounded_citations(guideline_db_path: Path) -> None:
    store = SQLiteGuidelineStore(db_path=guideline_db_path)
    hits = store.search_guidelines(
        "高熱 咳 糖尿病",
        age_band="elderly",
        comorbidities=["diabetes"],
        top_k=3,
    )
    assert hits
    assert any(h.guideline_id == "GL-URI-URG-002" for h in hits)
    assert all(h.source_reference for h in hits)


@pytest.mark.asyncio
async def test_fastmcp_server_registers_and_executes_all_clinical_tools(
    guideline_db_path: Path,
) -> None:
    store = SQLiteGuidelineStore(db_path=guideline_db_path)
    server = create_mcp_server(store=store)

    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert {
        "evaluate_emergency_red_flags",
        "search_clinical_triage_guidelines",
        "check_otc_caution_rules",
    }.issubset(tool_names)

    # Verify red-flag tool via FastMCP call_tool
    rf_res = await server.call_tool(
        "evaluate_emergency_red_flags",
        {
            "primary_symptoms": ["fever", "chest_pain"],
            "age_band": "adult",
            "peak_temperature_celsius": 39.0,
            "chest_pain": True,
        },
    )
    rf_data = rf_res.structured_content or {}
    assert rf_data["has_emergency_red_flag"] is True
    assert rf_data["recommended_floor_level"] == "EMERGENCY_119"
    assert "119" in rf_data["emergency_numbers"]

    # Verify guided error via FastMCP on invalid age_band
    err_res = await server.call_tool(
        "evaluate_emergency_red_flags",
        {"primary_symptoms": ["cough"], "age_band": "invalid_band"},
    )
    err_data = err_res.structured_content or {}
    assert err_data["status"] == "error"
    assert err_data["error_code"] == "INVALID_AGE_BAND"
    assert "recovery_instructions" in err_data

    # Verify OTC caution tool for pregnancy + NSAID allergy
    otc_res = await server.call_tool(
        "check_otc_caution_rules",
        {
            "age_band": "adult",
            "allergies": ["nsaid"],
            "pregnancy_status": "pregnant",
        },
    )
    otc_data = otc_res.structured_content or {}
    caution_ids = {c["caution_id"] for c in otc_data["cautions"]}
    assert "OTC-002" in caution_ids
    assert "OTC-004" in caution_ids
