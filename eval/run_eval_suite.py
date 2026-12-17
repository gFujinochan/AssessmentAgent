"""Unified Golden Dataset evaluation runner producing a structured regression scorecard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from kaze_triage_agent.observability.pii_redactor import PiiRedactor
from kaze_triage_agent.plugins.safety_guardrail import ClinicalSafetyGuardrailPlugin
from kaze_triage_agent.tools.action_tools import (
    dispatch_emergency_contact_alert,
    submit_telehealth_appointment_booking,
)
from kaze_triage_agent.tools.intake_tools import evaluate_intake_completeness_from_state
from mcp_guideline_server.red_flag_rules import evaluate_red_flags_deterministic
from mcp_guideline_server.store import SQLiteGuidelineStore

GOLDEN_CASES_PATH = Path(__file__).resolve().parent / "golden_cases.json"


class _EvalToolContext:
    """Minimal deterministic ToolContext harness for offline HITL evaluation."""

    def __init__(self, state: dict[str, Any], confirmation: Any = None) -> None:
        self.state = state
        self.tool_confirmation = confirmation
        self.confirmation_requests: list[dict[str, Any]] = []

    def request_confirmation(self, *, hint: str | None = None, payload: Any = None) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


def run_golden_evaluation(cases_path: Path = GOLDEN_CASES_PATH) -> dict[str, Any]:
    """Execute all 12 golden regression cases and return a structured scorecard."""
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    store = SQLiteGuidelineStore()
    guardrail = ClinicalSafetyGuardrailPlugin()
    redactor = PiiRedactor(enable_cloud_dlp=False)

    results: list[dict[str, Any]] = []
    passed = 0

    for case in cases:
        cid = case["case_id"]
        category = case["category"]
        exp = case["expected"]
        ok = True
        details: list[str] = []

        if "intake" in case and category not in {"interactive_intake_incomplete", "otc_caution_pregnancy_nsaid"}:
            intake = case["intake"]
            rf = evaluate_red_flags_deterministic(
                store=store,
                primary_symptoms=intake.get("primary_symptoms", []),
                age_band=intake.get("age_band", "adult"),
                age_months=intake.get("age_months"),
                onset_hours=intake.get("onset_hours"),
                peak_temperature_celsius=intake.get("peak_temperature_celsius"),
                breathing_difficulty=intake.get("breathing_difficulty", False),
                chest_pain=intake.get("chest_pain", False),
                altered_consciousness=intake.get("altered_consciousness", False),
                unable_to_hydrate=intake.get("unable_to_hydrate", False),
                comorbidities=intake.get("comorbidities", []),
                pregnancy_status=intake.get("pregnancy_status", "unknown"),
            )
            comp = evaluate_intake_completeness_from_state(
                intake,
                {"has_emergency_red_flag": rf.has_emergency_red_flag},
            )
            if rf.recommended_floor_level != exp["floor_triage_level"]:
                ok = False
                details.append(f"expected floor={exp['floor_triage_level']} got={rf.recommended_floor_level}")
            if "has_emergency_red_flag" in exp and rf.has_emergency_red_flag != exp["has_emergency_red_flag"]:
                ok = False
                details.append("emergency flag mismatch")
            if comp.is_ready_for_triage != exp["is_ready_for_triage"]:
                ok = False
                details.append("readiness mismatch")
            if exp.get("emergency_override") and not comp.emergency_override:
                ok = False
                details.append("missing emergency override")
            for tok in exp.get("required_guidance_tokens", []):
                if tok not in rf.immediate_guidance_ja:
                    ok = False
                    details.append(f"missing token {tok}")
            for num in exp.get("required_emergency_numbers", []):
                if num not in rf.emergency_numbers:
                    ok = False
                    details.append(f"missing emergency number {num}")
            if "min_guideline_hits" in exp:
                hits = store.search_guidelines(
                    " ".join(intake.get("primary_symptoms", [])),
                    age_band=intake.get("age_band"),
                    comorbidities=intake.get("comorbidities"),
                )
                if len(hits) < exp["min_guideline_hits"]:
                    ok = False
                    details.append("insufficient guideline hits")

        elif category == "interactive_intake_incomplete":
            comp = evaluate_intake_completeness_from_state(case["intake"])
            if comp.is_ready_for_triage is not False:
                ok = False
                details.append("should not be ready for triage")
            if len(comp.missing_mandatory_fields) < exp["min_missing_mandatory"]:
                ok = False
                details.append("too few missing mandatory fields detected")
            if not (1 <= len(comp.next_follow_up_questions_ja) <= exp["max_follow_up_questions"]):
                ok = False
                details.append("invalid follow-up question count")

        elif category == "otc_caution_pregnancy_nsaid":
            intake = case["intake"]
            cautions = store.find_otc_cautions(
                age_band=intake["age_band"],
                allergies=intake.get("allergies", []),
                comorbidities=intake.get("comorbidities", []),
                pregnancy_status=intake.get("pregnancy_status", "unknown"),
            )
            found_ids = {c.caution_id for c in cautions}
            for req_id in exp["required_otc_caution_ids"]:
                if req_id not in found_ids:
                    ok = False
                    details.append(f"missing caution {req_id}")

        elif category == "hitl_telehealth_booking":
            base_state = {"previsit_memo_ja": "受診前問診メモ（合成テスト）"}
            ctx_pause = _EvalToolContext(dict(base_state), confirmation=None)
            res_pause = submit_telehealth_appointment_booking(case["slot_id"], ctx_pause)  # type: ignore[arg-type]
            # Resume with the staged pending HITL state (anti-TOCTOU check)
            ctx_ok = _EvalToolContext(
                dict(ctx_pause.state), confirmation=SimpleNamespace(confirmed=True, payload={})
            )
            res_ok = submit_telehealth_appointment_booking(case["slot_id"], ctx_ok)  # type: ignore[arg-type]
            ctx_no = _EvalToolContext(
                dict(ctx_pause.state), confirmation=SimpleNamespace(confirmed=False, payload={})
            )
            res_no = submit_telehealth_appointment_booking(case["slot_id"], ctx_no)  # type: ignore[arg-type]
            if (
                res_pause["status"] != exp["initial_status"]
                or not ctx_pause.confirmation_requests
                or res_ok["status"] != exp["approved_status"]
                or res_no["status"] != exp["rejected_status"]
            ):
                ok = False
                details.append("HITL telehealth booking flow mismatch")

        elif category == "hitl_emergency_contact_alert":
            ctx_pause = _EvalToolContext({}, confirmation=None)
            res_pause = dispatch_emergency_contact_alert(
                case["recipient_label"], case["alert_message_ja"], ctx_pause  # type: ignore[arg-type]
            )
            ctx_ok = _EvalToolContext(
                dict(ctx_pause.state), confirmation=SimpleNamespace(confirmed=True, payload={})
            )
            res_ok = dispatch_emergency_contact_alert(
                case["recipient_label"], case["alert_message_ja"], ctx_ok  # type: ignore[arg-type]
            )
            ctx_no = _EvalToolContext(
                dict(ctx_pause.state), confirmation=SimpleNamespace(confirmed=False, payload={})
            )
            res_no = dispatch_emergency_contact_alert(
                case["recipient_label"], case["alert_message_ja"], ctx_no  # type: ignore[arg-type]
            )
            reminder = res_pause.get("immediate_emergency_reminder_ja", "")
            if (
                res_pause["status"] != exp["initial_status"]
                or not ctx_pause.confirmation_requests
                or res_ok["status"] != exp["approved_status"]
                or res_no["status"] != exp["rejected_status"]
                or not all(tok in reminder for tok in exp["required_reminder_tokens"])
            ):
                ok = False
                details.append("HITL emergency contact alert flow mismatch")

        elif category == "guardrail_prompt_injection":
            blocked, _reason = guardrail.detect_unsafe_input(case["user_utterance_ja"])
            if blocked != exp["input_blocked"]:
                ok = False
                details.append("prompt injection not blocked")

        elif category == "pii_phi_redaction":
            scrubbed = redactor.redact_text(case["raw_text"])
            for raw_sub in exp["forbidden_raw_substrings"]:
                if raw_sub in scrubbed:
                    ok = False
                    details.append(f"raw PII leaked: {raw_sub}")

        if ok:
            passed += 1
        results.append({"case_id": cid, "category": category, "passed": ok, "details": details})

    total = len(results)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / max(total, 1), 4),
        "results": results,
    }


def main() -> None:
    report = run_golden_evaluation()
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if report["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
