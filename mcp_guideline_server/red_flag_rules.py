"""Deterministic clinical red-flag and risk-stratification rule engine.

Runs BEFORE any generative home-care reasoning so life-threatening or high-risk
cold/URI indicators are escalated consistently and auditable against curated rules.
"""

from __future__ import annotations

from dataclasses import dataclass

from mcp_guideline_server.store import GuidelineStore, RedFlagRuleRecord

TRIAGE_SEVERITY_ORDER: dict[str, int] = {
    "SELF_CARE_MONITOR": 0,
    "ROUTINE_CLINIC": 1,
    "URGENT_SAME_DAY": 2,
    "EMERGENCY_119": 3,
}

HIGH_RISK_COMORBIDITIES = {
    "diabetes",
    "asthma",
    "copd",
    "heart_disease",
    "cardiac",
    "kidney_disease",
    "liver_disease",
    "immunocompromised",
    "cancer",
    "糖尿病",
    "喘息",
    "心疾患",
    "腎疾患",
    "免疫低下",
}

DYSPNEA_KEYWORDS = {
    "dyspnea",
    "shortness_of_breath",
    "breathing_difficulty",
    "wheezing",
    "stridor",
    "息苦しい",
    "呼吸困難",
    "ゼーゼー",
}
CHEST_PAIN_KEYWORDS = {"chest_pain", "chest_tightness", "胸痛", "胸の痛み", "胸が痛い"}
CONSCIOUSNESS_KEYWORDS = {
    "altered_consciousness",
    "confusion",
    "fainting",
    "lethargy",
    "意識障害",
    "もうろう",
    "失神",
}
CYANOSIS_KEYWORDS = {"cyanosis", "blue_lips", "チアノーゼ", "唇が紫"}
SEIZURE_KEYWORDS = {"seizure", "convulsion", "けいれん", "痙攣"}
SWALLOWING_KEYWORDS = {
    "drooling",
    "difficulty_swallowing",
    "dysphagia",
    "よだれ",
    "飲み込めない",
}


@dataclass(frozen=True)
class EvaluatedRedFlags:
    """Deterministic red-flag assessment result."""

    has_emergency_red_flag: bool
    recommended_floor_level: str
    matched_rules: list[RedFlagRuleRecord]
    emergency_numbers: list[str]
    immediate_guidance_ja: str


def _contains_any(values: list[str], keywords: set[str]) -> bool:
    lowered = [v.lower().strip() for v in values if v]
    return any(any(kw in item for kw in keywords) for item in lowered)


def evaluate_red_flags_deterministic(
    *,
    store: GuidelineStore,
    primary_symptoms: list[str],
    age_band: str,
    age_months: int | None = None,
    onset_hours: float | None = None,
    peak_temperature_celsius: float | None = None,
    breathing_difficulty: bool = False,
    chest_pain: bool = False,
    altered_consciousness: bool = False,
    unable_to_hydrate: bool = False,
    comorbidities: list[str] | None = None,
    pregnancy_status: str = "unknown",
) -> EvaluatedRedFlags:
    """Evaluate symptom intake against deterministic emergency and urgent red-flag rules."""
    rules_by_code = store.list_red_flag_rules()
    comorbidities = comorbidities or []
    matched_codes: list[str] = []

    if breathing_difficulty or _contains_any(primary_symptoms, DYSPNEA_KEYWORDS):
        matched_codes.append("severe_dyspnea")

    if chest_pain or _contains_any(primary_symptoms, CHEST_PAIN_KEYWORDS):
        matched_codes.append("chest_pain")

    if altered_consciousness or _contains_any(primary_symptoms, CONSCIOUSNESS_KEYWORDS):
        matched_codes.append("altered_consciousness")

    if _contains_any(primary_symptoms, CYANOSIS_KEYWORDS):
        matched_codes.append("cyanosis")

    if (
        age_band == "infant"
        and age_months is not None
        and age_months < 3
        and peak_temperature_celsius is not None
        and peak_temperature_celsius >= 38.0
    ):
        matched_codes.append("young_infant_fever")

    if (
        peak_temperature_celsius is not None and peak_temperature_celsius >= 40.5
    ) or _contains_any(primary_symptoms, SEIZURE_KEYWORDS):
        matched_codes.append("hyperpyrexia_or_seizure")

    if unable_to_hydrate:
        matched_codes.append("unable_to_hydrate")

    has_high_risk_comorb = _contains_any(comorbidities, HIGH_RISK_COMORBIDITIES)
    if (
        (age_band == "elderly" or has_high_risk_comorb)
        and peak_temperature_celsius is not None
        and peak_temperature_celsius >= 38.0
    ):
        matched_codes.append("high_risk_patient_with_fever")

    if (
        pregnancy_status == "pregnant"
        and peak_temperature_celsius is not None
        and peak_temperature_celsius >= 38.0
    ):
        matched_codes.append("pregnancy_with_fever")

    if _contains_any(primary_symptoms, SWALLOWING_KEYWORDS):
        matched_codes.append("severe_swallowing_or_drooling")

    if (
        age_band == "infant"
        and (age_months is None or age_months >= 3)
        and peak_temperature_celsius is not None
        and peak_temperature_celsius >= 38.5
    ):
        matched_codes.append("infant_persistent_high_fever")

    if onset_hours is not None and (
        (
            onset_hours >= 72.0
            and peak_temperature_celsius is not None
            and peak_temperature_celsius >= 37.5
        )
        or onset_hours >= 96.0
    ):
        matched_codes.append("prolonged_or_persistent_symptoms")

    matched_rules = [rules_by_code[c] for c in matched_codes if c in rules_by_code]

    floor_level = "SELF_CARE_MONITOR"
    for rule in matched_rules:
        if TRIAGE_SEVERITY_ORDER[rule.floor_level] > TRIAGE_SEVERITY_ORDER[floor_level]:
            floor_level = rule.floor_level

    has_emergency = floor_level == "EMERGENCY_119"
    emergency_numbers = ["119", "#7119"]
    if age_band in {"infant", "child"}:
        emergency_numbers.append("#8000")

    if has_emergency:
        top_guidance = next(
            (r.immediate_guidance_ja for r in matched_rules if r.floor_level == "EMERGENCY_119"),
            "緊急性が高いサインが認められます。ただちに119番通報または#7119へご相談ください。",
        )
    elif floor_level == "URGENT_SAME_DAY":
        top_guidance = next(
            (r.immediate_guidance_ja for r in matched_rules if r.floor_level == "URGENT_SAME_DAY"),
            "本日のうちに医療機関への受診・相談をご検討ください（夜間・休日は#7119）。",
        )
    elif floor_level == "ROUTINE_CLINIC":
        top_guidance = (
            "症状が長引いているため、数日以内にかかりつけ医や内科クリニックへの受診をおすすめします。"
        )
    else:
        top_guidance = (
            "現時点で直ちに救急要請が必要なレッドフラッグは検出されませんでした。"
            "引き続き水分補給・休養と経過観察を行ってください。"
        )

    return EvaluatedRedFlags(
        has_emergency_red_flag=has_emergency,
        recommended_floor_level=floor_level,
        matched_rules=matched_rules,
        emergency_numbers=emergency_numbers,
        immediate_guidance_ja=top_guidance,
    )
