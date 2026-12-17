"""Automated regression tests for Golden Dataset and native ADK EvalSet schemas."""

from __future__ import annotations

import json
from pathlib import Path

from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet

from eval.run_eval_suite import run_golden_evaluation

EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"


def test_golden_dataset_passes_100_percent() -> None:
    report = run_golden_evaluation()
    assert report["total"] == 12
    assert report["failed"] == 0, f"Golden eval regressions detected: {report}"
    assert report["pass_rate"] == 1.0


def test_native_adk_evalset_and_config_validate_cleanly() -> None:
    evalset_raw = json.loads((EVAL_DIR / "kaze_triage.evalset.json").read_text(encoding="utf-8"))
    eval_set = EvalSet.model_validate(evalset_raw)
    assert eval_set.eval_set_id == "kaze_triage_golden_v1"
    assert len(eval_set.eval_cases) >= 4

    config_raw = json.loads((EVAL_DIR / "eval_config.json").read_text(encoding="utf-8"))
    eval_config = EvalConfig.model_validate(config_raw)
    assert eval_config.criteria["tool_trajectory_avg_score"] >= 0.8
