"""Root Cause Analysis (RCA) module.

Sends the traceback, input payload, and expected behaviour through a structured
analysis prompt and returns a technical analysis plus severity score aligned
to the DataXID rubric. Includes post-processing guardrails that prevent a
FALSE_POSITIVE verdict from being escalated to a true bug by accident.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.classifier import ClassifierResult, Verdict
from src.llm_client import LLMClient
from src.personas import TestCase
from src.sdk_runner import SDKOutcome


SEVERITY_TABLE = {
    "Critical": 10,
    "Major": 7,
    "Minor": 3,
    "Cosmetic": 1,
    "DX Feedback": 3,
    "New Feature": 5,
}

ROOT_CAUSE_CATEGORIES = (
    "input_validation",
    "sdk_crash",
    "data_integrity",
    "api_contract",
    "performance",
    "dx_issue",
)


@dataclass
class RCAReport:
    root_cause_category: str
    technical_analysis: str
    likely_sdk_layer: str
    fix_suggestion: str
    is_true_bug: bool
    severity_score: int
    severity_label: str
    severity_justification: str


RCA_SYSTEM_PROMPT = """\
You are a senior SDK engineer performing Root Cause Analysis on a failed test
of the DataXID Python SDK. Be concrete. Avoid hand-waving. If the traceback is
ambiguous, say so.

DataXID severity rubric (official):
  Critical (10): SDK not working, no data generated — crash, hang, data loss.
  Major (7):    Function works but output is incorrect — wrong dtypes/cols/distribution.
  Minor (3):    Small issue, workaround exists — misleading error, slow performance.
  Cosmetic (1): typo, formatting.
  DX Feedback (1-5): Confusing naming, poor error messages, undocumented defaults.
  New Feature (1-10).

IMPORTANT: A pydantic ValidationError on invalid input (e.g. max_epochs=-1
producing "Input should be greater than 0") is EXPECTED behaviour and is NOT
a true bug. Set is_true_bug=false, category=input_validation, severity <= 3
in that case.

Return ONLY a JSON object with this shape:
{
  "root_cause_category": "input_validation|sdk_crash|data_integrity|api_contract|performance|dx_issue",
  "technical_analysis": "3-6 sentences",
  "likely_sdk_layer": "pydantic_input_schema|pandas_coercion|backend_generator|http_client|serialization|unknown",
  "fix_suggestion": "one concrete change the SDK team could make",
  "is_true_bug": true|false,
  "severity_score": int,
  "severity_label": "Critical|Major|Minor|Cosmetic|DX Feedback|New Feature",
  "severity_justification": "why this score given the rubric"
}"""


def perform_rca(outcome: SDKOutcome, tc: TestCase,
                 verdict: ClassifierResult, llm: LLMClient) -> RCAReport:
    user_prompt = _build_user_prompt(outcome, tc, verdict)
    try:
        raw = llm.complete_json(RCA_SYSTEM_PROMPT, user_prompt)
    except Exception as e:  # noqa: BLE001
        return _fallback_rca(verdict, reason=f"LLM RCA failed: {e}")

    return _normalize_rca(raw, verdict, outcome)


def _build_user_prompt(outcome: SDKOutcome, tc: TestCase,
                        verdict: ClassifierResult) -> str:
    preview = _preview_data_dict(tc.data_dict)
    return (
        f"SDK function called: {outcome.sdk_function_called}\n"
        f"Input shape: {outcome.input_shape}\n"
        f"Input data_dict preview (first 3 rows per column): "
        f"{json.dumps(preview, default=str)}\n"
        f"Input params: {json.dumps(tc.params, default=str)}\n"
        f"Test generator's predicted behaviour: {tc.expected_behavior}\n"
        f"Preliminary classifier verdict: {verdict.verdict.value} "
        f"(rule_matched={verdict.rule_matched}, confidence={verdict.confidence:.2f})\n"
        f"Output shape: {outcome.output_shape}\n"
        f"Output issues: {outcome.output_issues}\n\n"
        f"Exception type: {outcome.exception_type}\n"
        f"Exception message: {outcome.exception_message}\n"
        f"Duration: {outcome.duration_s:.3f}s\n\n"
        f"Traceback (truncated):\n{outcome.traceback_str or '(no traceback; success with issues)'}\n"
    )


def _preview_data_dict(data_dict: dict[str, list], n: int = 3) -> dict[str, list]:
    out: dict[str, list] = {}
    for k, v in list(data_dict.items())[:8]:  # cap columns shown
        if isinstance(v, list):
            out[k] = v[:n]
        else:
            out[k] = [v]
    return out


def _normalize_rca(raw: dict, verdict: ClassifierResult,
                    outcome: SDKOutcome) -> RCAReport:
    category = str(raw.get("root_cause_category", "unknown")).lower().strip()
    if category not in ROOT_CAUSE_CATEGORIES:
        category = "unknown"

    label_raw = str(raw.get("severity_label", "Minor")).strip()
    label = _coerce_label(label_raw)
    try:
        score = int(raw.get("severity_score", SEVERITY_TABLE[label]))
    except (TypeError, ValueError):
        score = SEVERITY_TABLE[label]
    # Snap score to the canonical value for the label.
    score = SEVERITY_TABLE.get(label, 3)

    is_true_bug = bool(raw.get("is_true_bug", False))

    # Guardrail 1: classifier says FALSE_POSITIVE -> force is_true_bug=false,
    # clamp severity to Minor/Cosmetic/DX range.
    if verdict.verdict == Verdict.FALSE_POSITIVE:
        is_true_bug = False
        if score > 3:
            score = 1
            label = "Cosmetic"
        if category == "sdk_crash":
            category = "input_validation"

    # Guardrail 2: classifier says TRUE_BUG -> force is_true_bug=true, score >= 3.
    if verdict.verdict == Verdict.TRUE_BUG:
        is_true_bug = True
        if score < 3:
            score = 3
            label = "Minor"

    return RCAReport(
        root_cause_category=category,
        technical_analysis=str(raw.get("technical_analysis", "")).strip()
        or "(no technical analysis provided)",
        likely_sdk_layer=str(raw.get("likely_sdk_layer", "unknown")).strip() or "unknown",
        fix_suggestion=str(raw.get("fix_suggestion", "")).strip()
        or "(no fix suggestion provided)",
        is_true_bug=is_true_bug,
        severity_score=score,
        severity_label=label,
        severity_justification=str(raw.get("severity_justification", "")).strip()
        or "(no justification provided)",
    )


def _coerce_label(raw: str) -> str:
    lower = raw.lower()
    mapping = {
        "critical": "Critical",
        "major": "Major",
        "minor": "Minor",
        "cosmetic": "Cosmetic",
        "dx": "DX Feedback",
        "dx feedback": "DX Feedback",
        "new feature": "New Feature",
        "feature": "New Feature",
    }
    for key, val in mapping.items():
        if key in lower:
            return val
    return "Minor"


def _fallback_rca(verdict: ClassifierResult, reason: str) -> RCAReport:
    if verdict.verdict == Verdict.FALSE_POSITIVE:
        return RCAReport(
            root_cause_category="input_validation",
            technical_analysis=f"(RCA unavailable: {reason}) Classifier matched "
                                f"rule {verdict.rule_matched}; treating as validation behaviour.",
            likely_sdk_layer="pydantic_input_schema",
            fix_suggestion="None — SDK correctly rejected invalid input.",
            is_true_bug=False,
            severity_score=1,
            severity_label="Cosmetic",
            severity_justification="Validation rejection; informational only.",
        )
    return RCAReport(
        root_cause_category="sdk_crash",
        technical_analysis=f"(RCA unavailable: {reason}) Classifier indicates "
                            f"true bug; investigate manually.",
        likely_sdk_layer="unknown",
        fix_suggestion="Investigate traceback manually.",
        is_true_bug=True,
        severity_score=7,
        severity_label="Major",
        severity_justification="Unhandled failure without RCA context.",
    )
