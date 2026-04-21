"""Hybrid True-Bug / False-Positive classifier.

Decision tree:

    outcome.ok is True
    |-- validate_synthetic_output issues?
    |   |-- yes -> TRUE_BUG  (silent corruption)
    |   `-- no  -> PASS
    `--
    outcome.ok is False
    |-- exception_type in TRUE_BUG_FAST_PATH OR message empty?
    |   |-- yes -> TRUE_BUG
    `-- else
        |-- any VALIDATION_ERROR_PATTERNS match?
        |   |-- yes -> FALSE_POSITIVE
        `-- else
            `-- heuristic adjudicator -> TRUE_BUG or FALSE_POSITIVE
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from src.llm_client import LLMClient
from src.personas import TestCase
from src.sdk_runner import SDKOutcome


class Verdict(str, Enum):
    PASS = "pass"
    TRUE_BUG = "true_bug"
    FALSE_POSITIVE = "false_positive"


@dataclass
class ClassifierResult:
    verdict: Verdict
    rule_matched: str | None
    llm_reasoning: str | None
    confidence: float
    rule_suggestion: str | None = None


# Case-insensitive patterns that indicate the SDK correctly rejected invalid input.
# Keyed by slug for easy tracking in reports.
VALIDATION_ERROR_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("validation.greater_than_zero",
     re.compile(r"input should be greater than 0", re.I),
     "max_epochs/learning_rate rejected"),
    ("validation.integer_no_fractional",
     re.compile(r"input should be a valid integer.*fractional part", re.I),
     "int field got a fractional float"),
    ("validation.greater_than_equal",
     re.compile(r"input should be greater than or equal to \d+", re.I),
     "lower bound rejected"),
    ("validation.less_than_equal",
     re.compile(r"input should be less than or equal to \d+", re.I),
     "upper bound rejected"),
    ("validation.type_int",
     re.compile(r"input should be a valid integer", re.I),
     "non-int rejected"),
    ("validation.type_float",
     re.compile(r"input should be a valid (number|float)", re.I),
     "non-float rejected"),
    ("validation.type_bool",
     re.compile(r"input should be a valid boolean", re.I),
     "non-bool rejected"),
    ("validation.type_str",
     re.compile(r"input should be a valid string", re.I),
     "non-str rejected"),
    ("validation.required_field",
     re.compile(r"field required|missing.*required", re.I),
     "required kwarg missing"),
    ("validation.enum_literal",
     re.compile(r"input should be (one of|'[^']+')", re.I),
     "enum/Literal rejected"),
    ("validation.extra_forbidden",
     re.compile(r"extra inputs? are not permitted|unexpected keyword argument", re.I),
     "unknown ModelConfig kwarg"),
    ("validation.empty_dataframe",
     re.compile(r"(dataframe|data).*(is )?empty|no (rows|columns)|at least \d+ row", re.I),
     "empty df correctly rejected"),
    ("validation.n_samples_range",
     re.compile(r"n_samples (must be|should be).*(positive|>\s*0|greater)", re.I),
     "n_samples rejected"),
    ("validation.unsupported_dtype",
     re.compile(r"unsupported (dtype|type)|cannot handle.*(complex|object|datetime)", re.I),
     "dtype rejected"),
    ("validation.single_column",
     re.compile(r"at least (two|2) columns? required", re.I),
     "single-column df rejected"),
    ("validation.auth",
     re.compile(r"(api[_ ]?key|authentication|unauthorized)", re.I),
     "auth error (out of scope for bug counting)"),
]


# Exception types that indicate the SDK itself crashed — straight to TRUE_BUG.
TRUE_BUG_FAST_PATH: set[str] = {
    "TimeoutError",
    "RecursionError",
    "MemoryError",
    "OverflowError",
    "SystemExit",
    "SegmentationFault",
}


ADJUDICATOR_SYSTEM = """\
You are a staff-level SDK reliability engineer reviewing an automated test failure
of the DataXID Python SDK. Decide whether the failure is a TRUE BUG in the SDK
or a FALSE POSITIVE (the SDK correctly rejected invalid input from the test
generator).

Ground rules:
- FALSE POSITIVE = the SDK refused obviously invalid input with a clear,
  actionable error message. Example: max_epochs=-1 -> "Input should be greater
  than 0". This is expected, defensive behaviour.
- TRUE BUG = unhandled crash, infinite loop/hang, silent data corruption, wrong
  output shape, wrong dtypes, distribution that ignores the input, misleading
  or empty error message, incorrect type coercion.
- When in doubt, err toward FALSE POSITIVE. A false bug report harms credibility.

Return ONLY valid JSON with this shape:
{
  "verdict": "true_bug" | "false_positive",
  "confidence": 0.0-1.0,
  "reasoning": "2-4 sentences",
  "rule_suggestion": "short slug for a regex rule we could add, or null"
}"""


def classify(outcome: SDKOutcome, tc: TestCase,
             llm: Optional[LLMClient] = None) -> ClassifierResult:
    # 1. Success with silent-corruption issues -> TRUE_BUG
    if outcome.ok is False and outcome.output_issues:
        return ClassifierResult(
            verdict=Verdict.TRUE_BUG,
            rule_matched="output.shape_or_dtype_mismatch",
            llm_reasoning=None,
            confidence=0.98,
        )
    if outcome.ok is True and outcome.output_issues:
        # Defensive: ok=True with issues shouldn't happen (sdk_runner normalizes),
        # but treat it as a true bug if it does.
        return ClassifierResult(
            verdict=Verdict.TRUE_BUG,
            rule_matched="output.silent_corruption",
            llm_reasoning=None,
            confidence=0.95,
        )

    # 2. Full pass
    if outcome.ok:
        return ClassifierResult(
            verdict=Verdict.PASS,
            rule_matched=None,
            llm_reasoning=None,
            confidence=1.0,
        )

    # 3. Exception path
    exc_type = outcome.exception_type or ""
    exc_msg = (outcome.exception_message or "").strip()

    # 3a. Fast-path true bugs
    if exc_type in TRUE_BUG_FAST_PATH or not exc_msg:
        return ClassifierResult(
            verdict=Verdict.TRUE_BUG,
            rule_matched=f"true_bug.{exc_type or 'empty_message'}",
            llm_reasoning=None,
            confidence=0.99,
        )

    # 3b. Rule-based FALSE_POSITIVE
    for slug, pattern, _desc in VALIDATION_ERROR_PATTERNS:
        if pattern.search(exc_msg):
            return ClassifierResult(
                verdict=Verdict.FALSE_POSITIVE,
                rule_matched=slug,
                llm_reasoning=None,
                confidence=0.95,
            )

    # 3c. heuristic adjudicator — only on unresolved cases
    if llm is None:
        # No adjudicator available — conservative default: FALSE_POSITIVE,
        # because an unknown error from a test generator hammering invalid input
        # is most commonly still validation.
        return ClassifierResult(
            verdict=Verdict.FALSE_POSITIVE,
            rule_matched="default.conservative_no_llm",
            llm_reasoning="No adjudicator LLM available; default to FALSE_POSITIVE.",
            confidence=0.55,
        )

    user_prompt = _build_adjudicator_user(outcome, tc)
    try:
        raw = llm.complete_json(ADJUDICATOR_SYSTEM, user_prompt,
                                 schema_hint='{"verdict": "true_bug|false_positive", '
                                             '"confidence": 0.0-1.0, "reasoning": "...", '
                                             '"rule_suggestion": "slug|null"}')
    except Exception as e:  # noqa: BLE001
        return ClassifierResult(
            verdict=Verdict.FALSE_POSITIVE,
            rule_matched="default.llm_error",
            llm_reasoning=f"heuristic adjudicator failed: {e}",
            confidence=0.4,
        )

    verdict_raw = str(raw.get("verdict", "false_positive")).lower()
    if verdict_raw not in ("true_bug", "false_positive"):
        verdict_raw = "false_positive"
    try:
        confidence = float(raw.get("confidence", 0.6))
    except (TypeError, ValueError):
        confidence = 0.6
    return ClassifierResult(
        verdict=Verdict(verdict_raw),
        rule_matched=None,
        llm_reasoning=str(raw.get("reasoning", "")).strip() or None,
        confidence=max(0.0, min(1.0, confidence)),
        rule_suggestion=raw.get("rule_suggestion"),
    )


def _build_adjudicator_user(outcome: SDKOutcome, tc: TestCase) -> str:
    return (
        f"Test-generator reasoning: {tc.reasoning}\n"
        f"Test-generator expected behaviour: {tc.expected_behavior}\n"
        f"Category: {tc.category}\n"
        f"Input shape: {outcome.input_shape}\n"
        f"Config params: {json.dumps(tc.config_params)}\n\n"
        f"SDK call: {outcome.sdk_function_called}\n"
        f"Exception type: {outcome.exception_type}\n"
        f"Exception message: {outcome.exception_message}\n"
        f"Traceback (truncated):\n{outcome.traceback_str or '(none)'}\n"
    )
