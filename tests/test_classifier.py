"""Tests the True-Bug vs False-Positive classifier."""
from __future__ import annotations

import pytest

from src.classifier import (
    TRUE_BUG_FAST_PATH,
    VALIDATION_ERROR_PATTERNS,
    Verdict,
    classify,
)

from tests.conftest import make_outcome


@pytest.mark.parametrize("msg, expected_rule", [
    ("Input should be greater than 0", "validation.greater_than_zero"),
    ("input should be greater than 0", "validation.greater_than_zero"),
    ("Input should be a valid integer, got a number with a fractional part",
     "validation.integer_no_fractional"),
    ("Input should be greater than or equal to 1", "validation.greater_than_equal"),
    ("Input should be less than or equal to 100", "validation.less_than_equal"),
    ("field required", "validation.required_field"),
    ("extra inputs are not permitted", "validation.extra_forbidden"),
    ("DataFrame is empty; at least 1 row required", "validation.empty_dataframe"),
    ("n_samples must be positive", "validation.n_samples_range"),
    ("unexpected keyword argument 'max_epoch'", "validation.extra_forbidden"),
])
def test_validation_patterns_match_false_positive(msg, expected_rule, fake_test_case):
    outcome = make_outcome(exception_type="ValueError", exception_message=msg,
                            traceback_str="Traceback line")
    result = classify(outcome, fake_test_case, llm=None)
    assert result.verdict == Verdict.FALSE_POSITIVE, f"{msg!r} should be a false positive"
    assert result.rule_matched == expected_rule


@pytest.mark.parametrize("exc_type", list(TRUE_BUG_FAST_PATH))
def test_fast_path_true_bugs(exc_type, fake_test_case):
    outcome = make_outcome(exception_type=exc_type,
                            exception_message="some message",
                            traceback_str="...")
    result = classify(outcome, fake_test_case, llm=None)
    assert result.verdict == Verdict.TRUE_BUG
    assert result.rule_matched.startswith("true_bug.")


def test_empty_exception_message_is_true_bug(fake_test_case):
    outcome = make_outcome(exception_type="RuntimeError",
                            exception_message="",
                            traceback_str="...")
    result = classify(outcome, fake_test_case, llm=None)
    assert result.verdict == Verdict.TRUE_BUG


def test_none_exception_message_is_true_bug(fake_test_case):
    outcome = make_outcome(exception_type="RuntimeError",
                            exception_message=None,
                            traceback_str="...")
    result = classify(outcome, fake_test_case, llm=None)
    assert result.verdict == Verdict.TRUE_BUG


def test_pass_verdict_when_ok_and_no_issues(fake_test_case):
    outcome = make_outcome(ok=True, output_shape=(10, 3), duration_s=0.5)
    result = classify(outcome, fake_test_case, llm=None)
    assert result.verdict == Verdict.PASS
    assert result.confidence == 1.0


def test_output_issues_override_ok_to_true_bug(fake_test_case):
    outcome = make_outcome(
        ok=False,
        output_shape=(5, 3),
        output_issues=["row count mismatch: expected 10, got 5"],
    )
    result = classify(outcome, fake_test_case, llm=None)
    assert result.verdict == Verdict.TRUE_BUG
    assert "output" in (result.rule_matched or "")


def test_unknown_error_without_llm_defaults_to_false_positive(fake_test_case):
    outcome = make_outcome(
        exception_type="ValueError",
        exception_message="some weird error nobody predicted",
        traceback_str="...",
    )
    result = classify(outcome, fake_test_case, llm=None)
    assert result.verdict == Verdict.FALSE_POSITIVE
    assert result.confidence < 0.7
    assert result.rule_matched == "default.conservative_no_llm"


def test_unknown_error_with_llm_uses_adjudicator(fake_test_case, stub_llm):
    outcome = make_outcome(
        exception_type="ValueError",
        exception_message="some weird error nobody predicted",
        traceback_str="...",
    )
    result = classify(outcome, fake_test_case, llm=stub_llm)
    # StubClient's adjudicator branch returns false_positive by design
    assert result.verdict == Verdict.FALSE_POSITIVE
    assert result.llm_reasoning is not None


def test_validation_patterns_list_nonempty():
    assert len(VALIDATION_ERROR_PATTERNS) >= 10
    for slug, pattern, desc in VALIDATION_ERROR_PATTERNS:
        assert slug.startswith("validation.")
        assert pattern is not None
        assert desc
