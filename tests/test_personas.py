"""Tests for test-profile briefings, JSON schema validation, and stub fixtures."""
from __future__ import annotations

import pytest

from src.personas import (
    PERSONA_REGISTRY,
    build_user_prompt,
    validate_test_case,
)


def test_all_three_personas_registered():
    assert set(PERSONA_REGISTRY.keys()) == {"functional", "edge_case", "dx_critic"}


@pytest.mark.parametrize("persona_id", ["functional", "edge_case", "dx_critic"])
def test_persona_system_prompt_nonempty_and_mentions_schema(persona_id):
    persona = PERSONA_REGISTRY[persona_id]
    assert persona.system_prompt.strip()
    # All persona prompts must demand JSON output with the required fields.
    assert "expected_behavior" in persona.system_prompt
    assert "reasoning" in persona.system_prompt
    assert "data_dict" in persona.system_prompt


def test_edge_case_persona_warns_about_false_positives():
    prompt = PERSONA_REGISTRY["edge_case"].system_prompt
    # This is the most critical prompt-level guard against the false-positive
    # problem the starter kit warned about.
    assert "false positive" in prompt.lower() or "FALSE POSITIVE" in prompt


def test_build_user_prompt_includes_persona_name():
    p = PERSONA_REGISTRY["functional"]
    text = build_user_prompt(p, history=[])
    assert p.display_name in text


def test_build_user_prompt_truncates_history_to_six():
    p = PERSONA_REGISTRY["edge_case"]
    huge_history = [{"iteration": i, "status": "pass"} for i in range(100)]
    text = build_user_prompt(p, history=huge_history)
    # Cannot test exact slice, but the serialised history block should be bounded.
    assert text.count('"iteration"') <= 6


def test_validate_test_case_accepts_well_formed_json():
    raw = {
        "reasoning": "test",
        "category": "Category 2: Edge Cases",
        "data_dict": {"a": [1, 2, 3], "b": [4, 5, 6]},
        "params": {"n_samples": 10, "config_params": {"max_epochs": 3}},
        "expected_behavior": "Should succeed.",
    }
    tc = validate_test_case(raw)
    assert tc.n_samples == 10
    assert tc.config_params == {"max_epochs": 3}
    assert tc.expected_behavior == "Should succeed."


def test_validate_test_case_coerces_ragged_lists():
    raw = {
        "reasoning": "test",
        "category": "Category 2: Edge Cases",
        "data_dict": {"a": [1, 2, 3, 4], "b": [5, 6]},
        "params": {"n_samples": 5, "config_params": {}},
        "expected_behavior": "test",
    }
    tc = validate_test_case(raw)
    # Both columns should be padded/truncated to the same length (4).
    lens = {len(v) for v in tc.data_dict.values()}
    assert len(lens) == 1


def test_validate_test_case_provides_defaults_on_missing_fields():
    raw = {}  # worst case
    tc = validate_test_case(raw)
    assert tc.data_dict
    assert tc.n_samples >= 1
    assert tc.expected_behavior


def test_validate_test_case_rejects_non_dict():
    with pytest.raises(ValueError):
        validate_test_case("not a dict")  # type: ignore[arg-type]


def test_stub_client_returns_fixture_for_each_persona(stub_llm):
    """Each persona's fixture JSON must parse as a valid TestCase."""
    for persona_id in ("functional", "edge_case", "dx_critic"):
        persona = PERSONA_REGISTRY[persona_id]
        raw = stub_llm.complete_json(persona.system_prompt,
                                       build_user_prompt(persona, []))
        tc = validate_test_case(raw)
        assert tc.expected_behavior
        assert tc.data_dict
        assert tc.n_samples >= 1
