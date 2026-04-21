"""Scenario-generator client abstraction with Groq adapter and offline Stub for CI/dry-run."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Protocol

from src.config import Settings


class LLMClient(Protocol):
    def complete_json(self, system: str, user: str, *, schema_hint: str = "") -> dict: ...


class GroqClient:
    """Groq chat completions with JSON-mode + one retry on malformed output."""

    def __init__(self, api_key: str, model: str) -> None:
        from groq import Groq
        self._client = Groq(api_key=api_key)
        self._model = model

    def complete_json(self, system: str, user: str, *, schema_hint: str = "") -> dict:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user + (f"\n\nSchema hint:\n{schema_hint}" if schema_hint else "")},
        ]
        last_err: Exception | None = None
        for attempt in range(2):
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.8 if attempt == 0 else 0.3,
            )
            raw = resp.choices[0].message.content or "{}"
            try:
                return json.loads(raw)
            except json.JSONDecodeError as e:
                last_err = e
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",
                                 "content": "Your previous output was not valid JSON. "
                                            "Return ONLY a single JSON object, no prose."})
        raise RuntimeError(f"Groq did not return valid JSON after 2 attempts: {last_err}")


class StubClient:
    """Deterministic offline client used by --dry-run and CI unit tests.

    Reads JSON fixtures from tests/fixtures/groq_response_<persona>.json and
    rotates them per call. Falls back to a hardcoded sample if fixtures are
    missing (keeps the pipeline runnable even before fixtures are written).
    """

    FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    _COUNTER: dict[str, int] = {}

    def complete_json(self, system: str, user: str, *, schema_hint: str = "") -> dict:
        role = self._infer_role(system)

        if role == "adjudicator":
            return {
                "verdict": "false_positive",
                "confidence": 0.75,
                "reasoning": "Stub adjudicator: error message matches a validation-shaped pattern.",
                "rule_suggestion": None,
            }
        if role == "rca":
            return {
                "root_cause_category": "input_validation",
                "technical_analysis": "Stub RCA: the SDK correctly rejected invalid input "
                                      "before the generator was invoked.",
                "likely_sdk_layer": "pydantic_input_schema",
                "fix_suggestion": "Consider naming the offending parameter in the error message "
                                  "to improve DX.",
                "is_true_bug": False,
                "severity_score": 1,
                "severity_label": "Cosmetic",
                "severity_justification": "Validation behaviour; informational only.",
            }

        persona_key = role  # "functional" | "edge_case" | "dx_critic"
        path = self.FIXTURE_DIR / f"groq_response_{persona_key}.json"
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            samples = data if isinstance(data, list) else [data]
            idx = self._COUNTER.get(persona_key, 0) % len(samples)
            self._COUNTER[persona_key] = idx + 1
            return samples[idx]

        return self._default_test_case(persona_key)

    @staticmethod
    def _infer_role(system: str) -> str:
        s = system.lower()
        if "root cause analysis" in s or "rca" in s:
            return "rca"
        if "sdk reliability engineer" in s or "adjudicator" in s:
            return "adjudicator"
        if "functional correctness" in s:
            return "functional"
        if "edge case" in s or "edge-case" in s:
            return "edge_case"
        if "developer experience" in s or "dx critic" in s:
            return "dx_critic"
        return "edge_case"

    @staticmethod
    def _default_test_case(persona: str) -> dict:
        rng = random.Random(hash(persona) & 0xFFFF)
        return {
            "reasoning": f"Stub fallback scenario for {persona}.",
            "category": {"functional": "Category 1: Functional",
                         "edge_case": "Category 2: Edge Cases",
                         "dx_critic": "Category 3: Developer Experience"}.get(persona, "Category 2: Edge Cases"),
            "data_dict": {
                "age": [rng.randint(18, 70) for _ in range(10)],
                "income": [rng.choice(["<=50K", ">50K"]) for _ in range(10)],
            },
            "params": {"n_samples": 20, "config_params": {"max_epochs": 5}},
            "expected_behavior": "Stub: expect SDK to return a 20-row DataFrame with the same columns.",
        }


def get_llm_client(settings: Settings) -> LLMClient:
    if settings.dry_run or not settings.groq_api_key:
        return StubClient()
    return GroqClient(api_key=settings.groq_api_key, model=settings.llm_model)
