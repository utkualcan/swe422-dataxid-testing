"""Shared pytest fixtures."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

# Ensure the repo root is on sys.path so `import src.*` works when tests run
# from anywhere (including GitHub Actions).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_client import StubClient  # noqa: E402
from src.personas import TestCase  # noqa: E402
from src.sdk_runner import SDKOutcome  # noqa: E402


@pytest.fixture
def fake_df() -> pd.DataFrame:
    return pd.DataFrame({
        "age": [25, 38, 45, 52, 19],
        "income": ["<=50K", ">50K", ">50K", ">50K", "<=50K"],
        "hours_per_week": [40, 45, 50, 60, 20],
    })


@pytest.fixture
def fake_test_case(fake_df) -> TestCase:
    return TestCase(
        reasoning="unit-test scenario",
        category="Category 1: Functional",
        data_dict={k: v.tolist() if hasattr(v, "tolist") else list(v) for k, v in fake_df.to_dict(orient="list").items()},
        params={"n_samples": 10, "config_params": {"max_epochs": 3}},
        expected_behavior="Expect a 10-row DataFrame matching input columns.",
    )


@pytest.fixture
def stub_llm() -> StubClient:
    return StubClient()


@pytest.fixture
def sdk_outcomes() -> dict[str, dict[str, Any]]:
    path = Path(__file__).parent / "fixtures" / "sdk_outcomes.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def make_outcome(**overrides: Any) -> SDKOutcome:
    """Helper for building SDKOutcome in tests."""
    defaults = dict(
        ok=False,
        sdk_function_called="dataxid.synthesize",
        input_shape=(5, 3),
        output_shape=None,
        duration_s=0.1,
        exception_type=None,
        exception_message=None,
        traceback_str=None,
        output_issues=[],
    )
    defaults.update(overrides)
    return SDKOutcome(**defaults)
