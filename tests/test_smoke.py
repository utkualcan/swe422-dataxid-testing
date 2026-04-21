"""Live smoke test — requires real DataXID + Groq keys. Marked 'live' and
skipped by default. Only the GitHub Actions integration job runs this."""
from __future__ import annotations

import os

import pytest

from src.agentic_tester import load_seed_dataset, run_matrix
from src.config import Settings
from src.llm_client import get_llm_client

pytestmark = pytest.mark.live


def _keys_present() -> bool:
    return bool(os.getenv("DATAXID_API_KEY")) and bool(os.getenv("GROQ_API_KEY"))


@pytest.mark.skipif(not _keys_present(), reason="Live DataXID + Groq keys required")
def test_single_iteration_of_edge_case_persona_smoke(tmp_path):
    settings = Settings(
        dataxid_api_key=os.getenv("DATAXID_API_KEY"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        llm_model="llama-3.3-70b-versatile",
        iterations_per_persona=1,
        personas=("edge_case",),
        dry_run=False,
        seed_dataset="synthetic",
        reports_dir=tmp_path,
    )
    llm = get_llm_client(settings)
    seed = load_seed_dataset("synthetic")
    findings = run_matrix(settings, llm, seed)
    assert len(findings) == 1
    entry = findings[0]
    assert entry["verdict"] in {"pass", "true_bug", "false_positive"}
    assert entry["persona"] == "edge_case"
    assert entry["test_case"]["expected_behavior"]
