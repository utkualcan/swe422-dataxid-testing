"""End-to-end pipeline tests with StubClient and stub SDK (no network)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agentic_tester import main
from src.reporter import aggregate_stats


def _run_dry(tmp_path: Path, iterations: int = 1,
              personas: str = "all") -> tuple[Path, Path]:
    argv = [
        "--dry-run",
        "--iterations", str(iterations),
        "--personas", personas,
        "--seed-dataset", "synthetic",
        "--reports-dir", str(tmp_path),
    ]
    code = main(argv)
    assert code == 0
    return tmp_path / "bug_reports.json", tmp_path / "sabis_submission_summary.md"


def test_dry_run_produces_both_artifacts(tmp_path):
    json_path, md_path = _run_dry(tmp_path, iterations=1, personas="all")
    assert json_path.exists()
    assert md_path.exists()


def test_report_shape_contract(tmp_path):
    json_path, _ = _run_dry(tmp_path, iterations=2, personas="all")
    with json_path.open("r", encoding="utf-8") as f:
        doc = json.load(f)

    assert set(doc.keys()) >= {
        "generated_at", "sdk_version", "pipeline_version", "environment",
        "run_config", "summary", "findings", "student",
    }
    assert doc["student"]["name"] == "Muhammet Utku Alcan"
    assert doc["student"]["id"] == "B211202037"
    assert doc["run_config"]["iterations_per_persona"] == 2
    assert isinstance(doc["findings"], list) and doc["findings"]

    for f in doc["findings"]:
        assert f["id"].startswith("FN-")
        assert f["persona"] in {"functional", "edge_case", "dx_critic"}
        assert f["verdict"] in {"pass", "true_bug", "false_positive"}
        assert "test_case" in f and "outcome" in f and "classifier" in f
        assert "reproducer" in f
        assert isinstance(f["test_case"]["input_shape"], list)


def test_summary_markdown_has_all_ten_sections(tmp_path):
    _, md_path = _run_dry(tmp_path, iterations=1, personas="all")
    content = md_path.read_text(encoding="utf-8")
    for n in range(1, 11):
        assert f"## {n}." in content, f"Section {n} missing from markdown"


def test_summary_markdown_contains_hardcoded_student_info(tmp_path):
    _, md_path = _run_dry(tmp_path, iterations=1, personas="functional")
    content = md_path.read_text(encoding="utf-8")
    assert "Muhammet Utku Alcan" in content
    assert "B211202037" in content
    assert "Worked individually" in content
    # Zero manual edits — no TBD placeholders allowed.
    assert "<TBD>" not in content
    assert "TBD" not in content.replace("KTBD", "")  # guard against false matches


def test_false_positives_are_filtered_and_not_in_bugs_section(tmp_path):
    """The edge_case fixture includes a max_epochs=-1 scenario that MUST be
    classified as a false positive, not reported as a bug."""
    json_path, md_path = _run_dry(tmp_path, iterations=3, personas="edge_case")
    with json_path.open("r", encoding="utf-8") as f:
        doc = json.load(f)
    # Must see at least one false positive (max_epochs=-1 fixture).
    assert doc["summary"]["false_positives"] >= 1
    # That fixture must NOT be classified as a true bug.
    fps = [x for x in doc["findings"] if x["verdict"] == "false_positive"]
    assert any(fp["classifier"]["rule_matched"] == "validation.greater_than_zero"
                for fp in fps), "max_epochs=-1 should match the greater_than_zero rule"


def test_aggregate_stats_counts_by_verdict():
    entries = [
        {"verdict": "pass", "is_true_bug": False, "severity": {"label": "None"}},
        {"verdict": "true_bug", "is_true_bug": True, "severity": {"label": "Critical"}},
        {"verdict": "true_bug", "is_true_bug": True, "severity": {"label": "Major"}},
        {"verdict": "false_positive", "is_true_bug": False, "severity": {"label": "Cosmetic"}},
    ]
    stats = aggregate_stats(entries)
    assert stats["total_iterations"] == 4
    assert stats["pass"] == 1
    assert stats["true_bugs"] == 2
    assert stats["false_positives"] == 1
    assert stats["by_severity"]["critical"] == 1
    assert stats["by_severity"]["major"] == 1
