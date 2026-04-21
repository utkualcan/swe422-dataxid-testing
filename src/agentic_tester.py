"""Orchestrator — `python -m src.agentic_tester`.

Runs the test-profile × iterations matrix against the DataXID SDK, classifies
every failure, produces root-cause analysis for every non-pass finding, and
writes the two report artifacts.
"""
from __future__ import annotations

import sys
import warnings
from typing import Any

import pandas as pd

from src.analyzer import perform_rca
from src.classifier import Verdict, classify
from src.config import Settings, load_settings
from src.llm_client import LLMClient, get_llm_client
from src.personas import PERSONA_REGISTRY, build_user_prompt, validate_test_case
from src.reporter import (
    build_bug_report_entry,
    write_bug_reports_json,
    write_sabis_summary_md,
)
from src.sdk_runner import execute_test_case


def load_seed_dataset(name: str, n_rows: int = 500) -> pd.DataFrame:
    if name == "synthetic":
        return _synthetic_df(n_rows=200)
    if name == "adult":
        try:
            from sklearn.datasets import fetch_openml
            dataset = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
            df = dataset.frame.head(n_rows).reset_index(drop=True)
            return df.drop(columns=["fnlwgt", "education-num"], errors="ignore")
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"Adult dataset fetch failed ({e}); falling back to synthetic.",
                          stacklevel=2)
            return _synthetic_df(n_rows=200)
    if name == "titanic":
        try:
            from sklearn.datasets import fetch_openml
            dataset = fetch_openml(name="titanic", version=1, as_frame=True, parser="auto")
            return dataset.frame.head(n_rows).reset_index(drop=True)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"Titanic dataset fetch failed ({e}); falling back to synthetic.",
                          stacklevel=2)
            return _synthetic_df(n_rows=200)
    raise ValueError(f"Unknown seed dataset: {name}")


def _synthetic_df(n_rows: int = 200) -> pd.DataFrame:
    import numpy as np
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "age": rng.integers(18, 80, n_rows),
        "income_bracket": rng.choice(["low", "mid", "high"], n_rows,
                                        p=[0.5, 0.3, 0.2]),
        "hours_per_week": rng.integers(10, 80, n_rows),
        "has_degree": rng.choice([True, False], n_rows),
        "score": rng.normal(50, 15, n_rows).round(2),
    })


def run_matrix(settings: Settings, llm: LLMClient,
                seed_df: pd.DataFrame) -> list[dict]:
    history: list[dict] = []
    findings: list[dict] = []
    global_iter = 0

    for persona_id in settings.personas:
        persona = PERSONA_REGISTRY[persona_id]
        for i in range(settings.iterations_per_persona):
            global_iter += 1
            print(f"[pipeline] persona={persona_id} iter={i+1}/"
                  f"{settings.iterations_per_persona} — generating test case via LLM",
                  file=sys.stderr, flush=True)
            user_prompt = build_user_prompt(persona, history)
            try:
                raw = llm.complete_json(persona.system_prompt, user_prompt)
                tc = validate_test_case(raw)
            except Exception as e:  # noqa: BLE001
                print(f"[{persona_id} iter {i+1}] LLM test-case generation failed: {e}",
                      file=sys.stderr, flush=True)
                continue

            print(f"[pipeline] persona={persona_id} iter={i+1} — executing SDK "
                  f"(n_samples={tc.n_samples}, cols={len(tc.data_dict)})",
                  file=sys.stderr, flush=True)
            outcome = execute_test_case(tc, stub=settings.dry_run,
                                          iteration_index=global_iter)
            print(f"[pipeline] persona={persona_id} iter={i+1} — SDK done in "
                  f"{outcome.duration_s:.1f}s ok={outcome.ok} "
                  f"exc={outcome.exception_type}",
                  file=sys.stderr, flush=True)
            verdict = classify(outcome, tc, llm=llm)
            rca = None
            if verdict.verdict != Verdict.PASS:
                print(f"[pipeline] persona={persona_id} iter={i+1} — running RCA",
                      file=sys.stderr, flush=True)
                rca = perform_rca(outcome, tc, verdict, llm)

            entry = build_bug_report_entry(tc, outcome, verdict, rca)
            entry["id"] = f"FN-{len(findings)+1:04d}"
            entry["persona"] = persona_id
            entry["iteration"] = i + 1
            findings.append(entry)

            history.append({
                "persona": persona_id,
                "iteration": i + 1,
                "status": verdict.verdict.value,
                "reasoning_digest": tc.reasoning[:120],
                "outcome_digest": (outcome.exception_message or "ok")[:120],
            })
            history = history[-6:]

            _log_progress(entry)

    return findings


def _log_progress(entry: dict[str, Any]) -> None:
    tag = {"pass": "PASS", "true_bug": "BUG ", "false_positive": "FP  "}.get(
        entry["verdict"], "?"
    )
    sev = entry["severity"]["label"] if entry.get("is_true_bug") else "-"
    print(f"  [{tag}] {entry['id']} {entry['persona']:>10} "
          f"iter={entry['iteration']} severity={sev} "
          f"call={entry['sdk_function_called']}",
          file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    settings = load_settings(argv)
    print(f"[pipeline] iterations/persona={settings.iterations_per_persona}  "
          f"personas={list(settings.personas)}  "
          f"dry_run={settings.dry_run}  "
          f"dataset={settings.seed_dataset}",
          file=sys.stderr)

    llm = get_llm_client(settings)

    if not settings.dry_run and settings.dataxid_api_key:
        try:
            import dataxid
            dataxid.api_key = settings.dataxid_api_key
            print(f"[pipeline] dataxid.api_key configured "
                  f"(version={getattr(dataxid, '__version__', '?')})",
                  file=sys.stderr)
        except ImportError:
            print("[pipeline] dataxid not installed; proceeding may fail.",
                  file=sys.stderr)

    seed_df = load_seed_dataset(settings.seed_dataset)
    print(f"[pipeline] seed shape={seed_df.shape}", file=sys.stderr)

    findings = run_matrix(settings, llm, seed_df)

    json_path = settings.reports_dir / "bug_reports.json"
    md_path = settings.reports_dir / "sabis_submission_summary.md"
    write_bug_reports_json(findings, settings, json_path)
    write_sabis_summary_md(findings, settings, md_path)

    stats = {
        "total": len(findings),
        "pass": sum(1 for f in findings if f["verdict"] == "pass"),
        "true_bugs": sum(1 for f in findings if f.get("is_true_bug")),
        "false_positives": sum(1 for f in findings if f["verdict"] == "false_positive"),
    }
    print(
        f"[pipeline] done. total={stats['total']}  pass={stats['pass']}  "
        f"true_bugs={stats['true_bugs']}  false_positives={stats['false_positives']}",
        file=sys.stderr,
    )
    print(f"[pipeline] wrote {json_path}")
    print(f"[pipeline] wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
