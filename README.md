# DataXID SDK Automated Test Framework

An automated, role-driven test framework for the [DataXID Python SDK](https://docs.dataxid.com). Generates diverse test scenarios, exercises the SDK under timeout-bounded execution, adjudicates failures between true bugs and expected validation rejections, and produces structured findings with root-cause analysis.

Built for the **SWE422 — Introduction to Large Language Models** course (Sakarya University, Spring 2026).

> **Author:** Muhammet Utku Alcan · **Student ID:** B211202037

---

## Highlights

- **Three specialized test profiles** — Functional Specialist, Edge-Case Warrior, DX Critic — each targeting a distinct bug class.
- **Hybrid classifier** — a 16-rule regex pre-filter for pydantic-style validation errors, with a heuristic adjudicator as fallback, keeping false-positive noise close to zero.
- **Systematic root-cause analysis** on every non-pass finding, emitting severity, likely SDK layer, and concrete fix suggestion.
- **Timeout-bounded SDK execution** via a manually-managed `ThreadPoolExecutor` with `cancel_futures=True`, preventing runaway training calls from hanging the suite.
- **GitHub Actions CI** with an Ubuntu + macOS × Python 3.11 + 3.12 matrix, plus a secrets-gated live integration job that uploads real-run artifacts.
- **Offline dry-run mode** — the full framework runs end-to-end in CI without any credentials via a deterministic `StubClient` and stub SDK.
- **Audit trail published.** The full JSON report of the live run (`reports/bug_reports.json`) is committed as technical evidence — 9 true bugs, 6 false positives filtered, each finding carrying reproducer + RCA + fix suggestion.

---

## Architecture

```mermaid
flowchart LR
    subgraph Profiles["Test Profiles"]
        F[Functional Specialist]
        E[Edge-Case Warrior]
        D[DX Critic]
    end
    Profiles --> G[Scenario Generator<br/>llm_client.py]
    G --> V[TestCase Validator<br/>personas.py]
    V --> R[SDK Runner<br/>sdk_runner.py<br/>timeout-bounded]
    R --> C[Hybrid Classifier<br/>classifier.py<br/>rules + adjudicator]
    C -->|true_bug / false_positive| A[Root-Cause Analyzer<br/>analyzer.py]
    C -->|pass| Rep
    A --> Rep[Reporter<br/>reporter.py]
    Rep --> J[(bug_reports.json)]
    Rep --> M[(sabis_submission_summary.md)]
```

### Framework components

| Module | Responsibility |
| --- | --- |
| `src/config.py` | CLI parsing, `Settings` dataclass, env loading (dotenv) |
| `src/llm_client.py` | Groq client wrapper with JSON-mode + offline `StubClient` |
| `src/personas.py` | Three test-profile briefings + `TestCase` schema validator |
| `src/sdk_runner.py` | Timeout-bounded SDK execution, output-shape validation, safety caps (`CONFIG_SAFETY_CAPS`) |
| `src/classifier.py` | Rule-based pre-filter + heuristic adjudicator decision tree |
| `src/analyzer.py` | Structured root-cause analysis with rubric-aligned severity |
| `src/reporter.py` | Writes `bug_reports.json` + `sabis_submission_summary.md` |
| `src/agentic_tester.py` | Orchestrator entrypoint (`python -m src.agentic_tester`) |

---

## Quick start

```bash
# 1. Install
python -m venv .venv && source .venv/Scripts/activate   # Git Bash on Windows
pip install -r requirements.txt

# 2. Configure keys
cp .env.example .env
# Edit .env with DATAXID_API_KEY and GROQ_API_KEY

# 3. Verify locally without credentials (stub SDK + StubClient)
pytest tests/ -v -m "not live"                           # 41 tests
python -m src.agentic_tester --dry-run --iterations 2 --personas all

# 4. Full live run
python -m src.agentic_tester --iterations 5 --personas all --seed-dataset adult
```

Outputs land in `reports/` (git-ignored by default).

---

## CLI reference

| Flag | Default | Description |
| --- | --- | --- |
| `--iterations N` | `5` | Scenarios per test profile |
| `--personas` | `all` | `all` or comma-separated subset of `functional,edge_case,dx_critic` |
| `--dry-run` | `false` | Use `StubClient` + stub SDK; no network |
| `--seed-dataset` | `adult` | `adult`, `titanic`, or `synthetic` |
| `--reports-dir PATH` | `reports` | Output directory |
| `--llm-model NAME` | `llama-3.3-70b-versatile` | Scenario-generator model |

---

## Testing strategy

| Category | Profile | What it catches |
| --- | --- | --- |
| Functional | Functional Specialist | Wrong row counts, dropped columns, dtype regressions, distribution drift on well-formed input |
| Edge cases | Edge-Case Warrior | Hangs on pathological input, silent corruption from subtle dtype tricks, unicode handling |
| Developer experience | DX Critic | Opaque error messages, silent misconfiguration on typo kwargs, undocumented defaults |

Every generated scenario carries an `expected_behavior` prediction. The root-cause-analysis module compares actual-vs-expected so surprising outcomes get the closest scrutiny.

### Safety caps

The real `dataxid.ModelConfig` defaults to `max_epochs=100` and `timeout=14400s` (4 hours) — unusable for an automated suite. `src/sdk_runner.py` wraps every config with `CONFIG_SAFETY_CAPS = {max_epochs: 5, time_limit_seconds: 45, timeout: 90, early_stop_patience: 2}`. Findings still surface under these caps (and the framework's own 90-second per-call timeout catches anything that ignores them).

---

## CI/CD

The workflow `.github/workflows/dataxid-test-pipeline.yml` defines two jobs:

1. **unit-tests** — runs `pytest tests/ -m "not live"` and a dry-run of the orchestrator across `{ubuntu-latest, macos-latest} × {3.11, 3.12}`. No secrets required. Uploads `reports-dryrun-*` artifacts per matrix cell.
2. **integration** — gated on `DATAXID_API_KEY` + `GROQ_API_KEY` secrets being configured. Runs the full live framework and uploads `reports-live` artifact. Triggered by `workflow_dispatch` or push to `main`.

Enable live CI by adding the two secrets in **Settings → Secrets and variables → Actions**, then trigger via **Actions → dataxid-test-pipeline → Run workflow**.

---

## Extending the framework

| Task | Touch points |
| --- | --- |
| Add a new test profile | Add `PersonaSpec` entry in [src/personas.py](src/personas.py); add fixture JSON in [tests/fixtures/](tests/fixtures/) |
| Add a new classifier rule | Append to `VALIDATION_ERROR_PATTERNS` in [src/classifier.py](src/classifier.py); cover it in [tests/test_classifier.py](tests/test_classifier.py) |
| Support a new scenario-generator backend | Implement the `LLMClient` protocol in [src/llm_client.py](src/llm_client.py); route via `get_llm_client` |
| Add a new seed dataset | Extend `load_seed_dataset` in [src/agentic_tester.py](src/agentic_tester.py); add the choice to the CLI parser in [src/config.py](src/config.py) |

---

## Project structure

```
src/
    __init__.py
    agentic_tester.py       # orchestrator / CLI entrypoint
    analyzer.py             # root-cause analysis
    classifier.py           # true-bug vs false-positive verdict
    config.py               # Settings + CLI parser
    llm_client.py           # scenario-generator client + offline stub
    personas.py             # three test-profile briefings + TestCase schema
    reporter.py             # JSON + Markdown report writers
    sdk_runner.py           # timeout-bounded SDK execution
tests/
    conftest.py
    fixtures/               # deterministic StubClient fixtures
    test_classifier.py
    test_personas.py
    test_pipeline.py
    test_smoke.py           # live-keys-required smoke test
.github/workflows/
    dataxid-test-pipeline.yml
reports/
    bug_reports.json        # live-run audit evidence (tracked)
    .gitkeep                # (markdown + PDF reports stay local)
pyproject.toml
requirements.txt
README.md
```

---

## Reviewing the audit trail

The single tracked report is [`reports/bug_reports.json`](reports/bug_reports.json). It contains every iteration of the live run, classified verdict, root-cause analysis, and a self-contained reproducer snippet per finding. A one-liner summary:

```bash
python -c "import json; d=json.load(open('reports/bug_reports.json')); print(d['summary'])"
# {'total_iterations': 15, 'pass': 0, 'true_bugs': 9, 'false_positives': 6, ...}
```

The human-readable summary (`sabis_submission_summary.md`) and any PDF exports stay local by design — they embed the full student block and detailed reflection intended for SABIS upload only.

## License

MIT. See [LICENSE](LICENSE) if present; otherwise this project is released under the MIT license by default for the purpose of the SWE422 submission.
