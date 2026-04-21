"""Configuration: CLI parsing, env loading, Settings dataclass."""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


ALL_PERSONAS = ("functional", "edge_case", "dx_critic")
DEFAULT_MODEL = "llama-3.3-70b-versatile"


@dataclass(frozen=True)
class Settings:
    dataxid_api_key: str | None
    groq_api_key: str | None
    llm_model: str
    iterations_per_persona: int
    personas: tuple[str, ...]
    dry_run: bool
    seed_dataset: Literal["adult", "titanic", "synthetic"]
    reports_dir: Path

    @property
    def has_live_keys(self) -> bool:
        return bool(self.dataxid_api_key and self.groq_api_key)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.agentic_tester",
        description="Automated test runner for the DataXID Python SDK.",
    )
    p.add_argument("--iterations", type=int, default=5,
                   help="Test iterations per persona (default: 5).")
    p.add_argument("--personas", default="all",
                   help="Comma-separated subset of {functional,edge_case,dx_critic} or 'all'.")
    p.add_argument("--dry-run", action="store_true",
                   help="Use StubClient and stub SDK; no network calls.")
    p.add_argument("--seed-dataset", choices=["adult", "titanic", "synthetic"],
                   default="adult", help="Seed dataset (default: adult).")
    p.add_argument("--reports-dir", type=Path,
                   default=Path("reports"), help="Where to write report artifacts.")
    p.add_argument("--llm-model", default=DEFAULT_MODEL,
                   help=f"Groq model name (default: {DEFAULT_MODEL}).")
    return p


def _parse_personas(raw: str) -> tuple[str, ...]:
    if raw.strip().lower() == "all":
        return ALL_PERSONAS
    items = tuple(s.strip() for s in raw.split(",") if s.strip())
    bad = [i for i in items if i not in ALL_PERSONAS]
    if bad:
        raise SystemExit(f"Unknown persona(s): {bad}. Valid: {ALL_PERSONAS}")
    return items


def load_settings(argv: list[str] | None = None) -> Settings:
    args = build_arg_parser().parse_args(argv)
    personas = _parse_personas(args.personas)
    if args.iterations < 1:
        raise SystemExit("--iterations must be >= 1")

    settings = Settings(
        dataxid_api_key=os.getenv("DATAXID_API_KEY"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        llm_model=args.llm_model,
        iterations_per_persona=args.iterations,
        personas=personas,
        dry_run=args.dry_run,
        seed_dataset=args.seed_dataset,
        reports_dir=args.reports_dir,
    )
    if not settings.dry_run and not settings.has_live_keys:
        missing = [k for k, v in (("DATAXID_API_KEY", settings.dataxid_api_key),
                                    ("GROQ_API_KEY", settings.groq_api_key)) if not v]
        print(f"[config] Missing env vars for live run: {missing}. "
              f"Re-run with --dry-run or export the keys.", file=sys.stderr)
        raise SystemExit(2)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    return settings
