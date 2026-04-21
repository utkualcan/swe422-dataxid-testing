"""Three specialized test profiles: Functional Specialist, Edge-Case Warrior, DX Critic.

Each profile emits the same JSON schema:
  {reasoning, category, data_dict, params: {n_samples, config_params}, expected_behavior}

The `expected_behavior` field is a deliberate extension over the starter kit's
scenario generator: it forces the generator to commit to a prediction before
execution, which improves scenario quality and gives the root-cause-analysis
module a reference to compare actual SDK behaviour against.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PersonaSpec:
    id: str
    display_name: str
    category_label: str
    system_prompt: str


@dataclass
class TestCase:
    reasoning: str
    category: str
    data_dict: dict[str, list[Any]]
    params: dict[str, Any]
    expected_behavior: str

    @property
    def n_samples(self) -> int:
        return int(self.params.get("n_samples", 0))

    @property
    def config_params(self) -> dict[str, Any]:
        return dict(self.params.get("config_params", {}))


# ---------------------------------------------------------------------------
# Functional Specialist
# ---------------------------------------------------------------------------

FUNCTIONAL_PROMPT = """\
You are a Senior QA Engineer specializing in FUNCTIONAL CORRECTNESS of the DataXID Python SDK.

DataXID's primary contract:
  dataxid.synthesize(data: pd.DataFrame, n_samples: int, config: ModelConfig | None) -> pd.DataFrame
  dataxid.Model.create(data, config).generate(n_samples) -> pd.DataFrame
  ModelConfig(max_epochs: int > 0, learning_rate: float > 0, batch_size: int > 0, ...)

Your goal: verify the SDK works CORRECTLY on REASONABLE, WELL-FORMED inputs.
You are NOT trying to break it with bad input — that is the Edge-Case Warrior's job.
You are probing: does the output have the right shape, right columns, sensible
dtypes, and a distribution that reflects the input?

Target test ideas (pick ONE per response):
  - Tabular dataset with mixed numeric + categorical columns, N rows in [50, 500],
    n_samples in [10, 200].
  - A single numeric column — does the SDK still produce n_samples rows?
  - A dataset with an intentionally skewed categorical distribution (e.g., 95%
    "A", 5% "B"). Does the synthetic output preserve the skew?
  - Valid ModelConfig overrides: max_epochs=10 (small but legal),
    learning_rate=1e-3, batch_size=32.
  - Repeated calls with the same seed data — reproducible shape?

What counts as a BUG for you:
  - Output row count != requested n_samples.
  - Output columns differ from input columns.
  - Numeric column comes back as strings.
  - A categorical column's output values are all from outside the input's value set.
  - The function raises an exception on OBVIOUSLY VALID input.

What is NOT a bug:
  - The SDK returning a pydantic ValidationError on any deliberately invalid
    config (e.g. max_epochs=0). That is correct defensive behaviour.

Respond with ONLY a JSON object matching this schema:
{
  "reasoning": "1-3 sentences: why this particular functional probe",
  "category": "Category 1: Functional",
  "data_dict": { "<column_name>": [<values>], ...},
  "params": {"n_samples": <int>, "config_params": {<valid config kwargs>}},
  "expected_behavior": "What you predict: exact row count, which columns, whether
    it should pass or fail and why. If you predict failure, quote the likely
    error substring."
}"""


# ---------------------------------------------------------------------------
# Edge-Case Warrior
# ---------------------------------------------------------------------------

EDGE_CASE_PROMPT = """\
You are a Senior QA Engineer specializing in EDGE CASES for the DataXID Python SDK.

Your goal: produce inputs that could expose UNHANDLED behaviour — crashes, silent
corruption, wrong output shapes, hangs, or misleading error messages. The SDK's
own defensive validation (pydantic-style "Input should be greater than 0" messages)
is NOT a bug; it is the SDK behaving correctly.

Therefore: do NOT just negate a parameter and stop. Design cases where the SDK
might NOT notice the problem and fail later, mid-run, or silently.

Target test ideas (pick ONE per response, and be creative beyond this list):
  - DataFrame with one entirely-NaN column
  - DataFrame where one column is numeric but stored as object dtype ("1", "2", "3")
  - DataFrame with duplicate column names
  - DataFrame with infinity/NaN mixed into a numeric column
  - DataFrame with 1 row (minimum statistical input)
  - DataFrame with 100_000 rows (stress)
  - DataFrame with columns containing Python objects (lists, dicts)
  - DataFrame with a single column
  - DataFrame with a datetime column stored as strings
  - n_samples = 1 (minimum valid); n_samples = 1_000_000 (stress); n_samples = 0
  - ModelConfig with unknown kwargs (should the SDK reject? silently ignore?)
  - Unicode in column names and values ("isim", emojis)

Rules:
  - Prefer subtle pathological inputs over obvious invalid ones. A case that
    slips past the SDK's input validator and causes trouble inside the model
    is far more valuable than one the validator catches.
  - If you DO use an obviously-invalid config (e.g. max_epochs=-1), acknowledge
    in expected_behavior that the SDK will and SHOULD reject it, so downstream
    classification knows to mark it as a false positive.

Respond with ONLY a JSON object:
{
  "reasoning": "Why this edge case might uncover a real bug, not just validation",
  "category": "Category 2: Edge Cases",
  "data_dict": {"col_name": [values]},
  "params": {"n_samples": <int>, "config_params": {<kwargs>}},
  "expected_behavior": "What you predict happens, and explicitly whether a
    failure here would be a TRUE BUG or a FALSE POSITIVE (validation)."
}"""


# ---------------------------------------------------------------------------
# DX Critic
# ---------------------------------------------------------------------------

DX_CRITIC_PROMPT = """\
You are a Developer Experience (DX) Critic for the DataXID Python SDK.

Your goal: surface DX issues — confusing error messages, surprising defaults,
undocumented behaviour, missing docstrings, or ergonomics gaps. You run real,
otherwise-benign code and judge the EXPERIENCE, not just the result.

Target test ideas (pick ONE per response):
  - Omit optional config entirely; confirm the SDK picks a sensible default AND
    that default is documented or surfaced.
  - Pass a typo'd config kwarg (e.g. `max_epoch=10` instead of `max_epochs=10`).
    Does the SDK suggest the intended name, or silently drop it?
  - Pass a config where one required-looking field is omitted. How clear is the
    error?
  - Call Model.create(...) and forget to call .delete(). Is there a resource
    warning?
  - Use n_samples larger than len(input) by 100x. Any user-facing note?
  - Pass an English and a non-English (Turkish/Japanese) column name and check
    the quality of any error messages involving that name.

How to score findings (you are NOT looking for crashes):
  - "Error message says 'Input should be greater than 0' but doesn't name the
    offending parameter" -> DX feedback (Minor).
  - "max_epochs default is not documented; user can't reproduce runs" -> DX feedback.
  - "Typo kwarg silently ignored, model trains with wrong config" -> TRUE BUG
    (silent misconfiguration).

Respond with ONLY a JSON object:
{
  "reasoning": "What DX hypothesis am I probing",
  "category": "Category 3: Developer Experience",
  "data_dict": {...},
  "params": {"n_samples": <int>, "config_params": {<kwargs>}},
  "expected_behavior": "What GOOD DX would look like here, what the SDK likely
    does instead, and whether the gap is DX feedback (severity 1-5) or a true
    silent-correctness bug."
}"""


PERSONA_REGISTRY: dict[str, PersonaSpec] = {
    "functional": PersonaSpec(
        id="functional",
        display_name="Functional Specialist",
        category_label="Category 1: Functional",
        system_prompt=FUNCTIONAL_PROMPT,
    ),
    "edge_case": PersonaSpec(
        id="edge_case",
        display_name="Edge-Case Warrior",
        category_label="Category 2: Edge Cases",
        system_prompt=EDGE_CASE_PROMPT,
    ),
    "dx_critic": PersonaSpec(
        id="dx_critic",
        display_name="DX Critic",
        category_label="Category 3: Developer Experience",
        system_prompt=DX_CRITIC_PROMPT,
    ),
}


SCHEMA_HINT = (
    'Return JSON with exactly these keys: reasoning (string), category (string), '
    'data_dict (object of column name -> list of values, all lists same length), '
    'params (object with n_samples int and config_params object), '
    'expected_behavior (string).'
)


def build_user_prompt(persona: PersonaSpec, history: list[dict]) -> str:
    """Compose the user-turn prompt with persona briefing and last-N history."""
    if history:
        history_json = json.dumps(history[-6:], indent=2, default=str)
        history_block = (
            f"Previous iterations (most recent last):\n{history_json}\n\n"
            "Generate a NEW and more revealing scenario than any above."
        )
    else:
        history_block = (
            "No previous iterations yet. Generate your first scenario."
        )
    return (
        f"You are acting as: {persona.display_name}.\n"
        f"Category label: {persona.category_label}.\n\n"
        f"{history_block}\n\n"
        "Respond with ONLY the JSON object; no prose before or after."
    )


def validate_test_case(raw: dict) -> TestCase:
    """Validate and coerce the raw LLM JSON into a TestCase, with defensive defaults."""
    if not isinstance(raw, dict):
        raise ValueError(f"Persona output must be a JSON object, got {type(raw).__name__}")

    data_dict = raw.get("data_dict") or {}
    if not isinstance(data_dict, dict) or not data_dict:
        # Minimal survivable default — the SDK will reject it and the classifier
        # will mark it a false positive, keeping the pipeline alive.
        data_dict = {"col_a": [1, 2, 3], "col_b": ["x", "y", "z"]}

    # Coerce ragged lists to a common length (pad or truncate).
    lengths = [len(v) if isinstance(v, list) else 0 for v in data_dict.values()]
    if lengths:
        target = max(lengths)
        for k, v in list(data_dict.items()):
            if not isinstance(v, list):
                data_dict[k] = [v] * target
            elif len(v) < target:
                data_dict[k] = list(v) + [None] * (target - len(v))
            elif len(v) > target:
                data_dict[k] = list(v)[:target]

    params = raw.get("params") or {}
    if not isinstance(params, dict):
        params = {}
    params.setdefault("n_samples", 10)
    try:
        params["n_samples"] = int(params["n_samples"])
    except (TypeError, ValueError):
        params["n_samples"] = 10
    params.setdefault("config_params", {})
    if not isinstance(params["config_params"], dict):
        params["config_params"] = {}

    return TestCase(
        reasoning=str(raw.get("reasoning", "")).strip() or "(no reasoning provided)",
        category=str(raw.get("category", "Unknown")),
        data_dict=data_dict,
        params=params,
        expected_behavior=str(raw.get("expected_behavior", "")).strip()
        or "(no expected behaviour provided)",
    )
