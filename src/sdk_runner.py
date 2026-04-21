"""Executes DataXID SDK calls with timeout protection and output validation."""
from __future__ import annotations

import sys
import time
import traceback as tb_module
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.personas import TestCase

DEFAULT_TIMEOUT_S = 90

# Safety caps injected into every ModelConfig so that the real DataXID SDK
# cannot hang the pipeline for hours. The real ModelConfig defaults are
# max_epochs=100, timeout=14400s (4h), time_limit_seconds=0 (no limit) — far
# too long for an autonomous test harness.
CONFIG_SAFETY_CAPS = {
    "max_epochs": 5,           # cap training duration
    "time_limit_seconds": 45,  # wall-clock cap on a single training run
    "timeout": 90,             # HTTP/operation timeout
    "early_stop_patience": 2,  # stop early if no improvement
}


def _log(msg: str) -> None:
    print(f"[sdk_runner] {msg}", file=sys.stderr, flush=True)


@dataclass
class SDKOutcome:
    ok: bool
    sdk_function_called: str
    input_shape: tuple[int, int]
    output_shape: tuple[int, int] | None
    duration_s: float
    exception_type: str | None
    exception_message: str | None
    traceback_str: str | None
    output_issues: list[str] = field(default_factory=list)
    result_df: pd.DataFrame | None = None


# --------------------------------------------------------------------------
# Stub SDK — used in --dry-run and CI unit tests so the pipeline is runnable
# without the real dataxid package or real API keys.
# --------------------------------------------------------------------------

class _StubModelConfig:
    def __init__(self, **kwargs: Any) -> None:
        invalid = {k: v for k, v in kwargs.items()
                   if k in ("max_epochs", "batch_size") and isinstance(v, (int, float)) and v <= 0}
        if invalid:
            raise ValueError(f"Input should be greater than 0 — offending: {list(invalid)}")
        self.__dict__.update(kwargs)


def _stub_synthesize(data: pd.DataFrame, n_samples: int,
                      config: _StubModelConfig | None = None) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if data.empty:
        raise ValueError("DataFrame is empty; at least 1 row required")
    if n_samples is None or n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    rng = np.random.default_rng(0)
    out = {}
    for col in data.columns:
        series = data[col]
        if pd.api.types.is_numeric_dtype(series):
            lo = float(series.min(skipna=True) or 0)
            hi = float(series.max(skipna=True) or 1)
            hi = hi if hi > lo else lo + 1
            out[col] = rng.uniform(lo, hi, n_samples).round(2)
        else:
            choices = series.dropna().astype(str).unique().tolist() or ["A"]
            out[col] = rng.choice(choices, n_samples).tolist()
    return pd.DataFrame(out)


class _StubModel:
    def __init__(self, data: pd.DataFrame, config: _StubModelConfig | None) -> None:
        self._data = data
        self._config = config
        self._deleted = False

    def generate(self, n_samples: int) -> pd.DataFrame:
        if self._deleted:
            raise RuntimeError("Model has been deleted")
        return _stub_synthesize(self._data, n_samples, self._config)

    def delete(self) -> None:
        self._deleted = True


class _StubDataXID:
    """Namespace matching the real dataxid module surface."""
    ModelConfig = _StubModelConfig

    class Model:
        @staticmethod
        def create(data: pd.DataFrame, config: _StubModelConfig | None = None) -> _StubModel:
            if not isinstance(data, pd.DataFrame) or data.empty:
                raise ValueError("DataFrame is empty; at least 1 row required")
            return _StubModel(data, config)

    @staticmethod
    def synthesize(data: pd.DataFrame, n_samples: int,
                    config: _StubModelConfig | None = None) -> pd.DataFrame:
        return _stub_synthesize(data, n_samples, config)


def _resolve_sdk(stub: bool):
    if stub:
        return _StubDataXID
    import dataxid  # noqa: F401
    return dataxid


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------

def _build_dataframe(data_dict: dict[str, list]) -> pd.DataFrame:
    return pd.DataFrame(data_dict)


def _call_synthesize(sdk, df: pd.DataFrame, n_samples: int, config):
    return sdk.synthesize(data=df, n_samples=n_samples, config=config)


def _call_model_lifecycle(sdk, df: pd.DataFrame, n_samples: int, config):
    model = sdk.Model.create(data=df, config=config)
    try:
        out = model.generate(n_samples=n_samples)
    finally:
        try:
            model.delete()
        except Exception:  # noqa: BLE001 — cleanup best-effort
            pass
    return out


def _apply_safety_caps(config_params: dict[str, Any], stub: bool) -> dict[str, Any]:
    """Force short training bounds so the pipeline cannot hang for hours.

    Injects safety caps only for keys that are not explicitly set (or that are
    set to a *larger* value than the cap). In --stub mode we don't touch the
    dict — the stub ModelConfig accepts any kwargs.
    """
    if stub:
        return dict(config_params)
    out = dict(config_params)
    for key, cap in CONFIG_SAFETY_CAPS.items():
        existing = out.get(key)
        if existing is None:
            out[key] = cap
        elif isinstance(existing, (int, float)) and existing > cap:
            out[key] = cap
    return out


def execute_test_case(tc: TestCase, *, stub: bool = False,
                       iteration_index: int = 0,
                       timeout_s: int = DEFAULT_TIMEOUT_S) -> SDKOutcome:
    """Run the SDK against a TestCase, capturing an SDKOutcome envelope.

    Alternates between `dataxid.synthesize()` and the Model.create/generate/delete
    lifecycle across iterations so both API surfaces are exercised.

    IMPORTANT: `ThreadPoolExecutor` is managed manually (not via `with`) because
    the default shutdown waits for in-flight workers. If `dataxid.synthesize`
    hangs for up to 4 hours (its default HTTP timeout) a `with` block would
    keep the pipeline blocked even after `future.result(timeout=...)` fires.
    We shutdown with `wait=False, cancel_futures=True` and let the leaked
    worker thread die at process exit.
    """
    sdk = _resolve_sdk(stub)
    use_synthesize = iteration_index % 2 == 0
    sdk_fn_label = "dataxid.synthesize" if use_synthesize else "dataxid.Model.create+generate"

    start = time.monotonic()
    try:
        df = _build_dataframe(tc.data_dict)
    except Exception as e:
        return SDKOutcome(
            ok=False,
            sdk_function_called="pd.DataFrame(data_dict)",
            input_shape=(0, len(tc.data_dict)),
            output_shape=None,
            duration_s=time.monotonic() - start,
            exception_type=type(e).__name__,
            exception_message=str(e),
            traceback_str=_short_traceback(e),
        )

    input_shape = df.shape
    _log(f"preparing {sdk_fn_label} input_shape={input_shape} n_samples={tc.n_samples}")

    config = None
    try:
        capped = _apply_safety_caps(tc.config_params, stub=stub)
        if capped:
            _log(f"ModelConfig kwargs (capped): {capped}")
            config = sdk.ModelConfig(**capped)
        elif not stub:
            # Always force a config with caps so defaults don't run wild.
            _log(f"ModelConfig kwargs (defaults+caps): {CONFIG_SAFETY_CAPS}")
            config = sdk.ModelConfig(**CONFIG_SAFETY_CAPS)
    except Exception as e:
        _log(f"ModelConfig construction failed: {type(e).__name__}: {e}")
        return SDKOutcome(
            ok=False,
            sdk_function_called="dataxid.ModelConfig",
            input_shape=input_shape,
            output_shape=None,
            duration_s=time.monotonic() - start,
            exception_type=type(e).__name__,
            exception_message=str(e),
            traceback_str=_short_traceback(e),
        )

    caller = _call_synthesize if use_synthesize else _call_model_lifecycle
    _log(f"invoking {sdk_fn_label} (timeout={timeout_s}s)")
    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdk-worker")
    future = ex.submit(caller, sdk, df, tc.n_samples, config)
    try:
        result = future.result(timeout=timeout_s)
    except FuturesTimeout as e:
        _log(f"SDK call timed out after {timeout_s}s — abandoning worker thread")
        ex.shutdown(wait=False, cancel_futures=True)
        return SDKOutcome(
            ok=False,
            sdk_function_called=sdk_fn_label,
            input_shape=input_shape,
            output_shape=None,
            duration_s=time.monotonic() - start,
            exception_type="TimeoutError",
            exception_message=f"SDK call did not return within {timeout_s}s",
            traceback_str=_short_traceback(e),
        )
    except BaseException as e:
        _log(f"SDK raised {type(e).__name__}: {str(e)[:200]}")
        ex.shutdown(wait=False, cancel_futures=True)
        return SDKOutcome(
            ok=False,
            sdk_function_called=sdk_fn_label,
            input_shape=input_shape,
            output_shape=None,
            duration_s=time.monotonic() - start,
            exception_type=type(e).__name__,
            exception_message=str(e),
            traceback_str=_short_traceback(e),
        )
    else:
        ex.shutdown(wait=False, cancel_futures=True)

    duration = time.monotonic() - start
    output_shape = None
    issues: list[str] = []
    if isinstance(result, pd.DataFrame):
        output_shape = result.shape
        issues = validate_synthetic_output(df, result, tc.n_samples)
    else:
        issues = [f"SDK returned non-DataFrame type: {type(result).__name__}"]

    return SDKOutcome(
        ok=not issues,
        sdk_function_called=sdk_fn_label,
        input_shape=input_shape,
        output_shape=output_shape,
        duration_s=duration,
        exception_type=None,
        exception_message=None,
        traceback_str=None,
        output_issues=issues,
        result_df=result if isinstance(result, pd.DataFrame) else None,
    )


def validate_synthetic_output(input_df: pd.DataFrame, output_df: pd.DataFrame,
                               expected_rows: int) -> list[str]:
    """Detect silent corruption: wrong row count, missing columns, etc."""
    issues: list[str] = []
    if output_df is None:
        return ["output was None"]
    if len(output_df) != expected_rows:
        issues.append(
            f"row count mismatch: expected {expected_rows}, got {len(output_df)}"
        )
    missing = set(input_df.columns) - set(output_df.columns)
    if missing:
        issues.append(f"missing output columns: {sorted(missing)}")
    extra = set(output_df.columns) - set(input_df.columns)
    if extra:
        issues.append(f"unexpected extra columns: {sorted(extra)}")
    for col in set(input_df.columns) & set(output_df.columns):
        if pd.api.types.is_numeric_dtype(input_df[col]) and not pd.api.types.is_numeric_dtype(
            output_df[col]
        ):
            issues.append(f"column '{col}' expected numeric, got {output_df[col].dtype}")
    return issues


def _short_traceback(e: BaseException, max_lines: int = 80) -> str:
    tb = "".join(tb_module.format_exception(type(e), e, e.__traceback__))
    lines = tb.splitlines()
    if len(lines) <= max_lines:
        return tb
    head = lines[: max_lines // 2]
    tail = lines[-max_lines // 2:]
    return "\n".join([*head, f"... ({len(lines) - max_lines} lines truncated) ...", *tail])
