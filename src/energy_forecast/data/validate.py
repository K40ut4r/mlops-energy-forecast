"""Great Expectations suites for the three data contracts of the pipeline.

* ``raw``: the target rows read from the star schema (schema, keys, ranges).
* ``clean``: the regular 15-minute series used for modelling.
* ``features``: the supervised table of one horizon.

Every batch goes through a suite before the next stage reads it. A failed suite
raises :class:`DataValidationError`, which stops the DVC or Airflow run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import great_expectations as gx
import pandas as pd

from energy_forecast.config import CleanConfig, TargetConfig
from energy_forecast.data.load import RAW_COLUMNS

CLEAN_STATUSES = ["ok", "missing", "unreliable", "out_of_range", "fault"]


class DataValidationError(RuntimeError):
    """A batch broke its data contract."""


@dataclass
class ValidationSummary:
    """Result of one suite run, small enough to store as a DVC metric."""

    suite: str
    success: bool
    rows: int
    evaluated: int
    successful: int
    failed: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict."""
        return asdict(self)


def _run(df: pd.DataFrame, suite_name: str, expectations: list[Any]) -> ValidationSummary:
    """Validate a dataframe against a list of expectations in an ephemeral context."""
    ctx = gx.get_context(mode="ephemeral")
    batch_def = (
        ctx.data_sources.add_pandas(f"{suite_name}_src")
        .add_dataframe_asset(f"{suite_name}_asset")
        .add_batch_definition_whole_dataframe(f"{suite_name}_batch")
    )
    suite = ctx.suites.add(gx.ExpectationSuite(name=suite_name))
    for exp in expectations:
        suite.add_expectation(exp)
    result = batch_def.get_batch(batch_parameters={"dataframe": df}).validate(suite)
    failed = []
    for r in result.results:
        if not r.success:
            cfg = r.expectation_config
            col = cfg.kwargs.get("column", "") if cfg else ""
            failed.append(f"{cfg.type if cfg else '?'}({col})")
    return ValidationSummary(
        suite=suite_name,
        success=bool(result.success),
        rows=len(df),
        evaluated=len(result.results),
        successful=sum(bool(r.success) for r in result.results),
        failed=failed,
    )


def _check_grid(times: pd.Series, freq: str) -> dict[str, Any]:
    """Pandas-side checks GE has no built-in for: grid alignment and ordering."""
    t = pd.to_datetime(times)
    step = pd.Timedelta(freq)
    return {
        "aligned_to_grid": bool((t.dt.floor(freq) == t).all()),
        "monotonic": bool(t.is_monotonic_increasing),
        "max_gap_steps": int(t.diff().max() / step) if len(t) > 1 else 0,
    }


def _finish(
    summary: ValidationSummary, checks: dict[str, Any], raise_on_fail: bool
) -> ValidationSummary:
    summary.checks = checks
    for name in ("aligned_to_grid", "monotonic"):
        if checks.get(name) is False:
            summary.success = False
            summary.failed.append(name)
    if raise_on_fail and not summary.success:
        raise DataValidationError(f"{summary.suite} suite failed: {summary.failed}")
    return summary


def validate_raw(
    df: pd.DataFrame, target: TargetConfig, clean: CleanConfig, raise_on_fail: bool = True
) -> ValidationSummary:
    """Check the raw target rows before cleaning.

    Value ranges are checked with ``mostly`` here: the cleaning stage is what
    removes out-of-range windows, so a few are allowed through.

    Args:
        df: Output of :func:`energy_forecast.data.load.load_target_raw`.
        target: The expected asset.
        clean: Physical bounds.
        raise_on_fail: Raise :class:`DataValidationError` instead of returning a failure.

    Returns:
        The suite summary.
    """
    e = gx.expectations
    exps = [
        e.ExpectTableColumnsToMatchSet(column_set=RAW_COLUMNS, exact_match=True),
        e.ExpectTableRowCountToBeBetween(min_value=1),
        e.ExpectColumnValuesToBeInSet(column="asset_id", value_set=[target.asset_id]),
        e.ExpectColumnValuesToNotBeNull(column="time"),
        e.ExpectColumnValuesToBeUnique(column="time"),
        e.ExpectColumnValuesToNotBeNull(column="value_float"),
        e.ExpectColumnValuesToNotBeNull(column="observation_window_id"),
        e.ExpectColumnValuesToBeBetween(column="data_coverage_pct", min_value=0, max_value=100),
        e.ExpectColumnValuesToBeInSet(column="is_reliable_window", value_set=[0, 1]),
        e.ExpectColumnValuesToBeBetween(
            column="value_float", min_value=-clean.max_kwh, max_value=clean.max_kwh, mostly=0.999
        ),
    ]
    summary = _run(df, "raw", exps)
    return _finish(summary, _check_grid(df["time"], target.freq), raise_on_fail)


def validate_clean(
    df: pd.DataFrame,
    clean: CleanConfig,
    freq: str = "15min",
    min_usable: float = 0.9,
    raise_on_fail: bool = True,
) -> ValidationSummary:
    """Check the cleaned regular series.

    Args:
        df: Cleaned frame with a ``time`` column (index reset), ``kwh`` and ``status``.
        clean: Physical bounds; every non-null ``kwh`` must respect them.
        freq: Expected step.
        min_usable: Minimum share of windows with a usable value.
        raise_on_fail: Raise instead of returning a failure.

    Returns:
        The suite summary.
    """
    e = gx.expectations
    exps = [
        e.ExpectTableColumnsToMatchSet(column_set=["time", "kwh", "status"], exact_match=True),
        e.ExpectColumnValuesToNotBeNull(column="time"),
        e.ExpectColumnValuesToBeUnique(column="time"),
        e.ExpectColumnValuesToBeBetween(
            column="kwh", min_value=clean.min_kwh, max_value=clean.max_kwh
        ),
        e.ExpectColumnValuesToBeInSet(column="status", value_set=CLEAN_STATUSES),
        e.ExpectColumnValuesToNotBeNull(column="kwh", mostly=min_usable),
    ]
    summary = _run(df, "clean", exps)
    checks = _check_grid(df["time"], freq)
    if checks["max_gap_steps"] != 1 and len(df) > 1:
        checks["regular_grid"] = False
        summary.success = False
        summary.failed.append("regular_grid")
    return _finish(summary, checks, raise_on_fail)


def validate_features(
    df: pd.DataFrame, feature_cols: list[str], raise_on_fail: bool = True
) -> ValidationSummary:
    """Check a supervised feature table.

    Args:
        df: Feature table with ``time``, ``y`` and the feature columns.
        feature_cols: Columns the model will receive.
        raise_on_fail: Raise instead of returning a failure.

    Returns:
        The suite summary.
    """
    e = gx.expectations
    exps: list[Any] = [
        e.ExpectTableColumnsToMatchSet(column_set=["time", "y", *feature_cols], exact_match=True),
        e.ExpectColumnValuesToNotBeNull(column="y"),
        e.ExpectColumnValuesToBeUnique(column="time"),
        e.ExpectTableRowCountToBeBetween(min_value=100),
    ]
    exps += [e.ExpectColumnValuesToNotBeNull(column=c, mostly=0.9) for c in feature_cols]
    summary = _run(df, "features", exps)
    checks = {"monotonic": bool(pd.to_datetime(df["time"]).is_monotonic_increasing)}
    return _finish(summary, checks, raise_on_fail)
