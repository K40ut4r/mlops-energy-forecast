"""Turn raw target rows into a regular 15-minute series that is safe to model.

Rules, applied in this order (the first that matches sets the window status):

1. ``missing``: no row for the window. The value stays empty; nothing is interpolated,
   because an invented value would leak into lags and metrics.
2. ``fault``: the window falls inside a documented instrumentation fault of the asset.
3. ``unreliable``: ``is_reliable_window`` is 0 (less than 80 % reliable seconds).
4. ``out_of_range``: the value is outside the physical bounds of ``params.yaml``.
5. ``ok``: usable.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from energy_forecast.config import CleanConfig


def fault_mask(times: pd.DatetimeIndex, events: pd.DataFrame) -> pd.Series:
    """Flag the windows that overlap a documented fault.

    Args:
        times: Window start times.
        events: Rows of ``fact_data_quality_event`` for the asset.

    Returns:
        Boolean series aligned on ``times``.
    """
    mask = pd.Series(False, index=times)
    for _, ev in events.iterrows():
        start, end = pd.Timestamp(ev["issue_start"]), pd.Timestamp(ev["issue_end"])
        mask |= (times >= start) & (times <= end)
    return mask


def clean_series(
    raw: pd.DataFrame, events: pd.DataFrame, cfg: CleanConfig, freq: str = "15min"
) -> pd.DataFrame:
    """Build the cleaned regular series.

    Args:
        raw: Raw target rows (``time``, ``value_float``, ``is_reliable_window``).
        events: Documented faults of the target asset.
        cfg: Bounds and reliability rule.
        freq: Grid step.

    Returns:
        Frame indexed by ``time`` on a complete grid from the first to the last
        window, with ``kwh`` (empty when unusable) and ``status``.
    """
    if raw.empty:
        raise ValueError("no raw rows for the target series")
    s = raw.set_index("time").sort_index()
    grid = pd.date_range(s.index.min(), s.index.max(), freq=freq, name="time")
    s = s.reindex(grid)

    status = pd.Series("ok", index=grid, dtype="object")
    value = s["value_float"].astype(float)
    out_of_range = (value < cfg.min_kwh) | (value > cfg.max_kwh)
    unreliable = (
        s["is_reliable_window"].fillna(1).astype(int) == 0
        if cfg.require_reliable_window
        else pd.Series(False, index=grid)
    )
    faulty = fault_mask(grid, events)
    missing = value.isna()

    # lowest priority first, so the most important reason wins
    status[out_of_range] = "out_of_range"
    status[unreliable] = "unreliable"
    status[faulty] = "fault"
    status[missing] = "missing"

    kwh = value.where(status == "ok")
    return pd.DataFrame({"kwh": kwh, "status": status}, index=grid)


def clean_report(clean: pd.DataFrame) -> dict[str, Any]:
    """Summarise a cleaned series for the data card and DVC metrics.

    Args:
        clean: Output of :func:`clean_series`.

    Returns:
        Counts per status, span and the largest gap.
    """
    counts = clean["status"].value_counts().to_dict()
    usable = clean["kwh"].notna()
    run_id = (usable != usable.shift()).cumsum()
    gaps = (~usable).groupby(run_id).sum()
    return {
        "start": clean.index.min(),
        "end": clean.index.max(),
        "windows": int(len(clean)),
        "usable": int(usable.sum()),
        "usable_pct": round(100 * float(usable.mean()), 3),
        "status_counts": {k: int(v) for k, v in counts.items()},
        "largest_gap_windows": int(gaps.max()) if len(gaps) else 0,
        "total_kwh": round(float(clean["kwh"].sum()), 1),
    }
