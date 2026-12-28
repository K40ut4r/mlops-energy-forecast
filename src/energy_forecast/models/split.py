"""Chronological train / validation / test split.

Time series are never shuffled: a random split would put tomorrow's load in the
training set and make every metric optimistic. Stratification does not apply
to a regression target either; what must hold is that all training windows come
before all validation windows, which come before all test windows.
"""

from __future__ import annotations

from typing import NamedTuple

import pandas as pd


class Split(NamedTuple):
    """The three chronological parts of a supervised table."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_split(df: pd.DataFrame, train_end: pd.Timestamp, val_end: pd.Timestamp) -> Split:
    """Split on fixed dates.

    Args:
        df: Table with a ``time`` column.
        train_end: Last window (inclusive) of the training set.
        val_end: Last window (inclusive) of the validation set.

    Returns:
        The three parts, each sorted by time.

    Raises:
        ValueError: The dates are out of order or a part would be empty.
    """
    if train_end >= val_end:
        raise ValueError("train_end must be before val_end")
    df = df.sort_values("time")
    t = pd.to_datetime(df["time"])
    parts = Split(df[t <= train_end], df[(t > train_end) & (t <= val_end)], df[t > val_end])
    for name, part in zip(Split._fields, parts):
        if part.empty:
            raise ValueError(f"{name} set is empty for these split dates")
    assert parts.train["time"].max() < parts.val["time"].min() < parts.test["time"].min()
    return parts


def walk_forward_folds(
    df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, n_folds: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Expanding-window backtest folds over ``(start, end]``.

    The validation period is cut into ``n_folds`` consecutive blocks. Fold ``k`` is
    trained on every window before block ``k`` and scored on block ``k``, so each
    model is always judged on data that comes after everything it has seen, and
    across several regimes instead of a single month.

    Args:
        df: Development table (train + validation) with a ``time`` column.
        start: Last window of the initial training period.
        end: Last window of the validation period.
        n_folds: Number of blocks.

    Returns:
        ``(train, validation)`` pairs in chronological order.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be at least 1")
    t = pd.to_datetime(df["time"])
    edges = pd.date_range(start, end, periods=n_folds + 1)
    folds = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        tr, va = df[t <= lo], df[(t > lo) & (t <= hi)]
        if tr.empty or va.empty:
            raise ValueError(f"empty fold between {lo} and {hi}")
        folds.append((tr, va))
    return folds
