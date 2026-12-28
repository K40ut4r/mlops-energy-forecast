"""Forecast accuracy metrics. All errors are in kWh per 15-minute window."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _arrays(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    yt, yp = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch {yt.shape} vs {yp.shape}")
    if yt.size == 0:
        raise ValueError("empty arrays")
    return yt, yp


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error."""
    yt, yp = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error; punishes large misses such as a missed peak."""
    yt, yp = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def smape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Symmetric MAPE in percent, defined as 0 where both values are 0.

    Plain MAPE explodes on near-zero windows (night, shutdown); sMAPE stays bounded
    between 0 and 200.
    """
    yt, yp = _arrays(y_true, y_pred)
    denom = np.abs(yt) + np.abs(yp)
    ratio = np.divide(2 * np.abs(yt - yp), denom, out=np.zeros_like(denom), where=denom > 0)
    return float(100 * np.mean(ratio))


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination."""
    yt, yp = _arrays(y_true, y_pred)
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return float(1 - np.sum((yt - yp) ** 2) / ss_tot) if ss_tot > 0 else 0.0


def regression_report(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """All accuracy metrics at once, rounded for reports."""
    return {
        "mae": round(mae(y_true, y_pred), 4),
        "rmse": round(rmse(y_true, y_pred), 4),
        "smape": round(smape(y_true, y_pred), 4),
        "r2": round(r2(y_true, y_pred), 4),
    }
