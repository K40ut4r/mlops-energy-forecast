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


def wape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Weighted absolute percentage error: total absolute error over total load, in percent.

    Unlike MAPE it does not explode on near-zero windows, and it reads directly as
    "the forecast misses x% of the energy".
    """
    yt, yp = _arrays(y_true, y_pred)
    total = float(np.sum(np.abs(yt)))
    return float(100 * np.sum(np.abs(yt - yp)) / total) if total > 0 else 0.0


def naive_scale(y: ArrayLike, lag_h: ArrayLike) -> float:
    """MASE denominator: MAE of the naive forecast ``y[t - h]`` on the data a model was fit on.

    Args:
        y: Training targets.
        lag_h: The same rows' value ``h`` steps earlier (the ``lag_h`` feature).

    Returns:
        Mean absolute naive error over the rows where both values exist.
    """
    yt, yl = np.asarray(y, dtype=float), np.asarray(lag_h, dtype=float)
    ok = ~(np.isnan(yt) | np.isnan(yl))
    if not ok.any():
        raise ValueError("no rows to compute the naive scale")
    return float(np.mean(np.abs(yt[ok] - yl[ok])))


def mase(y_true: ArrayLike, y_pred: ArrayLike, scale: float) -> float:
    """Mean absolute scaled error: MAE divided by the in-sample naive MAE at the same horizon.

    Below 1, the model beats "same value h steps ago" as measured on its own training data.
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    return mae(y_true, y_pred) / scale


def regression_report(
    y_true: ArrayLike, y_pred: ArrayLike, scale: float | None = None
) -> dict[str, float]:
    """All accuracy metrics at once, rounded for reports.

    Args:
        y_true: Observed values.
        y_pred: Forecasts.
        scale: MASE denominator from :func:`naive_scale`; MASE is left out without it.

    Returns:
        ``mae``, ``rmse``, ``smape``, ``wape``, ``r2`` and, with ``scale``, ``mase``.
    """
    out = {
        "mae": round(mae(y_true, y_pred), 4),
        "rmse": round(rmse(y_true, y_pred), 4),
        "smape": round(smape(y_true, y_pred), 4),
        "wape": round(wape(y_true, y_pred), 4),
        "r2": round(r2(y_true, y_pred), 4),
    }
    if scale is not None:
        out["mase"] = round(mase(y_true, y_pred, scale), 4)
    return out
