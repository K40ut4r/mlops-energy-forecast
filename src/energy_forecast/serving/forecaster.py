"""Turn production models and a history into a forecast curve.

Forecast origin. Every curve has one origin: the last known window ``T``. A model
trained for horizon ``h`` uses, for target ``T + k``, only windows at ``T + k - h``
or earlier, so with ``k <= h`` it never reads anything after ``T``. But the newest
input of the 24-hour model is 24 hours before its target: for the first windows of
the curve it would ignore almost a day of data that is already known at ``T``.

:func:`forecast_curve` therefore routes each lead time ``k`` to the model with the
smallest horizon that still covers it (``h1`` for the first hour, ``d1`` for the
rest), every model called with the same history and the same origin.
``tests/test_serving.py`` checks this on a hand-built series.

Hybrid inference: the model is loaded from the MLflow registry (``@production``)
when a tracking server is reachable, otherwise from the DVC-tracked export in
``models/<horizon>/`` (``dvc pull`` / ``dvc checkout``). Both hold the same model
version, and the metadata says which one is served.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from energy_forecast.config import Params
from energy_forecast.features.build import build_features, warmup_steps
from energy_forecast.models import registry
from energy_forecast.utils import get_logger

log = get_logger(__name__)
Source = Literal["auto", "registry", "local"]
STEP = pd.Timedelta("15min")


class HistoryError(ValueError):
    """The history is too short or not on the 15-minute grid."""


@dataclass
class Forecaster:
    """A production model of one horizon, ready to forecast."""

    model: Any
    horizon: str
    steps: int
    params: Params
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def min_history(self) -> int:
        """Windows of history needed before the first forecast window."""
        return warmup_steps(self.steps, self.params.features)

    def forecast(self, series: pd.Series, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
        """Forecast every window from ``as_of`` + 15 min to ``as_of`` + horizon.

        Args:
            series: History of kWh per window, indexed by window start (gaps allowed).
            as_of: Last window considered known. Defaults to the last window of ``series``.

        Returns:
            Frame with ``time``, ``kwh`` and ``kw_avg`` (average power over the window).

        Raises:
            HistoryError: Not enough history, or timestamps off the grid.
        """
        s = series.sort_index().astype(float)
        if as_of is not None:
            s = s[s.index <= pd.Timestamp(as_of)]
        if s.empty:
            raise HistoryError("no history before as_of")
        idx = pd.DatetimeIndex(s.index)
        if not (idx.floor("15min") == idx).all():
            raise HistoryError("timestamps must be aligned to 15-minute windows")
        s = s.reindex(pd.date_range(idx.min(), idx.max(), freq="15min"))
        if len(s) < self.min_history:
            raise HistoryError(f"need at least {self.min_history} windows of history, got {len(s)}")
        last = s.index.max()
        targets = pd.date_range(last + STEP, periods=self.steps, freq="15min")
        X = build_features(s, self.steps, self.params.features, target_times=targets)
        kwh = np.clip(self.model.predict(X), 0, None).round(3)
        return pd.DataFrame({"time": targets, "kwh": kwh, "kw_avg": (kwh * 4).round(2)})


def forecast_curve(
    forecasters: dict[str, Forecaster],
    horizon: str,
    series: pd.Series,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Forecast curve of one horizon, each lead time from the best-suited model.

    Args:
        forecasters: Loaded models by horizon name.
        horizon: Requested horizon; it fixes the length of the curve.
        series: History (see :meth:`Forecaster.forecast`).
        as_of: Forecast origin; defaults to the last window of ``series``.

    Returns:
        ``time``, ``lead`` (steps after the origin), ``kwh``, ``kw_avg`` and ``model``
        (horizon name of the model that produced the window).

    Raises:
        KeyError: ``horizon`` is not loaded.
        HistoryError: Not enough history for one of the models.
    """
    steps = forecasters[horizon].steps
    usable = sorted(
        (fc for fc in forecasters.values() if fc.steps <= steps), key=lambda fc: fc.steps
    )
    parts, done, origin = [], 0, None
    for fc in usable:
        if fc.steps <= done:
            continue
        out = fc.forecast(series, as_of=as_of)
        first = out["time"].iloc[0] - STEP
        if origin is None:
            origin = first
        if first != origin:  # pragma: no cover - forecast() derives both from the same history
            raise AssertionError(f"{fc.horizon} forecast from {first}, expected origin {origin}")
        out.insert(1, "lead", np.arange(1, fc.steps + 1))
        out["model"] = fc.horizon
        parts.append(out[out["lead"] > done])
        done = fc.steps
    return pd.concat(parts, ignore_index=True)


def load_forecaster(p: Params, horizon: str, source: Source = "auto") -> Forecaster:
    """Load the production model of one horizon.

    Args:
        p: Parameters.
        horizon: Horizon name from ``params.yaml``.
        source: ``registry``, ``local`` or ``auto`` (registry first, local on failure).

    Returns:
        A ready :class:`Forecaster`; ``meta["source"]`` says where it came from.
    """
    if horizon not in p.horizons:
        raise KeyError(f"unknown horizon {horizon!r}; expected one of {list(p.horizons)}")
    steps = p.horizons[horizon]
    if source in ("auto", "registry"):
        try:
            registry.setup_mlflow(p)
            name = registry.model_name(p, horizon)
            mv = registry.version_by_alias(name, registry.PRODUCTION)
            if mv is None:
                raise LookupError(f"{name} has no production alias")
            model = registry.load_version(name, mv.version)
            meta: dict[str, Any] = {**(mv.tags or {}), "registered_model": name}
            meta["version"] = mv.version
            meta.update({"source": "registry", "horizon": horizon, "steps": steps})
            return Forecaster(model, horizon, steps, p, meta)
        except Exception as exc:
            if source == "registry":
                raise
            log.info("registry unavailable for %s (%s); using local export", horizon, exc)
    model, meta = registry.load_local(p.model_dir(horizon))
    meta["source"] = "local"
    return Forecaster(model, horizon, steps, p, meta)
