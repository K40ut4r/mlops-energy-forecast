"""REST API of the Smart Energy Forecast service.

Endpoints:

* ``GET /health``: liveness, loaded model versions and where they came from.
* ``GET /forecast``: forecast from the stored history, optionally ``as_of`` a past
  window (the dataset ends on 31 December 2025, so ``as_of`` replays any moment).
* ``POST /forecast``: forecast from a history sent by the caller (for example a
  SCADA historian export). The payload is schema-checked before use.
* ``GET /history``: actual consumption for a time range (for the dashboard).
* ``GET /monitoring``: latest drift summary and retraining decision.
* ``GET /metrics``: Prometheus metrics (requests, latency, forecasts, model versions).

Set ``API_KEY`` to require an ``X-API-Key`` header on every endpoint except
``/health`` and ``/metrics``.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncIterator, Literal

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field, field_validator
from starlette.responses import Response

from energy_forecast import __version__
from energy_forecast.config import Params, load_params
from energy_forecast.pipeline import load_series
from energy_forecast.serving.forecaster import Forecaster, HistoryError, load_forecaster
from energy_forecast.utils import get_logger, read_json

log = get_logger(__name__)
UNIT = "kWh per 15-minute window"


class Point(BaseModel):
    """One forecast window."""

    time: datetime
    kwh: float = Field(description="Energy imported from the grid during the window")
    kw_avg: float = Field(description="Average power over the window")


class ModelInfo(BaseModel):
    """Which model produced a forecast."""

    horizon: str
    steps: int
    version: str
    family: str
    source: Literal["registry", "local"]
    test_mae: float | None = None


class ForecastResponse(BaseModel):
    """A forecast curve."""

    horizon: str
    as_of: datetime
    unit: str = UNIT
    model: ModelInfo
    points: list[Point]


class HistoryPoint(BaseModel):
    """One observed window sent by a client."""

    time: datetime
    kwh: float | None = Field(default=None, ge=0, le=500)

    @field_validator("time")
    @classmethod
    def _on_grid(cls, v: datetime) -> datetime:
        if v.minute % 15 or v.second or v.microsecond:
            raise ValueError("time must be the start of a 15-minute window")
        return v.replace(tzinfo=None)


class ForecastRequest(BaseModel):
    """Forecast from a client-supplied history."""

    horizon: str = "d1"
    history: list[HistoryPoint] = Field(min_length=1)


def _metrics(registry: CollectorRegistry) -> dict[str, Any]:
    return {
        "requests": Counter(
            "energy_api_requests_total",
            "HTTP requests",
            ["method", "endpoint", "status"],
            registry=registry,
        ),
        "latency": Histogram(
            "energy_api_request_seconds",
            "Request latency",
            ["endpoint"],
            buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
            registry=registry,
        ),
        "forecasts": Counter(
            "energy_forecasts_total", "Forecasts served", ["horizon", "source"], registry=registry
        ),
        "version": Gauge(
            "energy_model_version", "Production model version", ["horizon"], registry=registry
        ),
        "next_kwh": Gauge(
            "energy_forecast_next_window_kwh",
            "First window of the latest forecast",
            ["horizon"],
            registry=registry,
        ),
        "drift": Gauge(
            "energy_drift_share", "Share of drifted columns (latest report)", registry=registry
        ),
        "retrain": Gauge(
            "energy_retrain_recommended", "1 if monitoring asks for retraining", registry=registry
        ),
    }


def create_app(params: Params | None = None, source: str | None = None) -> FastAPI:
    """Build the application.

    Args:
        params: Parameters; loaded from ``params.yaml`` if omitted.
        source: Model source (``auto``, ``registry``, ``local``); ``$MODEL_SOURCE`` by default.

    Returns:
        The FastAPI app.
    """
    p = params or load_params()
    src = source or os.environ.get("MODEL_SOURCE", "auto")
    prom = CollectorRegistry()
    m = _metrics(prom)
    state: dict[str, Any] = {"models": {}, "series": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        for name in p.horizons:
            try:
                fc = load_forecaster(p, name, source=src)  # type: ignore[arg-type]
                state["models"][name] = fc
                m["version"].labels(name).set(float(fc.meta.get("version", 0)))
            except Exception as exc:
                log.error("could not load model %s: %s", name, exc)
        try:
            state["series"] = load_series(p)
        except FileNotFoundError:
            log.warning("no stored history; only POST /forecast is available")
        _refresh_monitoring()
        yield

    app = FastAPI(
        title="Smart Energy Forecast API",
        version=__version__,
        description="Facility-level grid import forecasts for an industrial plant.",
        lifespan=lifespan,
    )

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = os.environ.get("API_KEY")
        if expected and x_api_key != expected:
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")

    def _refresh_monitoring() -> dict[str, Any]:
        path = p.root / "reports" / "monitoring" / "retrain_decision.json"
        if not path.exists():
            return {}
        decision = read_json(path)
        m["drift"].set(decision.get("drift_share", 0))
        m["retrain"].set(1 if decision.get("retrain") else 0)
        return decision

    def forecaster(horizon: str) -> Forecaster:
        if horizon not in p.horizons:
            raise HTTPException(422, f"horizon must be one of {list(p.horizons)}")
        fc = state["models"].get(horizon)
        if fc is None:
            raise HTTPException(503, f"model {horizon} is not loaded")
        return fc

    def respond(fc: Forecaster, series: pd.Series, as_of: datetime | None) -> ForecastResponse:
        try:
            out = fc.forecast(series, as_of=pd.Timestamp(as_of) if as_of else None)
        except HistoryError as exc:
            raise HTTPException(422, str(exc)) from exc
        source = fc.meta.get("source", "local")
        m["forecasts"].labels(fc.horizon, source).inc()
        m["next_kwh"].labels(fc.horizon).set(float(out["kwh"].iloc[0]))
        return ForecastResponse(
            horizon=fc.horizon,
            as_of=out["time"].iloc[0] - pd.Timedelta("15min"),
            model=ModelInfo(
                horizon=fc.horizon,
                steps=fc.steps,
                version=str(fc.meta.get("version", "?")),
                family=str(fc.meta.get("family", "?")),
                source=source,
                test_mae=float(fc.meta["test_mae"]) if fc.meta.get("test_mae") else None,
            ),
            points=[Point.model_validate(r) for r in out.to_dict(orient="records")],
        )

    @app.middleware("http")
    async def observe(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        endpoint = getattr(route, "path", request.url.path)
        m["latency"].labels(endpoint).observe(time.perf_counter() - start)
        m["requests"].labels(request.method, endpoint, str(response.status_code)).inc()
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness and loaded models."""
        series = state["series"]
        return {
            "status": "ok" if state["models"] else "degraded",
            "version": __version__,
            "models": {
                k: {
                    "version": str(f.meta.get("version")),
                    "family": f.meta.get("family"),
                    "source": f.meta.get("source"),
                }
                for k, f in state["models"].items()
            },
            "history_end": str(series.index.max()) if series is not None else None,
        }

    @app.get("/forecast", response_model=ForecastResponse, dependencies=[Depends(require_key)])
    def forecast_stored(
        horizon: str = Query("d1", description="h1 = next hour, d1 = next 24 hours"),
        as_of: datetime | None = Query(None, description="Replay the forecast made at this time"),
    ) -> ForecastResponse:
        """Forecast from the stored history."""
        if state["series"] is None:
            raise HTTPException(503, "no stored history; use POST /forecast")
        return respond(forecaster(horizon), state["series"], as_of)

    @app.post("/forecast", response_model=ForecastResponse, dependencies=[Depends(require_key)])
    def forecast_payload(req: ForecastRequest) -> ForecastResponse:
        """Forecast from a history in the request body."""
        fc = forecaster(req.horizon)
        times = [h.time for h in req.history]
        if len(set(times)) != len(times):
            raise HTTPException(422, "history has duplicate windows")
        series = pd.Series([h.kwh for h in req.history], index=pd.DatetimeIndex(times), dtype=float)
        return respond(fc, series, None)

    @app.get("/history", dependencies=[Depends(require_key)])
    def history(
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = Query(2976, le=20000),
    ) -> dict[str, Any]:
        """Observed consumption between two times (the last ``limit`` windows)."""
        s = state["series"]
        if s is None:
            raise HTTPException(503, "no stored history")
        if start:
            s = s[s.index >= pd.Timestamp(start)]
        if end:
            s = s[s.index <= pd.Timestamp(end)]
        s = s.iloc[-limit:]
        return {
            "unit": UNIT,
            "points": [
                {"time": t.isoformat(), "kwh": None if pd.isna(v) else round(float(v), 3)}
                for t, v in s.items()
            ],
        }

    @app.get("/monitoring", dependencies=[Depends(require_key)])
    def monitoring() -> dict[str, Any]:
        """Latest drift summary and retraining decision."""
        decision = _refresh_monitoring()
        if not decision:
            raise HTTPException(404, "no monitoring report yet; run the monitor stage")
        return decision

    @app.get("/metrics")
    def metrics() -> Response:
        """Prometheus scrape endpoint."""
        _refresh_monitoring()
        return Response(generate_latest(prom), media_type=CONTENT_TYPE_LATEST)

    return app


def app() -> FastAPI:  # pragma: no cover - used by ``uvicorn --factory``
    """Factory for ``uvicorn energy_forecast.api.main:app --factory``."""
    return create_app()
