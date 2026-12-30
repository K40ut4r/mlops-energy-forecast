"""Data access for the dashboard: the REST API when it is up, local inference otherwise.

Keeping this outside the Streamlit script makes it testable and keeps the page
code about layout only.
"""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd

from energy_forecast.config import Params
from energy_forecast.pipeline import load_series
from energy_forecast.serving.forecaster import Forecaster, forecast_curve, load_forecaster
from energy_forecast.utils import read_json


class Backend:
    """Forecasts and history from the API (``mode == "api"``) or from local files.

    Args:
        params: Parameters.
        api_url: Base URL of the API; ``None`` forces local mode.
        api_key: Optional ``X-API-Key``.
        transport: Optional httpx transport, used by the tests.
    """

    def __init__(
        self,
        params: Params,
        api_url: str | None = "http://localhost:8000",
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.p = params
        self.mode = "local"
        self.health: dict[str, Any] = {}
        self._local: dict[str, Forecaster] = {}
        self._series: pd.Series | None = None
        self._client: httpx.Client | None = None
        if api_url:
            headers = {"X-API-Key": api_key} if api_key else {}
            client = httpx.Client(
                base_url=api_url.rstrip("/"), timeout=30, headers=headers, transport=transport
            )
            try:
                r = client.get("/health", timeout=3)
                r.raise_for_status()
                self.health, self.mode, self._client = r.json(), "api", client
            except httpx.HTTPError:
                client.close()

    # ------------------------------------------------------------------ data
    def series(self) -> pd.Series:
        """The full observed series (read locally in both modes, for the charts)."""
        if self._series is None:
            if self._client is not None:
                pts = self._client.get("/history", params={"limit": 20000}).json()["points"]
                idx = pd.to_datetime([p_["time"] for p_ in pts])
                self._series = pd.Series([p_["kwh"] for p_ in pts], index=idx, dtype=float)
            else:
                self._series = load_series(self.p)
        return self._series

    def forecast(self, horizon: str, as_of: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Forecast curve and model metadata for one horizon at ``as_of``."""
        if self._client is not None:
            r = self._client.get(
                "/forecast", params={"horizon": horizon, "as_of": pd.Timestamp(as_of).isoformat()}
            )
            r.raise_for_status()
            body = r.json()
            df = pd.DataFrame(body["points"])
            df["time"] = pd.to_datetime(df["time"])
            return df, body["model"]
        for name in self.p.horizons:  # the curve routes lead times across every horizon
            if name not in self._local:
                self._local[name] = load_forecaster(self.p, name, source="local")
        fc = self._local[horizon]
        meta = {**fc.meta, "steps": fc.steps}
        return forecast_curve(self._local, horizon, self.series(), as_of=as_of), meta

    # --------------------------------------------------------------- reports
    def report(self, *parts: str) -> Any:
        """A JSON report from ``reports/``, or ``None`` if the stage has not run."""
        path = self.p.root.joinpath("reports", *parts)
        return read_json(path) if path.exists() else None

    def comparison(self, horizon: str) -> pd.DataFrame | None:
        """Model comparison table written by the train stage."""
        path = self.p.root / "reports" / f"model_comparison_{horizon}.csv"
        return pd.read_csv(path, index_col=0) if path.exists() else None
