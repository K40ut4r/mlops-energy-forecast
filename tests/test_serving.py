"""Forecaster, REST API, dashboard backend and assistant."""

from __future__ import annotations

import json

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from energy_forecast.api.main import create_app
from energy_forecast.assistant.facts import BRIEFING, build_facts, messages_for, render_facts
from energy_forecast.assistant.ollama import AssistantUnavailable, OllamaClient
from energy_forecast.config import load_params
from energy_forecast.dashboard_backend import Backend
from energy_forecast.pipeline import load_series
from energy_forecast.serving.forecaster import HistoryError, load_forecaster


# ------------------------------------------------------------ forecaster
def test_forecast_curve_shape_and_units(project):
    fc = load_forecaster(project, "d1", source="local")
    s = load_series(project)
    out = fc.forecast(s, as_of=s.index[-200])
    assert len(out) == 96 and (out["kwh"] >= 0).all()
    assert (out["kw_avg"] - out["kwh"] * 4).abs().max() < 0.02
    assert out["time"].iloc[0] == s.index[-200] + pd.Timedelta("15min")


def test_forecast_rejects_short_or_misaligned_history(project):
    fc = load_forecaster(project, "h1", source="local")
    s = load_series(project)
    with pytest.raises(HistoryError):
        fc.forecast(s.iloc[:10])
    bad = s.iloc[-1000:].copy()
    bad.index = bad.index + pd.Timedelta("1min")
    with pytest.raises(HistoryError):
        fc.forecast(bad)
    with pytest.raises(HistoryError):
        fc.forecast(s, as_of=s.index[0] - pd.Timedelta("1D"))


def test_registry_source_matches_local_export(project):
    reg = load_forecaster(project, "d1", source="registry")
    loc = load_forecaster(project, "d1", source="local")
    assert reg.meta["source"] == "registry" and loc.meta["source"] == "local"
    s = load_series(project)
    pd.testing.assert_frame_equal(reg.forecast(s), loc.forecast(s))
    with pytest.raises(KeyError):
        load_forecaster(project, "w1")


# ------------------------------------------------------------------- API
@pytest.fixture()
def client(project, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    with TestClient(create_app(project, source="local")) as c:
        yield c


def test_health_lists_models(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and set(body["models"]) == {"h1", "d1"}


def test_forecast_endpoints_agree(client):
    hist = client.get("/history", params={"limit": 3000}).json()["points"]
    as_of = hist[-1]["time"]
    get = client.get("/forecast", params={"horizon": "h1", "as_of": as_of}).json()
    post = client.post("/forecast", json={"horizon": "h1", "history": hist}).json()
    assert get["points"] == post["points"] and len(get["points"]) == 4
    assert get["unit"].startswith("kWh") and get["model"]["source"] == "local"


@pytest.mark.parametrize(
    "payload",
    [
        {"horizon": "h1", "history": [{"time": "2025-06-02T00:07:00", "kwh": 1}]},  # off-grid
        {"horizon": "h1", "history": [{"time": "2025-06-02T00:00:00", "kwh": -3}]},  # negative
        {"horizon": "h1", "history": [{"time": "2025-06-02T00:00:00", "kwh": 1}]},  # too short
        {"horizon": "w1", "history": [{"time": "2025-06-02T00:00:00", "kwh": 1}]},  # bad horizon
        {"horizon": "h1", "history": [{"time": "2025-06-02T00:00:00", "kwh": 1}] * 2},  # duplicates
    ],
)
def test_post_forecast_validates_payload(client, payload):
    assert client.post("/forecast", json=payload).status_code == 422


def test_monitoring_and_metrics(client):
    assert "retrain" in client.get("/monitoring").json()
    client.get("/forecast", params={"horizon": "d1"})
    text = client.get("/metrics").text
    assert 'energy_forecasts_total{horizon="d1",source="local"}' in text
    assert "energy_api_request_seconds_bucket" in text and "energy_drift_share" in text


def test_api_key(project, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    with TestClient(create_app(project, source="local")) as c:
        assert c.get("/forecast").status_code == 401
        assert c.get("/forecast", headers={"X-API-Key": "secret"}).status_code == 200
        assert c.get("/health").status_code == 200


# ------------------------------------------------------ dashboard backend
def test_backend_local_mode(project):
    b = Backend(project, api_url=None)
    df, meta = b.forecast("d1", load_series(project).index[-100])
    assert b.mode == "local" and len(df) == 96 and meta["source"] == "local"
    assert b.comparison("d1") is not None and b.report("metrics", "d1.json")
    assert b.report("nothing.json") is None


def test_backend_falls_back_when_api_is_down(project):
    down = httpx.MockTransport(lambda r: httpx.Response(503))
    assert Backend(project, "http://api", transport=down).mode == "local"


def test_backend_api_mode(project, client):
    def relay(request: httpx.Request) -> httpx.Response:
        r = client.request(request.method, request.url.path, params=dict(request.url.params))
        return httpx.Response(r.status_code, content=r.content, headers=r.headers)

    b = Backend(project, "http://api", transport=httpx.MockTransport(relay))
    assert b.mode == "api" and len(b.series()) > 1000
    df, meta = b.forecast("h1", b.series().index[-50])
    assert len(df) == 4 and meta["source"] == "local"


# -------------------------------------------------------------- assistant
def _ollama(models=("qwen3.5:4b",), reply="ok", fail=False):
    def handler(request: httpx.Request) -> httpx.Response:
        if fail:
            raise httpx.ConnectError("down")
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in models]})
        body = json.loads(request.content)
        if body["stream"]:
            lines = [json.dumps({"message": {"content": w}, "done": False}) for w in reply.split()]
            lines.append(json.dumps({"message": {"content": ""}, "done": True}))
            return httpx.Response(200, content="\n".join(lines).encode())
        assert body["think"] is False
        return httpx.Response(200, json={"message": {"content": reply}})

    return httpx.MockTransport(handler)


def test_ollama_picks_first_installed_model():
    c = OllamaClient(
        models=["missing:1b", "phi4-mini:latest"], transport=_ollama(["phi4-mini:latest"])
    )
    assert c.pick_model() == "phi4-mini:latest"
    assert c.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert "".join(c.stream([{"role": "user", "content": "hi"}])) == "ok"


def test_ollama_unavailable():
    with pytest.raises(AssistantUnavailable):
        OllamaClient(transport=_ollama(fail=True)).installed()
    with pytest.raises(AssistantUnavailable):
        OllamaClient(models=["x"], transport=_ollama(["y"])).pick_model()


def test_facts_are_computed_not_generated(project):
    s = load_series(project)
    d1 = load_forecaster(project, "d1", "local")
    h1 = load_forecaster(project, "h1", "local")
    as_of = s.index[-300]
    day = d1.forecast(s, as_of)
    monitoring = {
        "retrain": True,
        "recent_mae": 9.87,
        "current_window": ["2025-08-01", "2025-08-07"],
    }
    facts = build_facts(s, day, h1.forecast(s, as_of), d1.meta, monitoring, persistence_mae=20.0)
    text = render_facts(facts)
    assert f"{day['kwh'].sum():,.0f} kWh" in text
    assert "9.9 kWh" in text and "Retraining is recommended" in text
    msgs = messages_for(facts, BRIEFING, "fr", history=[{"role": "user", "content": "x"}])
    assert msgs[0]["role"] == "system" and "French" in msgs[0]["content"]
    assert msgs[-1]["content"] == BRIEFING and len(msgs) == 3
    calm = build_facts(s, day, None, d1.meta, {"retrain": False})
    assert any("no data drift" in f for f in calm)


def test_default_params_load():
    p = load_params()
    assert p.horizons == {"h1": 4, "d1": 96} and p.target.asset_id == "mi_a"
