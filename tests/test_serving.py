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
from energy_forecast.models.estimators import ColumnForecaster
from energy_forecast.pipeline import load_series
from energy_forecast.serving.forecaster import (
    Forecaster,
    HistoryError,
    forecast_curve,
    load_forecaster,
)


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


# --------------------------------------------- forecast origin (P0, by hand)
def _persistence_pair(p):
    """h1 and d1 'models' that copy lag_h, so every output can be checked by hand."""
    dummy = pd.DataFrame({"x": [0.0]})
    return {
        "h1": Forecaster(ColumnForecaster("lag_4", ()).fit(dummy, [0.0]), "h1", 4, p),
        "d1": Forecaster(ColumnForecaster("lag_96", ()).fit(dummy, [0.0]), "d1", 96, p),
    }


def test_curve_has_one_origin_and_routes_each_lead_by_hand(project):
    # y = 0, 1, 2, ...: the value of a window is its position, so a lag is readable
    n = 2000
    s = pd.Series(range(n), index=pd.date_range("2025-06-02", periods=n, freq="15min"), dtype=float)
    origin = s.index[1500]
    future = s.copy()
    future[future.index > origin] = 1e6  # replay: data after the origin must never be read
    fcs = _persistence_pair(project)

    out = forecast_curve(fcs, "d1", future, as_of=origin)
    assert len(out) == 96 and list(out["lead"]) == list(range(1, 97))
    assert (out["time"] == [origin + k * pd.Timedelta("15min") for k in range(1, 97)]).all()
    # lead k <= 4: 1-hour model, input y[T + k - 4]; lead k > 4: 24-hour model, y[T + k - 96]
    expected = [1500 + k - 4 if k <= 4 else 1500 + k - 96 for k in range(1, 97)]
    assert list(out["kwh"]) == expected
    assert list(out["model"]) == ["h1"] * 4 + ["d1"] * 92
    assert out["kwh"].max() <= 1500  # nothing after the origin

    # identical when the future is simply absent
    pd.testing.assert_frame_equal(out, forecast_curve(fcs, "d1", s[s.index <= origin]))
    # the 1-hour curve only uses the 1-hour model
    h1 = forecast_curve(fcs, "h1", future, as_of=origin)
    assert list(h1["kwh"]) == [1497, 1498, 1499, 1500] and set(h1["model"]) == {"h1"}


def test_d1_model_alone_would_ignore_the_last_day(project):
    """Why routing matters: without it, the first window reads data 24 hours old."""
    fc = _persistence_pair(project)["d1"]
    s = pd.Series(range(2000), index=pd.date_range("2025-06-02", periods=2000, freq="15min"))
    first = fc.forecast(s.astype(float)).iloc[0]
    assert first["kwh"] == 1999 + 1 - 96  # newest input is 95 windows before the origin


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


def _hist(n=1000, start="2025-06-02T00:00:00", kwh=10.0):
    times = pd.date_range(start, periods=n, freq="15min")
    return [{"time": t.isoformat(), "kwh": kwh} for t in times]


def _with(history, i, **change):
    out = [dict(h) for h in history]
    out[i].update(change)
    return out


_H = _hist()


@pytest.mark.parametrize(
    "history, why",
    [
        (_with(_H, 5, time="2025-06-02T01:07:00"), "off the 15-minute grid"),
        (_with(_H, 5, kwh=-3), "negative energy"),
        (_with(_H, 5, kwh=501), "above the meter's range"),
        (_with(_H, 5, kwh="inf"), "infinite energy"),
        (_hist(1), "a single window"),
        (_hist(40), "shorter than the model's warm-up"),
        (_H[:5] + [_H[4]] + _H[5:], "duplicate window"),
        (_H[:5] + [_H[6], _H[5]] + _H[7:], "not strictly increasing"),
        (_H[:5] + _H[6:], "missing window instead of an explicit null"),
        ([{k: v for k, v in h.items() if k != "kwh"} for h in _H], "kwh omitted"),
        ([dict(h, kwh=None) if i % 3 == 0 else h for i, h in enumerate(_H)], "a third null"),
        (_with(_H, len(_H) - 1, kwh=None), "unmeasured forecast origin"),
        (_hist(96 * 7 * 8 + 1), "more than 8 weeks"),
    ],
)
def test_post_forecast_rejects_invalid_history(client, history, why):
    r = client.post("/forecast", json={"horizon": "h1", "history": history})
    assert r.status_code == 422, why


def test_post_forecast_rejects_unknown_horizon(client):
    assert client.post("/forecast", json={"horizon": "w1", "history": _H}).status_code == 422


def test_history_timestamps_are_converted_to_utc():
    from energy_forecast.api.main import HistoryPoint

    p = HistoryPoint.model_validate({"time": "2025-06-02T10:00:00+02:00", "kwh": 1})
    assert p.time == pd.Timestamp("2025-06-02 08:00:00").to_pydatetime()
    assert HistoryPoint.model_validate({"time": "2025-06-02T10:00:00", "kwh": 1}).time.hour == 10
    with pytest.raises(ValueError):
        HistoryPoint.model_validate({"time": "2025-06-02T10:00:00", "kwh": float("nan")})


def test_post_forecast_offset_and_utc_payloads_agree(client):
    utc = _hist(1000)
    paris = [
        {"time": (pd.Timestamp(h["time"]) + pd.Timedelta("2h")).isoformat() + "+02:00", "kwh": 10}
        for h in utc
    ]
    a = client.post("/forecast", json={"horizon": "h1", "history": utc}).json()
    b = client.post("/forecast", json={"horizon": "h1", "history": paris}).json()
    assert a["as_of"] == b["as_of"] and a["points"] == b["points"]


def test_post_forecast_accepts_explicit_nulls(client):
    hist = [dict(h, kwh=None) if 300 <= i < 310 else h for i, h in enumerate(_H)]
    assert client.post("/forecast", json={"horizon": "h1", "history": hist}).status_code == 200


def test_d1_response_lists_each_contributing_model(client):
    body = client.get("/forecast", params={"horizon": "d1"}).json()
    assert [p["model"] for p in body["points"][:5]] == ["h1"] * 4 + ["d1"]
    assert [m["horizon"] for m in body["models"]] == ["h1", "d1"]
    assert [p["lead"] for p in body["points"]] == list(range(1, 97))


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
