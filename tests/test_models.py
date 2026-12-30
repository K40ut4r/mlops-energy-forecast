"""Metrics, estimators, training, registry and monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import load_params
from energy_forecast.models import metrics, registry
from energy_forecast.models.estimators import (
    BlendRegressor,
    ColumnForecaster,
    ResidualRegressor,
    make_estimator,
)
from energy_forecast.models.train import param_grid, reference_baseline, train_horizon
from energy_forecast.monitoring.drift import parse_evidently, retrain_decision
from energy_forecast.utils import read_json


# --------------------------------------------------------------- metrics
def test_metrics_known_values():
    y, p = [10, 20, 30], [12, 18, 30]
    assert metrics.mae(y, p) == pytest.approx(4 / 3)
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt(8 / 3))
    assert metrics.r2(y, y) == 1.0
    assert metrics.smape([0, 10], [0, 10]) == 0.0  # 0/0 counts as a perfect window
    assert 0 < metrics.smape(y, p) < 200


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        metrics.mae([1, 2], [1])
    with pytest.raises(ValueError):
        metrics.rmse([], [])
    assert metrics.r2([5, 5], [4, 6]) == 0.0


# ------------------------------------------------------------ estimators
@pytest.fixture()
def X():
    return pd.DataFrame(
        {"lag_4": [10.0, np.nan, 30.0], "roll_mean_96": [11.0, 21.0, 31.0], "f": [1.0, 2.0, 3.0]}
    )


def test_persistence_copies_lag_with_fallback(X):
    m = ColumnForecaster("lag_4").fit(X, [1, 2, 3])
    assert m.predict(X).tolist() == [10.0, 21.0, 30.0]
    assert make_estimator("seasonal_naive", 4, {}).fit(X, [1, 2, 3]).predict(X).tolist() == [
        10.0,
        21.0,
        30.0,
    ]


def test_residual_regressor_learns_change_from_anchor(X):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline

    y = X["lag_4"].fillna(X["roll_mean_96"]) + 5
    inner = make_pipeline(SimpleImputer(), LinearRegression())
    m = ResidualRegressor(inner, anchor="lag_4").fit(X, y)
    np.testing.assert_allclose(m.predict(X), y, atol=1e-9)


def test_blend_weights(X):
    a, b = ColumnForecaster("lag_4"), ColumnForecaster("roll_mean_96")
    m = BlendRegressor([a, b], [3, 1]).fit(X, [1, 2, 3])
    np.testing.assert_allclose(
        m.predict(X), 0.75 * np.array([10, 21, 30]) + 0.25 * np.array([11, 21, 31])
    )
    with pytest.raises(ValueError):
        BlendRegressor([a], [1, 2]).fit(X, [1, 2, 3])
    with pytest.raises(ValueError):
        BlendRegressor([]).fit(X, [1, 2, 3])


@pytest.mark.parametrize("family", ["linear_regression", "random_forest", "xgboost"])
def test_learned_families_fit_and_predict(family, X):
    big = pd.concat([X.fillna(0)] * 20, ignore_index=True)
    params = {"n_estimators": 5} if family != "linear_regression" else {"loss": "huber"}
    m = make_estimator(family, 4, params).fit(big, big["f"] * 2)
    assert m.predict(big).shape == (60,)


def test_unknown_family():
    with pytest.raises(ValueError):
        make_estimator("prophet", 4, {})


def test_param_grid_and_reference():
    p = load_params()
    assert len(param_grid(p, "xgboost")) == 8
    assert param_grid(p, "persistence") == [{}]
    assert reference_baseline(4) == "persistence" and reference_baseline(96) == "seasonal_naive"


# --------------------------------------------------------- training run
def test_training_compares_every_family_and_registers(project):
    m = read_json(project.root / "reports/metrics/d1.json")
    assert set(m["families"]) == {
        "persistence",
        "seasonal_naive",
        "linear_regression",
        "random_forest",
        "xgboost",
        "ensemble",
    }
    # the gate never deploys a model worse than persistence on the promotion window
    assert m["promo_mae"] <= m["persistence_promo_mae"]
    assert "test is report-only" in m["decided_on"]
    for h in project.horizons:
        meta = read_json(project.model_dir(h) / "metadata.json")
        assert meta["run_id"] and meta["data_revision"] == "synthetic"  # lineage
        assert (project.root / f"reports/model_comparison_{h}.csv").exists()
        assert (project.root / "reports/figures" / f"{h}_model_comparison.png").exists()


def test_every_registered_version_is_linked_to_a_run(project):
    registry.setup_mlflow(project)
    from mlflow import MlflowClient

    client = MlflowClient()
    for h in project.horizons:
        versions = client.search_model_versions(f"name='{registry.model_name(project, h)}'")
        assert versions
        for v in versions:
            assert v.run_id and client.get_run(v.run_id).info.status == "FINISHED"
            assert v.tags.get("features_sha256")


def test_promotion_gate_keeps_production_when_new_model_is_worse(project, monkeypatch):
    """Retrain with a gate that demands a 99 % improvement: production must not move."""
    registry.setup_mlflow(project)
    name = registry.model_name(project, "h1")
    before = registry.version_by_alias(name, registry.PRODUCTION).version
    strict = project.model_copy(deep=True)
    strict.registry.min_improvement_vs_production = 0.99
    out = train_horizon(strict, "h1", 4)
    assert out["decision"]["promoted"] is False
    assert out["decision"]["new_version"] != before
    assert registry.version_by_alias(name, registry.PRODUCTION).version == before
    assert (
        registry.version_by_alias(name, registry.STAGING).version == out["decision"]["new_version"]
    )


def test_local_export_round_trip(tmp_path):
    model = ColumnForecaster().fit(pd.DataFrame({"lag_4": [1.0]}), [1.0])
    registry.export_local(model, {"version": "7"}, tmp_path / "h1")
    loaded, meta = registry.load_local(tmp_path / "h1")
    assert meta["version"] == "7" and isinstance(loaded, ColumnForecaster)
    with pytest.raises(FileNotFoundError):
        registry.load_local(tmp_path / "missing")


def test_tracking_uri_is_absolute(project, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert registry.tracking_uri(project).startswith("sqlite:///")
    assert str(project.root.as_posix()) in registry.tracking_uri(project)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    assert registry.tracking_uri(project) == "http://mlflow:5000"


# ------------------------------------------------------------ monitoring
def test_monitoring_outputs(project):
    d = read_json(project.root / "reports/monitoring/retrain_decision.json")
    assert set(d) >= {"retrain", "reasons", "drift_share", "recent_mae", "reference_mae"}
    assert (project.root / "reports/monitoring/drift_report.html").exists()
    assert (project.root / "reports/monitoring/drift_timeline.png").exists()


def test_retrain_decision_thresholds(project):
    assert retrain_decision(0.1, 10, 10, project)["retrain"] is False
    d = retrain_decision(0.9, 10, 10, project)
    assert d["retrain"] and "drift share" in d["reasons"][0]
    d = retrain_decision(0.1, 15, 10, project)
    assert d["retrain"] and d["mae_degradation"] == 0.5


def test_parse_evidently_handles_p_values_and_distances():
    snap = {
        "metrics": [
            {
                "metric_name": "DriftedColumnsCount(drift_share=0.5)",
                "value": {"count": 1, "share": 0.5},
            },
            {
                "metric_name": "ValueDrift(column=a,method=K-S p_value,threshold=0.05)",
                "value": 0.01,
            },
            {"metric_name": "ValueDrift(column=b,method=PSI,threshold=0.2)", "value": 0.1},
        ]
    }
    out = parse_evidently(snap)
    assert out["drift_share"] == 0.5 and out["drifted_columns"] == ["a"]
    assert out["columns"]["b"]["drifted"] is False


def test_eda_summary(project):
    from energy_forecast.eda import run_eda

    out = run_eda(project)
    assert out["mean_kw_weekend"] < out["mean_kw_weekday"]  # synthetic plant idles at weekends
    assert out["autocorrelation"]["lag_1"] > 0.5
    for fig in ("daily_import", "profile_by_hour", "autocorrelation", "asset_coverage"):
        assert (project.root / "reports/eda" / f"{fig}.png").exists()


# ------------------------------------------------- test-set isolation (P0)
def test_select_and_gate_reads_only_validation_and_promotion_scores():
    from energy_forecast.models.train import select_and_gate

    rows = {
        "persistence": {"val_mae": 9.0, "promo_mae": 8.0, "test_mae": 1.0},
        "xgboost": {"val_mae": 7.0, "promo_mae": 6.0, "test_mae": 99.0},
    }
    assert select_and_gate(rows, True)[:2] == ("xgboost", "xgboost")
    for row in rows.values():  # any test result, same decision
        row["test_mae"] = -row["test_mae"]
    assert select_and_gate(rows, True)[:2] == ("xgboost", "xgboost")
    rows["xgboost"]["promo_mae"] = 8.5  # worse than persistence where it is judged
    selected, chosen, reason = select_and_gate(rows, True)
    assert (selected, chosen) == ("xgboost", "persistence") and "promotion window" in reason
    assert select_and_gate(rows, False)[1] == "xgboost"


def test_training_decisions_do_not_depend_on_test_targets(tmp_path):
    """Corrupting every test target must change test metrics and nothing else."""
    from energy_forecast import pipeline
    from energy_forecast.models.train import train_horizon
    from energy_forecast.synthetic import make_synthetic_project

    out = {}
    for name in ("clean", "corrupted"):
        p = load_params(make_synthetic_project(tmp_path / name, days=40))
        for stage in (pipeline.stage_ingest, pipeline.stage_clean, pipeline.stage_features):
            stage(p)
        path = p.features_path("h1")
        df = pd.read_parquet(path)
        if name == "corrupted":
            test = pd.to_datetime(df["time"]) > p.split.val_end
            df.loc[test, "y"] = df.loc[test, "y"] * 3 + 50
            df.to_parquet(path)
        registry.setup_mlflow(p)
        out[name] = train_horizon(p, "h1", 4)

    a, b = out["clean"], out["corrupted"]
    for key in ("selected_by_validation", "registered", "reason", "promoted"):
        assert a["decision"][key] == b["decision"][key], key
    for fam in a["comparison"]:
        for col in ("val_mae", "promo_mae", "params"):
            assert a["comparison"][fam][col] == b["comparison"][fam][col], (fam, col)
        assert a["comparison"][fam]["test_mae"] != b["comparison"][fam]["test_mae"]


def test_promotion_window_is_disjoint_from_folds_and_test(project):
    from energy_forecast.models.train import _Run

    df = pd.read_parquet(project.features_path("h1"))
    run = _Run(project, "h1", 4, df, {})
    last_fold = run.folds[-1][1]["time"].max()
    assert last_fold < run.promo["time"].min()
    assert run.promo["time"].max() < run.test["time"].min()
    assert run.promo["time"].min() >= project.split.promotion_start


# ----------------------------------------------------------- new metrics
def test_wape_and_mase_by_hand():
    from energy_forecast.models.metrics import mase, naive_scale, regression_report, wape

    y, pred = [10.0, 20.0, 30.0], [12.0, 18.0, 30.0]
    assert wape(y, pred) == pytest.approx(100 * 4 / 60)
    scale = naive_scale([10.0, 20.0, 30.0, float("nan")], [8.0, 10.0, 26.0, 1.0])  # |2|,|10|,|4|
    assert scale == pytest.approx(16 / 3)
    assert mase(y, pred, scale) == pytest.approx((4 / 3) / (16 / 3))
    assert "mase" in regression_report(y, pred, scale) and "mase" not in regression_report(y, pred)
    assert wape([0.0, 0.0], [1.0, 1.0]) == 0.0
    with pytest.raises(ValueError):
        mase(y, pred, 0)
