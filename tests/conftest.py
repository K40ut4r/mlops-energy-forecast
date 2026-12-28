"""Shared fixtures: a synthetic project and one full pipeline run per test session."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from energy_forecast import pipeline
from energy_forecast.config import Params, load_params
from energy_forecast.synthetic import make_synthetic_project, synthetic_series

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@pytest.fixture(scope="session")
def project(tmp_path_factory: pytest.TempPathFactory) -> Params:
    """A synthetic project on which every stage has run once (about a minute)."""
    root = tmp_path_factory.mktemp("project")
    params = load_params(make_synthetic_project(root))
    pipeline.stage_ingest(params)
    pipeline.stage_validate_raw(params)
    pipeline.stage_clean(params)
    pipeline.stage_features(params)
    pipeline.stage_train(params)
    pipeline.stage_monitor(params)
    return params


@pytest.fixture()
def fresh_params(tmp_path: Path) -> Params:
    """A synthetic project with raw data only (no stage has run)."""
    return load_params(make_synthetic_project(tmp_path, days=40))


@pytest.fixture()
def series() -> pd.Series:
    """Five weeks of plant-like kWh per 15 minutes."""
    return synthetic_series("2025-06-02", 35)
