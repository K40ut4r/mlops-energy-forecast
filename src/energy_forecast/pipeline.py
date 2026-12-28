"""Pipeline stages. DVC (``dvc.yaml``), Airflow and the CLI all call these functions,
so the three ways of running the pipeline cannot drift apart.

Every stage reads its inputs from disk and writes its outputs to disk; there is no
hidden state between stages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from energy_forecast.config import Params
from energy_forecast.data import clean as clean_mod
from energy_forecast.data import ingest as ingest_mod
from energy_forecast.data import load, validate
from energy_forecast.features.build import feature_columns, make_supervised
from energy_forecast.utils import get_logger, write_json

log = get_logger(__name__)


def reports_dir(p: Params, *parts: str) -> Path:
    """Return (and create) a folder under ``reports/``."""
    d = p.root.joinpath("reports", *parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def stage_ingest(p: Params, force: bool = False) -> dict[str, str]:
    """Download or verify the raw star schema."""
    status = ingest_mod.ingest(p.data, p.path(p.data.raw_dir), force=force)
    log.info("ingest: %s", status)
    return status


def stage_validate_raw(p: Params) -> dict[str, Any]:
    """Validate the raw target rows with Great Expectations."""
    raw = load.load_target_raw(p.path(p.data.raw_dir), p.target)
    summary = validate.validate_raw(raw, p.target, p.clean).to_dict()
    write_json(reports_dir(p, "validation") / "raw.json", summary)
    log.info("raw suite: %s/%s passed", summary["successful"], summary["evaluated"])
    return summary


def stage_clean(p: Params) -> dict[str, Any]:
    """Clean the target series, validate it and write it to ``data/processed``."""
    raw_dir = p.path(p.data.raw_dir)
    raw = load.load_target_raw(raw_dir, p.target)
    events = load.load_events(raw_dir, p.target.asset_id)
    cleaned = clean_mod.clean_series(raw, events, p.clean, p.target.freq)
    frame = cleaned.reset_index()
    summary = validate.validate_clean(frame, p.clean, p.target.freq).to_dict()
    write_json(reports_dir(p, "validation") / "clean.json", summary)

    out = p.path(p.data.processed_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    report = clean_mod.clean_report(cleaned)
    report["fault_events"] = int(len(events))
    write_json(reports_dir(p, "data") / "clean_summary.json", report)
    log.info("clean: %s usable of %s windows", report["usable"], report["windows"])
    return report


def load_series(p: Params) -> pd.Series:
    """Read the cleaned target series as a time-indexed ``kwh`` series."""
    df = pd.read_parquet(p.path(p.data.processed_path))
    return df.set_index("time")["kwh"].astype(float)


def stage_eda(p: Params) -> dict[str, Any]:
    """Exploratory figures and summary (``reports/eda``)."""
    from energy_forecast.eda import run_eda

    return run_eda(p)


def stage_features(p: Params) -> dict[str, Any]:
    """Build and validate the supervised table of every horizon."""
    series = load_series(p)
    out: dict[str, Any] = {}
    for name, h in p.horizons.items():
        table = make_supervised(series, h, p.features)
        summary = validate.validate_features(table, feature_columns(h, p.features)).to_dict()
        write_json(reports_dir(p, "validation") / f"features_{name}.json", summary)
        path = p.features_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        out[name] = {"rows": len(table), "features": len(feature_columns(h, p.features))}
    log.info("features: %s", out)
    return out


def stage_train(p: Params) -> dict[str, Any]:
    """Train, compare, register and export the models of every horizon."""
    from energy_forecast.models.train import train_all

    return train_all(p)


def stage_monitor(p: Params) -> dict[str, Any]:
    """Run the drift report and the retraining decision."""
    from energy_forecast.monitoring.drift import run_monitoring

    return run_monitoring(p)
