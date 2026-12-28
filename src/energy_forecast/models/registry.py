"""MLflow tracking set-up, Model Registry lifecycle and the local model export.

Lifecycle of a model version (MLflow aliases replace the deprecated stages):

1. Training logs every candidate as a run; the selected one is registered.
2. The new version gets the ``staging`` alias.
3. The promotion gate scores the current ``production`` version on the *same*
   test set. The new version takes the ``production`` alias only if it is at
   least as good, and only if it beats the persistence baseline.
4. The ``production`` model is exported to ``models/<horizon>/`` (tracked by DVC),
   so the API can serve it without a tracking server: hybrid inference.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from energy_forecast.config import Params

STAGING, PRODUCTION = "staging", "production"


def tracking_uri(p: Params) -> str:
    """Tracking URI: ``$MLFLOW_TRACKING_URI`` or the project SQLite file.

    A relative ``sqlite:///`` path is made absolute so that every stage, whatever its
    working directory, writes to the same database.
    """
    uri = os.environ.get("MLFLOW_TRACKING_URI") or p.mlflow.tracking_uri
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not Path(uri[len(prefix) :]).is_absolute():
        uri = prefix + (p.root / uri[len(prefix) :]).as_posix()
    return uri


def setup_mlflow(p: Params) -> str:
    """Point MLflow at the tracking store and return the experiment id."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(tracking_uri(p))
    exp = mlflow.get_experiment_by_name(p.mlflow.experiment)
    if exp is None:
        location = None
        if tracking_uri(p).startswith("sqlite"):
            location = (p.root / p.mlflow.artifact_root).resolve().as_uri()
        exp_id = mlflow.create_experiment(p.mlflow.experiment, artifact_location=location)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def model_name(p: Params, horizon: str) -> str:
    """Registered model name of one horizon, e.g. ``energy-forecast-d1``."""
    return f"{p.mlflow.registered_model_prefix}-{horizon}"


def register(model_uri: str, name: str, tags: dict[str, Any]) -> ModelVersion:
    """Register a logged model, tag the version and give it the ``staging`` alias.

    Args:
        model_uri: URI returned by ``log_model``.
        name: Registered model name.
        tags: Lineage tags (run, data hash, metrics, git commit).

    Returns:
        The new model version.
    """
    client = MlflowClient()
    mv = mlflow.register_model(model_uri, name)
    for k, v in tags.items():
        client.set_model_version_tag(name, mv.version, k, str(v))
    client.set_registered_model_alias(name, STAGING, mv.version)
    return mv


def version_by_alias(name: str, alias: str) -> ModelVersion | None:
    """Return the version holding an alias, or ``None``."""
    try:
        return MlflowClient().get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def promote(name: str, version: str) -> None:
    """Move the ``production`` alias to a version."""
    MlflowClient().set_registered_model_alias(name, PRODUCTION, version)


def load_version(name: str, version: str) -> Any:
    """Load a registered scikit-learn model."""
    return mlflow.sklearn.load_model(f"models:/{name}/{version}")


def export_local(model: Any, meta: dict[str, Any], folder: Path) -> Path:
    """Write the production model and its metadata for serving without MLflow.

    Args:
        model: Fitted estimator.
        meta: Lineage and metrics (written to ``metadata.json``).
        folder: ``models/<horizon>``.

    Returns:
        The model file path.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.joblib"
    joblib.dump(model, path)
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), "utf-8")
    return path


def load_local(folder: Path) -> tuple[Any, dict[str, Any]]:
    """Load a model exported by :func:`export_local`.

    Raises:
        FileNotFoundError: Nothing was exported for this horizon yet.
    """
    path = folder / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"no exported model in {folder}; run the train stage")
    meta = json.loads((folder / "metadata.json").read_text("utf-8"))
    return joblib.load(path), meta
