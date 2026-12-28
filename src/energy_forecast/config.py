"""Typed access to ``params.yaml``.

Every stage reads its settings through :func:`load_params`, so a typo in the YAML
fails at start-up with a clear message instead of deep inside a training run.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS = ROOT / "params.yaml"


class DataConfig(BaseModel):
    """Where the raw star schema comes from and where stage outputs go."""

    repo: str
    revision: str
    raw_dir: Path
    files: dict[str, str]
    processed_path: Path
    features_dir: Path


class TargetConfig(BaseModel):
    """The single series we forecast."""

    asset_id: str = "mi_a"
    signal_name: str = "energy_kwh_15m"
    phase: str = "ALL"
    freq: str = "15min"


class CleanConfig(BaseModel):
    """Physical bounds and reliability rules applied before modelling."""

    min_kwh: float = 0.0
    max_kwh: float = 500.0
    require_reliable_window: bool = True


class SplitConfig(BaseModel):
    """Chronological boundaries.

    * ``(.., train_end]``: initial training window.
    * ``(train_end, promotion_start)``: walk-forward **selection** folds (``n_folds``).
    * ``[promotion_start, val_end]``: **promotion** window, used by the registry gates.
    * ``(val_end, ..)``: **test**, scored once for reporting and never used to decide.
    """

    train_end: pd.Timestamp
    promotion_start: pd.Timestamp
    val_end: pd.Timestamp
    n_folds: int = 4

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("train_end", "promotion_start", "val_end", mode="before")
    @classmethod
    def _to_ts(cls, v: Any) -> pd.Timestamp:
        return pd.Timestamp(v)

    @model_validator(mode="after")
    def _ordered(self) -> "SplitConfig":
        if not self.train_end < self.promotion_start <= self.val_end:
            raise ValueError("split dates must satisfy train_end < promotion_start <= val_end")
        return self


class FeatureConfig(BaseModel):
    """Lag and rolling windows, in 15-minute steps."""

    lags: list[int]
    rolling_windows: list[int]
    holidays_country: str = "IE"

    @field_validator("lags", "rolling_windows")
    @classmethod
    def _positive(cls, v: list[int]) -> list[int]:
        if not v or min(v) < 1:
            raise ValueError("lags and rolling_windows must be positive step counts")
        return sorted(set(v))


class ModelsConfig(BaseModel):
    """Hyper-parameter grids for each model family."""

    random_state: int = 42
    linear_regression: dict[str, Any] = Field(default_factory=dict)
    random_forest: dict[str, Any] = Field(default_factory=dict)
    xgboost: dict[str, Any] = Field(default_factory=dict)


class MlflowConfig(BaseModel):
    """Tracking server and registry naming."""

    tracking_uri: str = "sqlite:///mlflow.db"
    artifact_root: str = "mlartifacts"
    experiment: str = "smart-energy-forecast"
    registered_model_prefix: str = "energy-forecast"


class RegistryConfig(BaseModel):
    """Promotion gate from ``staging`` to ``production``."""

    require_beats_baseline: bool = True
    min_improvement_vs_production: float = 0.0


class MonitoringConfig(BaseModel):
    """Drift and degradation thresholds that trigger retraining."""

    reference: str = "train"
    current_days: int = 14
    drift_share_alert: float = 0.5
    mae_degradation_alert: float = 0.25


class AssistantConfig(BaseModel):
    """Local LLM used to put computed facts into words."""

    base_url: str = "http://localhost:11434"
    models: list[str] = Field(default_factory=lambda: ["qwen3.5:4b", "phi4-mini:latest"])
    timeout_s: float = 120.0


class Params(BaseModel):
    """Root of ``params.yaml``."""

    data: DataConfig
    target: TargetConfig
    clean: CleanConfig
    split: SplitConfig
    horizons: dict[str, int]
    features: FeatureConfig
    models: ModelsConfig
    mlflow: MlflowConfig
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    assistant: AssistantConfig = Field(default_factory=AssistantConfig)
    root: Path = ROOT

    @field_validator("horizons")
    @classmethod
    def _horizons(cls, v: dict[str, int]) -> dict[str, int]:
        if not v or min(v.values()) < 1:
            raise ValueError("horizons must map names to positive step counts")
        return v

    def path(self, p: Path | str) -> Path:
        """Resolve a project-relative path against the project root.

        Args:
            p: A path from the config, absolute or relative to the root.

        Returns:
            The absolute path.
        """
        p = Path(p)
        return p if p.is_absolute() else self.root / p

    def features_path(self, horizon: str) -> Path:
        """Return the feature table path of one horizon."""
        return self.path(self.data.features_dir) / f"{horizon}.parquet"

    def model_dir(self, horizon: str) -> Path:
        """Return the local export folder of the production model of one horizon."""
        return self.root / "models" / horizon


def load_params(path: Path | str | None = None, root: Path | None = None) -> Params:
    """Load and validate the pipeline parameters.

    Args:
        path: YAML file. Defaults to ``$ENERGY_PARAMS`` or the project ``params.yaml``.
        root: Folder that relative paths resolve against. Defaults to the YAML's folder.

    Returns:
        The validated parameters.
    """
    path = Path(path or os.environ.get("ENERGY_PARAMS") or DEFAULT_PARAMS)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["root"] = root or path.resolve().parent
    return Params.model_validate(raw)
