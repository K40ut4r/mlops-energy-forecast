"""A small synthetic project in the exact star-schema format of the real dataset.

CI, the tests and the Docker deployment test run the real pipeline on it, so they
never need the 80 MB download. The series has a daily and weekly cycle, a level
step (like the real September jump), noise, a gap and an unreliable window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from energy_forecast.utils import sha256_file

SIGNALS = [
    (i + 1, name, phase, "kWh" if name == "energy_kwh_15m" else "kW")
    for i, (name, phase) in enumerate(
        (n, ph)
        for n in ("energy_kwh_15m", "demand_kw", "avg_power_kw_15m")
        for ph in ("L1", "L2", "L3", "ALL")
    )
]


def synthetic_series(start: str, days: int, seed: int = 0) -> pd.Series:
    """Plant-like kWh per 15 minutes: weekday shifts, quiet weekends, a level step."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=days * 96, freq="15min")
    hour = t.hour + t.minute / 60
    weekday = t.dayofweek < 5
    base = np.where(
        weekday,
        60 + 12 * np.sin(2 * np.pi * (hour - 6) / 24),
        32 + 3 * np.sin(2 * np.pi * hour / 24),
    )
    step = np.where(t >= t[0] + pd.Timedelta(days=int(days * 0.6)), 1.25, 1.0)
    noise = rng.normal(0, 3, len(t))
    return pd.Series(np.clip(base * step + noise, 1, None), index=t)


def write_star_schema(raw_dir: Path, series: pd.Series, asset_id: str = "mi_a") -> dict[str, str]:
    """Write the five Parquet tables and return their SHA-256 digests.

    Args:
        raw_dir: Destination (gets ``dim/`` and ``fact/``).
        series: Energy per window for the target asset.
        asset_id: Target asset id.

    Returns:
        Mapping of relative file path to digest, as ``params.yaml`` expects.
    """
    (raw_dir / "dim").mkdir(parents=True, exist_ok=True)
    (raw_dir / "fact").mkdir(parents=True, exist_ok=True)
    s = series.drop(series.index[100:110])  # a 2.5-hour gap
    signals = pd.DataFrame(SIGNALS, columns=["signal_id", "signal_name", "phase", "unit"])
    signals["description"] = signals["signal_name"] + " " + signals["phase"]
    windows = pd.DataFrame(
        {
            "observation_window_id": [1, 2],
            "minutes": [15.0, 15.0],
            "seconds_observed": [900.0, 900.0],
            "data_coverage_pct": [100.0, 100.0],
            "seconds_reliable": [900.0, 300.0],
            "reliable_coverage_pct": [100.0, 33.3],
            "is_reliable_window": [1, 0],
        }
    )
    window_id = np.where(np.arange(len(s)) == 200, 2, 1)  # one unreliable window
    rows = [
        pd.DataFrame(
            {
                "asset_id": asset_id,
                "signal_id": 4,
                "time": s.index,
                "value_float": s.to_numpy(),
                "observation_window_id": window_id,
            }
        ),
        pd.DataFrame(  # another asset and signal, to prove the loader filters them out
            {
                "asset_id": "comp_a",
                "signal_id": 8,
                "time": s.index,
                "value_float": s.to_numpy() * 0.3,
                "observation_window_id": 1,
            }
        ),
    ]
    fact = pd.concat(rows, ignore_index=True)
    fact["signal_id"] = fact["signal_id"].astype("int32")
    fact["observation_window_id"] = fact["observation_window_id"].astype("int32")
    assets = pd.DataFrame(
        {
            "asset_id": [asset_id, "comp_a"],
            "asset_type": ["Electrical_GridImport", "CompressedAir"],
            "em_manufacturer": ["Weidmuller", "Weidmuller"],
            "em_model": ["EM220", "EM220"],
            "em_communication_protocol": ["modbus_tcp_ip"] * 2,
            "em_acquisition_pathway": ["direct_modbus_tcp"] * 2,
            "stream_start_utc": [s.index.min()] * 2,
            "stream_end_utc": [s.index.max()] * 2,
            "is_submeter": [False, True],
        }
    )
    events = pd.DataFrame(
        {
            "event_id": [1],
            "asset_id": ["comp_a"],
            "issue_type": ["reversed_ct_polarity"],
            "issue_detail": ["L2 Reversed CT Polarity"],
            "asset_stream_start": [s.index.min()],
            "asset_stream_end": [s.index.max()],
            "issue_start": [s.index.min()],
            "issue_end": [s.index.min() + pd.Timedelta(days=3)],
            "issue_persisted_to_stream_end": [False],
        }
    )
    tables = {
        "dim/dim_asset.parquet": assets,
        "dim/dim_signal_info.parquet": signals,
        "dim/dim_observation_window.parquet": windows,
        "fact/fact_data_quality_event.parquet": events,
        "fact/fact_energy_15m.parquet": fact,
    }
    for rel, df in tables.items():
        df.to_parquet(raw_dir / rel, index=False)
    return {rel: sha256_file(raw_dir / rel) for rel in tables}


def make_synthetic_project(root: Path, days: int = 70, seed: int = 0) -> Path:
    """Create a self-contained project folder (data + ``params.yaml``).

    The split dates, folds and grids are scaled down so the whole pipeline runs
    in well under a minute.

    Args:
        root: Empty or new folder.
        days: Length of the series (starts 2025-06-02, a Monday).
        seed: Noise seed.

    Returns:
        Path of the generated ``params.yaml``.
    """
    root = Path(root)
    start = pd.Timestamp("2025-06-02")
    digests = write_star_schema(
        root / "data/raw/industrial-energy", synthetic_series(str(start), days, seed)
    )
    end = start + pd.Timedelta(days=days)
    params = {
        "data": {
            "repo": "synthetic/local",
            "revision": "synthetic",
            "raw_dir": "data/raw/industrial-energy",
            "files": digests,
            "processed_path": "data/processed/target_15m.parquet",
            "features_dir": "data/features",
        },
        "target": {
            "asset_id": "mi_a",
            "signal_name": "energy_kwh_15m",
            "phase": "ALL",
            "freq": "15min",
        },
        "clean": {"min_kwh": 0.0, "max_kwh": 500.0, "require_reliable_window": True},
        "split": {
            "train_end": str(start + pd.Timedelta(days=int(days * 0.5)) - pd.Timedelta("15min")),
            "promotion_start": str(end - pd.Timedelta(days=int(days * 0.3))),
            "val_end": str(end - pd.Timedelta(days=int(days * 0.2)) - pd.Timedelta("15min")),
            "n_folds": 2,
        },
        "horizons": {"h1": 4, "d1": 96},
        "features": {
            "lags": [1, 2, 4, 96, 192, 672],
            "rolling_windows": [4, 16, 96],
            "holidays_country": "IE",
        },
        "models": {
            "random_state": 0,
            "linear_regression": {"grid": {"loss": ["squared"]}},
            "random_forest": {
                "grid": {"n_estimators": [20], "max_depth": [6], "min_samples_leaf": [5]}
            },
            "xgboost": {"grid": {"n_estimators": [50], "max_depth": [3], "learning_rate": [0.1]}},
        },
        "mlflow": {
            "tracking_uri": "sqlite:///mlflow.db",
            "artifact_root": "mlartifacts",
            "experiment": "synthetic",
            "registered_model_prefix": "synthetic-energy",
        },
        "registry": {"require_beats_baseline": True, "min_improvement_vs_production": 0.0},
        "monitoring": {"current_days": 7, "drift_share_alert": 0.5, "mae_degradation_alert": 0.25},
        "assistant": {
            "base_url": "http://localhost:11434",
            "models": ["qwen3.5:4b"],
            "timeout_s": 30,
        },
    }
    path = root / "params.yaml"
    path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    return path


if __name__ == "__main__":  # pragma: no cover
    import sys

    print(make_synthetic_project(Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic-project")))
