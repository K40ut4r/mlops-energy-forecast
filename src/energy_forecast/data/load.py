"""Read the target series out of the star schema without loading the 12 M-row fact table.

The fact table is filtered at the Parquet level on ``asset_id`` and ``signal_id``,
then joined with the observation-window dimension for the coverage flags.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from energy_forecast.config import TargetConfig

FACT = "fact/fact_energy_15m.parquet"
EVENTS = "fact/fact_data_quality_event.parquet"
SIGNALS = "dim/dim_signal_info.parquet"
WINDOWS = "dim/dim_observation_window.parquet"
ASSETS = "dim/dim_asset.parquet"

RAW_COLUMNS = [
    "asset_id",
    "signal_id",
    "time",
    "value_float",
    "observation_window_id",
    "data_coverage_pct",
    "reliable_coverage_pct",
    "is_reliable_window",
]


def resolve_signal_id(signals: pd.DataFrame, name: str, phase: str) -> int:
    """Find the ``signal_id`` of a (signal name, phase) pair.

    Args:
        signals: The ``dim_signal_info`` table.
        name: Signal name, for example ``energy_kwh_15m``.
        phase: ``L1``, ``L2``, ``L3`` or ``ALL``.

    Returns:
        The matching id.

    Raises:
        KeyError: The pair is not in the catalogue, or appears twice.
    """
    hit = signals[(signals["signal_name"] == name) & (signals["phase"] == phase)]
    if len(hit) != 1:
        raise KeyError(f"signal {name}/{phase} found {len(hit)} times in dim_signal_info")
    return int(hit["signal_id"].iloc[0])


def load_target_raw(raw_dir: Path, target: TargetConfig) -> pd.DataFrame:
    """Load the raw rows of the target series with their coverage flags.

    Args:
        raw_dir: Folder holding the ``dim/`` and ``fact/`` tables.
        target: Which asset, signal and phase to read.

    Returns:
        One row per 15-minute window, sorted by time, with :data:`RAW_COLUMNS`.
    """
    signals = pd.read_parquet(raw_dir / SIGNALS)
    sid = resolve_signal_id(signals, target.signal_name, target.phase)
    fact = pd.read_parquet(
        raw_dir / FACT,
        filters=[("asset_id", "==", target.asset_id), ("signal_id", "==", sid)],
    )
    windows = pd.read_parquet(raw_dir / WINDOWS)
    df = fact.merge(
        windows[
            [
                "observation_window_id",
                "data_coverage_pct",
                "reliable_coverage_pct",
                "is_reliable_window",
            ]
        ],
        on="observation_window_id",
        how="left",
    )
    df["time"] = pd.to_datetime(df["time"])
    return df[RAW_COLUMNS].sort_values("time").reset_index(drop=True)


def load_events(raw_dir: Path, asset_id: str) -> pd.DataFrame:
    """Load the documented instrumentation faults of one asset.

    Args:
        raw_dir: Folder holding the tables.
        asset_id: Asset to keep.

    Returns:
        The matching rows of ``fact_data_quality_event`` (possibly empty).
    """
    ev = pd.read_parquet(raw_dir / EVENTS)
    return ev[ev["asset_id"] == asset_id].reset_index(drop=True)


def load_assets(raw_dir: Path) -> pd.DataFrame:
    """Load the asset dimension (43 meters)."""
    return pd.read_parquet(raw_dir / ASSETS)
