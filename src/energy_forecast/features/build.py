"""Supervised features for a direct forecast ``h`` steps ahead.

For a target window ``t`` and horizon ``h``, every value-based feature is computed
from windows at ``t - h`` or earlier: lags of at least ``h`` steps, and rolling
statistics of the series shifted by ``h``. Calendar features describe ``t`` itself,
which is known in advance. This is what makes the table leakage-free, and
``tests/test_features.py`` checks it by changing future values and asserting that
no feature moves.

One model per horizon can forecast every window up to ``h`` steps after the last
observation, so the day-ahead model (``h = 96``) produces a full 24-hour curve.
"""

from __future__ import annotations

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

from energy_forecast.config import FeatureConfig

CALENDAR = ["hour", "tod_sin", "tod_cos", "dow", "dow_sin", "dow_cos", "is_weekend", "is_holiday"]


def lag_steps(h: int, cfg: FeatureConfig) -> list[int]:
    """Lags available to a model ``h`` steps ahead.

    Args:
        h: Horizon in steps.
        cfg: Feature settings.

    Returns:
        Sorted lags, all ``>= h``.
    """
    return sorted({h, h + 1, h + 2} | {lag for lag in cfg.lags if lag >= h})


def feature_columns(h: int, cfg: FeatureConfig) -> list[str]:
    """Names of the model inputs for one horizon, in a fixed order."""
    lags = [f"lag_{lag}" for lag in lag_steps(h, cfg)]
    rolls = [f"roll_mean_{w}" for w in cfg.rolling_windows]
    stds = [f"roll_std_{w}" for w in cfg.rolling_windows if w >= 16]
    return [*lags, *rolls, *stds, "trend_1", *CALENDAR]


def warmup_steps(h: int, cfg: FeatureConfig) -> int:
    """Number of leading windows without a full feature history."""
    return max(max(lag_steps(h, cfg)), h + max(cfg.rolling_windows))


@lru_cache(maxsize=8)
def _holiday_dates(country: str, years: tuple[int, ...]) -> frozenset:
    return frozenset(holidays.country_holidays(country, years=list(years)).keys())


def calendar_features(times: pd.DatetimeIndex, country: str) -> pd.DataFrame:
    """Features of the target window that are known in advance.

    Args:
        times: Window start times (UTC).
        country: ISO code for public holidays.

    Returns:
        One row per time with :data:`CALENDAR` columns.
    """
    minutes = times.hour * 60 + times.minute
    dow = times.dayofweek
    days = _holiday_dates(country, tuple(sorted(set(times.year))))
    return pd.DataFrame(
        {
            "hour": times.hour,
            "tod_sin": np.sin(2 * np.pi * minutes / 1440),
            "tod_cos": np.cos(2 * np.pi * minutes / 1440),
            "dow": dow,
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "is_weekend": (dow >= 5).astype(int),
            "is_holiday": pd.Index(times.date).isin(days).astype(int),
        },
        index=times,
    )


def build_features(
    series: pd.Series,
    h: int,
    cfg: FeatureConfig,
    target_times: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Compute the feature table of one horizon.

    Args:
        series: Regular 15-minute series of kWh (empty values allowed), indexed by time.
        h: Horizon in steps.
        cfg: Feature settings.
        target_times: Windows to compute features for. They may lie up to ``h`` steps
            after the last observation. Defaults to every window of ``series``.

    Returns:
        Frame indexed by target time with :func:`feature_columns` (``y`` is not included).
    """
    s = series.astype(float).sort_index()
    if target_times is not None:
        freq = pd.infer_freq(pd.DatetimeIndex(s.index[:10])) or "15min"
        full = pd.date_range(s.index.min(), max(s.index.max(), target_times.max()), freq=freq)
        s = s.reindex(full)
    s.index.name = "time"
    past = s.shift(h)

    cols: dict[str, pd.Series] = {}
    for lag in lag_steps(h, cfg):
        cols[f"lag_{lag}"] = s.shift(lag)
    for w in cfg.rolling_windows:
        cols[f"roll_mean_{w}"] = past.rolling(w, min_periods=max(1, w // 2)).mean()
    for w in cfg.rolling_windows:
        if w >= 16:
            cols[f"roll_std_{w}"] = past.rolling(w, min_periods=max(2, w // 2)).std()
    cols["trend_1"] = s.shift(h) - s.shift(h + 1)

    feats = pd.DataFrame(cols, index=s.index)
    feats = feats.join(calendar_features(pd.DatetimeIndex(s.index), cfg.holidays_country))
    feats = feats[feature_columns(h, cfg)]
    return feats if target_times is None else feats.loc[target_times]


def make_supervised(series: pd.Series, h: int, cfg: FeatureConfig) -> pd.DataFrame:
    """Build the training table: features, the target ``y`` and a ``time`` column.

    Warm-up windows and windows without a usable target are dropped.

    Args:
        series: Cleaned regular series.
        h: Horizon in steps.
        cfg: Feature settings.

    Returns:
        Columns ``time``, ``y`` and the features, sorted by time.
    """
    feats = build_features(series, h, cfg)
    feats.insert(0, "y", series.astype(float))
    feats = feats.iloc[warmup_steps(h, cfg) :]
    feats = feats[feats["y"].notna()]
    return feats.reset_index().rename(columns={"index": "time"})
