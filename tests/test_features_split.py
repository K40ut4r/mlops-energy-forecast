"""Feature engineering and splitting: where the classic ML bugs live.

* Data leakage: a feature for window ``t`` must not change when any value at or
  after ``t - h + 1`` changes.
* Split: time series must be split chronologically; a shuffled split leaks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import FeatureConfig
from energy_forecast.features.build import (
    CALENDAR,
    build_features,
    calendar_features,
    feature_columns,
    lag_steps,
    make_supervised,
    warmup_steps,
)
from energy_forecast.models.split import chronological_split, walk_forward_folds

CFG = FeatureConfig(lags=[1, 2, 4, 96, 672], rolling_windows=[4, 16, 96], holidays_country="IE")


@pytest.mark.parametrize("h", [1, 4, 96])
def test_lags_never_shorter_than_horizon(h):
    assert min(lag_steps(h, CFG)) == h
    assert all(f"lag_{lag}" in feature_columns(h, CFG) for lag in lag_steps(h, CFG))


@pytest.mark.parametrize("h", [4, 96])
def test_no_leakage_from_future_values(series, h):
    """Changing every value from t - h + 1 onwards leaves the features of t unchanged."""
    t = series.index[3000]
    before = build_features(series, h, CFG).loc[t]
    tampered = series.copy()
    tampered[tampered.index > t - pd.Timedelta(minutes=15 * h)] = 9999.0
    after = build_features(tampered, h, CFG).loc[t]
    pd.testing.assert_series_equal(before, after)


@pytest.mark.parametrize("h", [4, 96])
def test_leakage_detector_is_not_vacuous(series, h):
    """Control: tampering with t - h *does* move the features, so the test above has teeth."""
    t = series.index[3000]
    before = build_features(series, h, CFG).loc[t]
    tampered = series.copy()
    tampered[t - pd.Timedelta(minutes=15 * h)] = 9999.0
    assert not build_features(tampered, h, CFG).loc[t].equals(before)


def test_supervised_table_target_is_the_series(series):
    table = make_supervised(series, 4, CFG)
    assert list(table.columns) == ["time", "y", *feature_columns(4, CFG)]
    merged = table.set_index("time")["y"]
    pd.testing.assert_series_equal(merged, series.loc[merged.index], check_names=False)
    assert table["time"].min() == series.index[warmup_steps(4, CFG)]
    assert table["y"].notna().all()


def test_supervised_drops_windows_without_target(series):
    s = series.copy()
    s.iloc[2000:2010] = np.nan
    table = make_supervised(s, 4, CFG)
    assert not table["time"].isin(s.index[2000:2010]).any()


def test_future_target_times_get_features_up_to_horizon(series):
    future = pd.date_range(series.index[-1] + pd.Timedelta("15min"), periods=96, freq="15min")
    X = build_features(series, 96, CFG, target_times=future)
    assert len(X) == 96 and X["lag_96"].notna().all()
    X4 = build_features(series, 4, CFG, target_times=future[:5])
    assert X4["lag_4"].iloc[:4].notna().all() and np.isnan(X4["lag_4"].iloc[4])


def test_calendar_marks_irish_holidays_and_weekends():
    t = pd.DatetimeIndex(["2025-12-25 10:00", "2025-12-27 10:00", "2025-12-29 10:00"])
    cal = calendar_features(t, "IE")
    assert list(cal.columns) == CALENDAR
    assert cal["is_holiday"].tolist() == [1, 0, 0]
    assert cal["is_weekend"].tolist() == [0, 1, 0]


def test_feature_config_rejects_non_positive_steps():
    with pytest.raises(ValueError):
        FeatureConfig(lags=[0, 4], rolling_windows=[4])


# ----------------------------------------------------------------- split
@pytest.fixture()
def table(series):
    return make_supervised(series, 4, CFG)


def test_split_is_chronological_and_disjoint(table):
    tr, va, te = chronological_split(table, pd.Timestamp("2025-06-20"), pd.Timestamp("2025-06-27"))
    assert tr["time"].max() < va["time"].min() and va["time"].max() < te["time"].min()
    assert len(tr) + len(va) + len(te) == len(table)


def test_split_rejects_bad_dates(table):
    with pytest.raises(ValueError):
        chronological_split(table, pd.Timestamp("2025-06-27"), pd.Timestamp("2025-06-20"))
    with pytest.raises(ValueError):
        chronological_split(table, pd.Timestamp("2025-06-20"), pd.Timestamp("2030-01-01"))


def test_shuffled_split_would_leak(table):
    """Why the split is never shuffled: a random split puts neighbours of every
    test window in the training set, and a lag-1 neighbour is almost the answer."""
    shuffled = table.sample(frac=1, random_state=0)
    test_times = set(shuffled["time"].iloc[: len(table) // 5])
    train_times = set(shuffled["time"].iloc[len(table) // 5 :])
    neighbours = sum((t - pd.Timedelta("15min")) in train_times for t in test_times)
    assert neighbours / len(test_times) > 0.7
    tr, _, te = chronological_split(table, pd.Timestamp("2025-06-20"), pd.Timestamp("2025-06-27"))
    assert tr["time"].max() < te["time"].min()


def test_walk_forward_folds_expand_and_never_look_ahead(table):
    folds = walk_forward_folds(table, pd.Timestamp("2025-06-20"), pd.Timestamp("2025-06-30"), 3)
    assert len(folds) == 3
    sizes = [len(tr) for tr, _ in folds]
    assert sizes == sorted(sizes)
    for tr, va in folds:
        assert tr["time"].max() < va["time"].min()
    with pytest.raises(ValueError):
        walk_forward_folds(table, pd.Timestamp("2025-06-20"), pd.Timestamp("2025-06-30"), 0)
