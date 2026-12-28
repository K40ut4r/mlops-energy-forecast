"""Scikit-learn compatible estimators used by the training stage.

All estimators take a feature *DataFrame* (column names matter) so that the
baselines can read their lag column and every model logs the same signature
to MLflow.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def _fill(X: pd.DataFrame, columns: list[str], default: float) -> np.ndarray:
    """First non-empty value across ``columns``, then ``default``."""
    out = pd.Series(np.nan, index=X.index)
    for c in columns:
        if c in X:
            out = out.fillna(X[c])
    return out.fillna(default).to_numpy(dtype=float)


class ColumnForecaster(BaseEstimator, RegressorMixin):
    """Baseline that predicts one lag column (persistence or seasonal naive).

    Args:
        column: Feature to copy, e.g. ``lag_4`` (value one hour earlier).
        fallbacks: Columns used when ``column`` is empty, in order.
    """

    def __init__(self, column: str = "lag_4", fallbacks: tuple[str, ...] = ("roll_mean_96",)):
        self.column = column
        self.fallbacks = fallbacks

    def fit(self, X: pd.DataFrame, y: Any) -> "ColumnForecaster":
        """Remember the training mean as the last-resort fallback."""
        self.mean_ = float(np.mean(y))
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Copy the lag column."""
        return _fill(X, [self.column, *self.fallbacks], self.mean_)


class ResidualRegressor(BaseEstimator, RegressorMixin):
    """Learn the change from an anchor column instead of the level.

    Trees cannot extrapolate: after the September to October jump in load, a tree
    trained on levels keeps predicting September values. Predicting ``y - lag_h``
    lets the anchor carry the level and the model learn the shape.

    Args:
        estimator: Model fitted on the residual.
        anchor: Column the residual is taken from.
        fallbacks: Columns used when the anchor is empty.
    """

    def __init__(
        self,
        estimator: Any = None,
        anchor: str = "lag_4",
        fallbacks: tuple[str, ...] = ("roll_mean_96",),
    ):
        self.estimator = estimator
        self.anchor = anchor
        self.fallbacks = fallbacks

    def _base(self, X: pd.DataFrame) -> np.ndarray:
        return _fill(X, [self.anchor, *self.fallbacks], self.mean_)

    def fit(self, X: pd.DataFrame, y: Any) -> "ResidualRegressor":
        """Fit the inner estimator on ``y`` minus the anchor."""
        y = np.asarray(y, dtype=float)
        self.mean_ = float(y.mean())
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y - self._base(X))
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Anchor plus the predicted change."""
        return self._base(X) + np.asarray(self.estimator_.predict(X), dtype=float)


def make_estimator(family: str, h: int, params: dict[str, Any], random_state: int = 42) -> Any:
    """Build an unfitted estimator of one family.

    Args:
        family: ``persistence``, ``seasonal_naive``, ``linear_regression``,
            ``random_forest`` or ``xgboost``.
        h: Horizon in steps (sets the anchor lag).
        params: Hyper-parameters of this configuration.
        random_state: Seed for the stochastic models.

    Returns:
        An estimator with ``fit`` and ``predict`` on a feature DataFrame.
    """
    anchor = f"lag_{h}"
    if family == "persistence":
        return ColumnForecaster(column=anchor)
    if family == "seasonal_naive":
        return ColumnForecaster(column="lag_672", fallbacks=(anchor, "roll_mean_96"))
    if family == "linear_regression":
        reg = HuberRegressor(max_iter=1000) if params.get("loss") == "huber" else LinearRegression()
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), reg)
    if family == "random_forest":
        rf = RandomForestRegressor(n_jobs=-1, random_state=random_state, **params)
        inner: Pipeline = make_pipeline(SimpleImputer(strategy="median"), rf)
        return ResidualRegressor(inner, anchor=anchor)
    if family == "xgboost":
        xgb = XGBRegressor(n_jobs=-1, random_state=random_state, tree_method="hist", **params)
        return ResidualRegressor(xgb, anchor=anchor)
    raise ValueError(f"unknown model family {family!r}")


class BlendRegressor(BaseEstimator, RegressorMixin):
    """Weighted average of several forecasters (forecast combination).

    Combining a statistical baseline with a learned model is a classic way to get a
    forecast that is more robust than either part: the baseline is right when the
    week repeats, the model is right when it does not.

    Args:
        estimators: Unfitted members.
        weights: One weight per member; normalised to sum to 1.
    """

    def __init__(self, estimators: list[Any] | None = None, weights: list[float] | None = None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: pd.DataFrame, y: Any) -> "BlendRegressor":
        """Fit every member on the same data."""
        members = self.estimators or []
        if not members:
            raise ValueError("BlendRegressor needs at least one estimator")
        w = np.asarray(self.weights or [1.0] * len(members), dtype=float)
        if len(w) != len(members) or (w < 0).any() or w.sum() == 0:
            raise ValueError("weights must be non-negative, one per estimator")
        self.weights_ = w / w.sum()
        self.estimators_ = [clone(e).fit(X, y) for e in members]
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Weighted average of the members' predictions."""
        preds = np.column_stack([e.predict(X) for e in self.estimators_])
        return preds @ self.weights_
