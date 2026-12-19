"""
Baseline models: the simplest possible predictions, which every real model must beat.

Why this module exists
----------------------
A metric means nothing on its own. "R² = 0.10" could be good or useless. A
baseline answers: "how well can you do with no machine learning at all?"

    GlobalBaseline   one constant for every event, learned from the training years
    GroupBaseline    one constant per group (default: per region); a region never
                     seen in training gets the global constant

Two choices of constant (`statistic`):
    "median"     the median burned area: the most natural "typical fire"
    "log_mean"   the mean of log1p(area), converted back to hectares. This is exactly
                 what a model trained with squared error on the log scale predicts
                 when it learns nothing, so it is the fair zero point for r2_log.

If Ridge, Random Forest or XGBoost cannot beat the per-region baseline, they
add nothing. That would be an honest and important result.

Both are scikit-learn estimators (fit / predict), so they go through exactly
the same evaluation code as the real models. Inputs and outputs are in hectares.
"""

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

Statistic = Literal["median", "log_mean"]


def _typical_value(areas_ha: pd.Series, statistic: Statistic) -> float:
    if statistic == "median":
        return float(areas_ha.median())
    if statistic == "log_mean":
        return float(np.expm1(np.log1p(areas_ha).mean()))
    raise ValueError(f"statistic must be 'median' or 'log_mean', got {statistic!r}")


class GlobalBaseline(RegressorMixin, BaseEstimator):
    """Predict one training-set constant for every event."""

    def __init__(self, statistic: Statistic = "median"):
        self.statistic = statistic

    def fit(self, X: pd.DataFrame, y) -> "GlobalBaseline":
        self.value_ = _typical_value(pd.Series(np.asarray(y, dtype=float)), self.statistic)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value_)


class GroupBaseline(RegressorMixin, BaseEstimator):
    """Predict the training-set constant of the event's group (default: its region)."""

    def __init__(self, group_column: str = "region_id", statistic: Statistic = "median"):
        self.group_column = group_column
        self.statistic = statistic

    def fit(self, X: pd.DataFrame, y) -> "GroupBaseline":
        target = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.group_values_ = {group: _typical_value(values, self.statistic)
                              for group, values in target.groupby(X[self.group_column])}
        self.global_value_ = _typical_value(target, self.statistic)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.group_column].map(self.group_values_).fillna(self.global_value_).to_numpy(float)
