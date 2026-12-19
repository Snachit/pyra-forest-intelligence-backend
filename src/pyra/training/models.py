"""
Candidate models: what is trained, with which preprocessing and which hyperparameters.

Every candidate becomes ONE scikit-learn object:

    TransformedTargetRegressor(            ← trains on log1p(area), predicts hectares
        Pipeline(
            preprocess  ← build_preprocessor(...)  (engineer → scale / one-hot)
            model       ← Ridge | RandomForest | XGBoost
        )
    )

Saving this single object saves everything needed to predict: the API gives it
raw inputs and receives hectares. Nothing can be forgotten or done differently
at prediction time.

Candidates (decision of step 3: Ridge instead of plain LinearRegression,
because the one-hot columns have exact linear dependencies; Ridge's small
penalty makes the coefficients unique):

    ridge          linear baseline model; interpretable
    random_forest  many deep decision trees averaged; captures interactions
    xgboost        trees built one after another, each correcting the last

The hyperparameter grids are deliberately small: about 6,500 training rows and
a weak signal do not justify a large search, and every combination is
evaluated 5 times (one per expanding-window fold).
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from pyra import config
from pyra.features.preprocessing import ModelFamily, build_preprocessor


# --------------------------------------------------------------------------- #
# Target transformation (decision D9). Module-level functions so that the saved
# model can be reloaded (joblib stores a reference to them, not their code).
# --------------------------------------------------------------------------- #
def to_log(area_ha):
    """Hectares → log1p(hectares): the scale the models learn on."""
    return np.log1p(area_ha)


def from_log(log_area):
    """log1p(hectares) → hectares. Negative log values are clipped so areas are never < 0."""
    return np.expm1(np.maximum(log_area, 0.0))


# --------------------------------------------------------------------------- #
# Candidates
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    name: str
    family: ModelFamily              # which preprocessing variant it needs
    estimator: object                # unfitted sklearn-compatible regressor
    param_grid: dict = field(default_factory=dict)  # keys use the "model__" prefix

    def search_grid(self) -> dict:
        """Grid with the prefix needed inside TransformedTargetRegressor(Pipeline(...))."""
        return {f"regressor__{key}": values for key, values in self.param_grid.items()}


def candidate_models(seed: int = config.RANDOM_SEED) -> list[Candidate]:
    return [
        Candidate(
            name="ridge",
            family="linear",
            estimator=Ridge(),
            param_grid={"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        ),
        Candidate(
            name="random_forest",
            family="tree",
            # n_jobs=1: the grid search already runs folds in parallel (no nested parallelism)
            estimator=RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1),
            param_grid={
                "model__min_samples_leaf": [10, 50, 200],   # larger leaves = smoother, less overfitting
                "model__max_features": ["sqrt", 0.5],         # features tried at each split
            },
        ),
        Candidate(
            name="xgboost",
            family="tree",
            estimator=XGBRegressor(
                n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                random_state=seed, n_jobs=1, tree_method="hist",
            ),
            param_grid={
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [2, 4, 6],
                "model__min_child_weight": [10, 50],
            },
        ),
    ]


def build_model(candidate: Candidate, input_columns: list[str]) -> TransformedTargetRegressor:
    """Assemble preprocessing + estimator + log target into one unfitted object."""
    pipeline = Pipeline([
        ("preprocess", build_preprocessor(input_columns, candidate.family)),
        ("model", candidate.estimator),
    ])
    return TransformedTargetRegressor(regressor=pipeline, func=to_log, inverse_func=from_log,
                                      check_inverse=False)
