"""
Feature engineering: turn raw columns into features a model can learn from.

Why this module exists
----------------------
Some raw columns are badly shaped for a model:

* `day_of_year` runs 1 → 365, so day 365 (31 Dec) looks far from day 1
  (1 Jan), although they are one day apart. Encoding it as a point on a
  circle, (sin, cos), puts them next to each other.
* The meaning of a date depends on the hemisphere (January is summer in
  Australia), so we add a hemisphere flag derived from latitude.

These functions are used INSIDE the saved sklearn pipeline (preprocessing.py),
so training and the API apply exactly the same code: no train/serve skew.

The module also holds the row filter for future-dated events (decision D6).
"""

import numpy as np
import pandas as pd

from pyra import config

DAYS_PER_YEAR = 365  # project specification: day_sin = sin(2π · day_of_year / 365)

ENGINEERED_FEATURES = ["doy_sin", "doy_cos", "is_southern_hemisphere"]


# --------------------------------------------------------------------------- #
# Row selection (decision D6)
# --------------------------------------------------------------------------- #
def exclude_future_events(df: pd.DataFrame, cutoff=config.EVENT_DATE_CUTOFF) -> pd.DataFrame:
    """
    Drop events dated after `cutoff`: they could not have been observed.

    Returns a new DataFrame; the input (and the CSV) are never modified.
    """
    keep = df["date"] <= pd.Timestamp(cutoff)
    return df.loc[keep].copy()


# --------------------------------------------------------------------------- #
# Column transformations
# --------------------------------------------------------------------------- #
def cyclical_day_of_year(day_of_year: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Map day 1..366 onto a circle so that 31 December sits next to 1 January."""
    angle = 2 * np.pi * day_of_year / DAYS_PER_YEAR
    return np.sin(angle), np.cos(angle)


def southern_hemisphere_flag(latitude: pd.Series) -> pd.Series:
    """1 for the Southern Hemisphere (latitude < 0), 0 otherwise."""
    return (latitude < 0).astype(int)


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy of X with `doy_sin`, `doy_cos` and `is_southern_hemisphere` added
    and `day_of_year` removed (replaced by its cyclical encoding).

    Used as the first step of every model pipeline.
    """
    X = X.copy()
    X["doy_sin"], X["doy_cos"] = cyclical_day_of_year(X["day_of_year"])
    X["is_southern_hemisphere"] = southern_hemisphere_flag(X["latitude"])
    return X.drop(columns=["day_of_year"])


def engineered_feature_names(_transformer, input_features) -> list[str]:
    """Column names after add_engineered_features (needed by sklearn's get_feature_names_out)."""
    kept = [name for name in input_features if name != "day_of_year"]
    return kept + ENGINEERED_FEATURES
