"""
Chronological data splits.

Why this module exists
----------------------
PYRA must estimate fires in FUTURE seasons from PAST ones, so evaluation must
do the same: train on early years, validate and test on later years. A random
split would put fires from the same region and the same year on both sides.
They share conditions, so the score would be inflated.

Two tools:

1. `chronological_split()`: the three fixed sets (decision D8)
       train       2001-2020  fit models
       validation  2021-2022  choose between models
       test        2023-2026  touched ONCE, for the final report

2. `expanding_window_folds()`: cross-validation INSIDE the training years,
   used to tune hyperparameters without touching validation or test:
       fold 1: train 2001-2015 → validate 2016
       fold 2: train 2001-2016 → validate 2017
       ...
       fold 5: train 2001-2019 → validate 2020
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pyra import config

YearRange = tuple[int, int]


@dataclass(frozen=True)
class DataSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        """One row per set: years, number of events, share of anomaly-year events."""
        rows = []
        for name, part in (("train", self.train), ("validation", self.validation), ("test", self.test)):
            rows.append({
                "set": name,
                "years": f"{part['year'].min()}-{part['year'].max()}",
                "events": len(part),
                "share_of_events": round(len(part) / self._total(), 3),
                "anomaly_share": round(part["climate_anomaly_year"].mean(), 3),
                "median_burn_area_ha": round(part[config.TARGET_COLUMN].median(), 1),
            })
        return pd.DataFrame(rows)

    def _total(self) -> int:
        return len(self.train) + len(self.validation) + len(self.test)


def _check_ranges_do_not_overlap(*ranges: YearRange) -> None:
    ordered = sorted(ranges)
    for (_, end), (start, _) in zip(ordered, ordered[1:]):
        if start <= end:
            raise ValueError(f"Year ranges overlap: {ordered}")


def chronological_split(
    df: pd.DataFrame,
    train_years: YearRange = config.TRAIN_YEARS,
    validation_years: YearRange = config.VALIDATION_YEARS,
    test_years: YearRange = config.TEST_YEARS,
) -> DataSplit:
    """
    Split rows by `year` into train / validation / test.

    Raises:
        ValueError: ranges overlap, or some rows fall outside every range
            (no event may be silently dropped).
    """
    _check_ranges_do_not_overlap(train_years, validation_years, test_years)

    def rows_in(years: YearRange) -> pd.Series:
        return df["year"].between(*years)

    in_train, in_validation, in_test = rows_in(train_years), rows_in(validation_years), rows_in(test_years)
    unassigned = ~(in_train | in_validation | in_test)
    if unassigned.any():
        missing_years = sorted(df.loc[unassigned, "year"].unique().tolist())
        raise ValueError(f"{int(unassigned.sum())} rows from years {missing_years} are in no set")

    return DataSplit(train=df[in_train].copy(), validation=df[in_validation].copy(), test=df[in_test].copy())


def expanding_window_folds(
    years: pd.Series, first_validation_year: int = 2016, last_validation_year: int | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Time-ordered cross-validation folds, usable as `cv=` in sklearn's search tools.

    For each validation year Y: train on every year < Y, validate on Y.
    Returns positional indices (0..n-1) into `years`.
    """
    years = pd.Series(years).reset_index(drop=True)
    last_validation_year = last_validation_year or int(years.max())
    folds = []
    for year in range(first_validation_year, last_validation_year + 1):
        train_index = np.flatnonzero(years < year)
        validation_index = np.flatnonzero(years == year)
        if len(train_index) and len(validation_index):
            folds.append((train_index, validation_index))
    return folds
