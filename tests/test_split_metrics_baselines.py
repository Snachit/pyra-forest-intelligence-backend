"""Tests for the chronological split, expanding-window folds, metrics, baselines and report helper."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from pyra.evaluation.metrics import regression_metrics
from pyra.evaluation.report import markdown_table
from pyra.training.baselines import GlobalBaseline, GroupBaseline
from pyra.training.dataset import load_modelling_dataset
from pyra.training.split import chronological_split, expanding_window_folds


@pytest.fixture(scope="module")
def modelling_data(real_dataset):  # real_dataset makes the module skip when the CSV is absent
    return load_modelling_dataset()


# --- Chronological split ------------------------------------------------------

def test_split_sizes_match_the_approved_plan(modelling_data):
    split = chronological_split(modelling_data)
    assert (len(split.train), len(split.validation), len(split.test)) == (6476, 953, 1840)


def test_every_row_in_exactly_one_set(modelling_data):
    split = chronological_split(modelling_data)
    ids = [set(part["event_id"]) for part in (split.train, split.validation, split.test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert set().union(*ids) == set(modelling_data["event_id"])


def test_sets_are_in_time_order(modelling_data):
    split = chronological_split(modelling_data)
    assert split.train["year"].max() < split.validation["year"].min()
    assert split.validation["year"].max() < split.test["year"].min()


def test_overlapping_ranges_are_refused(modelling_data):
    with pytest.raises(ValueError, match="overlap"):
        chronological_split(modelling_data, (2001, 2021), (2021, 2022), (2023, 2026))


def test_rows_outside_every_range_are_refused(modelling_data):
    with pytest.raises(ValueError, match="in no set"):
        chronological_split(modelling_data, (2002, 2020), (2021, 2022), (2023, 2026))


# --- Expanding-window folds ---------------------------------------------------

def test_folds_always_train_on_the_past():
    years = pd.Series([2001] * 3 + [2015] * 2 + [2016] * 2 + [2017] * 2)
    folds = expanding_window_folds(years, first_validation_year=2016)
    assert len(folds) == 2
    for train_index, validation_index in folds:
        assert years.iloc[train_index].max() < years.iloc[validation_index].min()
        assert years.iloc[validation_index].nunique() == 1


def test_real_folds_cover_2016_to_2020(modelling_data):
    train = chronological_split(modelling_data).train
    folds = expanding_window_folds(train["year"])
    assert [int(train["year"].iloc[v].iloc[0]) for _, v in folds] == [2016, 2017, 2018, 2019, 2020]


# --- Metrics ------------------------------------------------------------------

def test_perfect_prediction():
    y = np.array([10.0, 1_000.0, 100_000.0])
    m = regression_metrics(y, y)
    assert m["rmse_log"] == 0 and m["r2_log"] == 1 and m["within_factor_2"] == 1 and m["mae_ha"] == 0


def test_factor_of_two_errors_are_counted():
    y_true = np.array([999.0, 999.0, 999.0, 999.0])
    y_pred = np.array([999.0, 1_899.0, 2_999.0, 99_999.0])   # x1, x1.9, x3, x100 on the (1 + y) scale
    m = regression_metrics(y_true, y_pred)
    assert m["within_factor_2"] == 0.5
    assert m["within_factor_10"] == 0.75


def test_log_error_is_relative():
    small = regression_metrics([99.0, 99.0], [199.0, 199.0])["mae_log"]       # 100 → 200 on (1 + y)
    large = regression_metrics([99_999.0, 99_999.0], [199_999.0, 199_999.0])["mae_log"]
    assert small == pytest.approx(large) == pytest.approx(np.log(2))


def test_negative_prediction_is_refused():
    with pytest.raises(ValueError):
        regression_metrics([10.0], [-1.0])


# --- Baselines ----------------------------------------------------------------

def _toy():
    X = pd.DataFrame({"region_id": ["a", "a", "a", "b", "b"]})
    y = np.array([10.0, 20.0, 30.0, 1_000.0, 3_000.0])
    return X, y


def test_global_median():
    X, y = _toy()
    assert (GlobalBaseline("median").fit(X, y).predict(X.head(2)) == 30.0).all()


def test_global_log_mean_is_geometric_style_average():
    X, y = _toy()
    expected = np.expm1(np.log1p(y).mean())
    assert GlobalBaseline("log_mean").fit(X, y).predict(X.head(1))[0] == pytest.approx(expected)


def test_group_median_and_unseen_group_fallback():
    X, y = _toy()
    model = GroupBaseline("region_id", "median").fit(X, y)
    new = pd.DataFrame({"region_id": ["a", "b", "never_seen"]})
    assert model.predict(new).tolist() == [20.0, 2_000.0, 30.0]


def test_baselines_are_sklearn_compatible():
    X, y = _toy()
    for model in (GlobalBaseline(), GroupBaseline()):
        assert clone(model).fit(X, y).predict(X).shape == (5,)


def test_unknown_statistic_is_refused():
    X, y = _toy()
    with pytest.raises(ValueError):
        GlobalBaseline("mode").fit(X, y)


# --- Report helper --------------------------------------------------------------

def test_markdown_table():
    table = markdown_table(pd.DataFrame({"name": ["a"], "value": [1.5]}))
    assert table.splitlines() == ["| name | value |", "|---|---:|", "| a | 1.5 |"]
