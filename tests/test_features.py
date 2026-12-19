"""Tests for row selection, feature engineering, input selection and preprocessing."""

from datetime import date

import joblib
import numpy as np
import pandas as pd
import pytest

from pyra.domain.feature_policy import FeaturePolicyViolation, model_inputs
from pyra.features.engineering import (
    add_engineered_features,
    cyclical_day_of_year,
    exclude_future_events,
    southern_hemisphere_flag,
)
from pyra.features.preprocessing import build_preprocessor


# --- Cyclical day of year ----------------------------------------------------

def _circle_distance(day_a: int, day_b: int) -> float:
    (sin_a, cos_a), (sin_b, cos_b) = (cyclical_day_of_year(pd.Series([d])) for d in (day_a, day_b))
    return float(np.hypot(sin_a - sin_b, cos_a - cos_b).iloc[0])


def test_31_december_is_next_to_1_january():
    assert _circle_distance(365, 1) < 0.02            # one day apart on the circle
    assert _circle_distance(1, 2) == pytest.approx(_circle_distance(365, 1), rel=1e-6)


def test_opposite_seasons_are_far_apart():
    assert _circle_distance(1, 183) > 1.99            # maximum distance on a unit circle is 2


def test_cyclical_values_lie_on_unit_circle():
    sin, cos = cyclical_day_of_year(pd.Series(range(1, 367)))
    assert np.allclose(sin**2 + cos**2, 1.0)


# --- Hemisphere and engineered frame -----------------------------------------

def test_southern_hemisphere_flag():
    assert southern_hemisphere_flag(pd.Series([-33.9, 0.0, 48.8])).tolist() == [1, 0, 0]


def test_add_engineered_features_replaces_day_of_year_and_keeps_input():
    raw = pd.DataFrame({"day_of_year": [1, 200], "latitude": [-30.0, 40.0], "longitude": [150.0, -120.0]})
    result = add_engineered_features(raw)
    assert "day_of_year" not in result and "day_of_year" in raw          # input untouched
    assert {"doy_sin", "doy_cos", "is_southern_hemisphere"} <= set(result)
    assert len(result) == len(raw)


# --- Future-dated events (decision D6) -----------------------------------------

def test_exclude_future_events_removes_the_8_events(real_dataset):
    filtered = exclude_future_events(real_dataset)
    assert len(real_dataset) - len(filtered) == 8
    assert filtered["date"].max() <= pd.Timestamp("2026-12-18")
    assert len(real_dataset) == 9277                                       # original untouched


def test_exclude_future_events_keeps_everything_with_late_cutoff(real_dataset):
    assert len(exclude_future_events(real_dataset, cutoff=date(2100, 1, 1))) == len(real_dataset)


# --- Input selection through the feature policy -------------------------------

def test_default_inputs_are_the_core_inputs():
    assert model_inputs() == ["day_of_year", "latitude", "longitude",
                              "continent", "climate_zone", "vegetation_type"]


def test_ablation_inputs_can_be_added():
    assert model_inputs(("drought_index",))[-1] == "drought_index"


@pytest.mark.parametrize("leaky", ["severity", "co2_emissions_tonnes", "burn_area_hectares", "year"])
def test_leaking_or_split_columns_are_refused(leaky):
    with pytest.raises(FeaturePolicyViolation):
        model_inputs((leaky,))


# --- Preprocessing pipeline ---------------------------------------------------

@pytest.fixture
def train_and_test(real_dataset):
    df = exclude_future_events(real_dataset)
    inputs = model_inputs()
    return df.loc[df["year"] <= 2020, inputs], df.loc[df["year"] >= 2023, inputs]


@pytest.mark.parametrize("family", ["linear", "tree"])
def test_output_is_numeric_without_missing_values(train_and_test, family):
    train, test = train_and_test
    pipeline = build_preprocessor(list(train.columns), family).fit(train)
    out = pipeline.transform(test)
    assert len(out) == len(test)
    assert out.notna().all().all()
    assert all(pd.api.types.is_numeric_dtype(out[c]) for c in out.columns)
    assert {"doy_sin", "doy_cos", "is_southern_hemisphere"} <= set(out.columns)


def test_linear_scaler_is_fitted_on_training_rows_only(train_and_test):
    train, test = train_and_test
    pipeline = build_preprocessor(list(train.columns), "linear").fit(train)
    scaler = pipeline.named_steps["encode"].named_transformers_["numeric"]
    lat_index = list(scaler.feature_names_in_).index("latitude")
    assert scaler.mean_[lat_index] == pytest.approx(train["latitude"].mean())
    assert scaler.mean_[lat_index] != pytest.approx(pd.concat([train, test])["latitude"].mean())


def test_tree_variant_does_not_scale(train_and_test):
    train, _ = train_and_test
    out = build_preprocessor(list(train.columns), "tree").fit_transform(train)
    assert out["latitude"].tolist() == train["latitude"].tolist()


def test_linear_variant_drops_one_category_per_column(train_and_test):
    train, _ = train_and_test
    n_linear = build_preprocessor(list(train.columns), "linear").fit_transform(train).shape[1]
    n_tree = build_preprocessor(list(train.columns), "tree").fit_transform(train).shape[1]
    assert n_tree - n_linear == 3                      # continent, climate_zone, vegetation_type


def test_unknown_category_does_not_crash(train_and_test):
    train, test = train_and_test
    pipeline = build_preprocessor(list(train.columns), "tree").fit(train)
    odd = test.head(1).copy()
    odd["vegetation_type"] = "Moon Dust"
    out = pipeline.transform(odd)
    assert out.filter(like="vegetation_type_").sum(axis=1).iloc[0] == 0


def test_fitted_pipeline_survives_save_and_load(train_and_test, tmp_path):
    train, test = train_and_test
    pipeline = build_preprocessor(list(train.columns), "linear").fit(train)
    joblib.dump(pipeline, tmp_path / "p.joblib")
    reloaded = joblib.load(tmp_path / "p.joblib")
    pd.testing.assert_frame_equal(pipeline.transform(test), reloaded.transform(test))


def test_invalid_model_family_is_refused():
    with pytest.raises(ValueError):
        build_preprocessor(["day_of_year", "latitude"], "neural")
