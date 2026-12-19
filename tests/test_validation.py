"""Tests for dataset validation and the feature policy."""

import pytest

from pyra import config
from pyra.data.validation import DataValidationError, EXPECTED_SCHEMA, validate_dataset
from pyra.domain import feature_policy


# --- Feature policy ----------------------------------------------------------

def test_every_expected_column_has_exactly_one_role():
    assert sorted(feature_policy.classified_columns()) == sorted(EXPECTED_SCHEMA)


def test_no_leakage_column_is_a_core_input():
    leaky = {"severity", "burn_area_km2", "fire_radiative_power_mw", "co2_emissions_tonnes",
             "evacuation_orders", "fire_duration_days", "climate_anomaly_year"}
    assert leaky.isdisjoint(feature_policy.CORE_INPUTS)


def test_role_of_unknown_column_raises():
    with pytest.raises(KeyError):
        feature_policy.role_of("not_a_column")


# --- Validation on the real data ---------------------------------------------

def test_real_dataset_has_no_errors(real_dataset):
    report = validate_dataset(real_dataset, sha256=config.EXPECTED_DATA_SHA256)
    assert report.is_valid, report.summary()


def test_real_dataset_reports_the_8_future_dated_events(real_dataset):
    report = validate_dataset(real_dataset)
    future = [w for w in report.warnings if w.check == "future_dated"]
    assert len(future) == 1 and future[0].message.startswith("8 events")


# --- Validation detects broken data ------------------------------------------

def _checks_that_failed(df):
    return {issue.check for issue in validate_dataset(df).errors}


def test_detects_missing_column(sample):
    assert "columns" in _checks_that_failed(sample.drop(columns=["latitude"]))


def test_detects_unclassified_new_column(sample):
    sample["secret_feature"] = 1
    assert "feature_policy" in _checks_that_failed(sample)


def test_detects_missing_values(sample):
    sample.loc[0, "vegetation_type"] = None
    assert "missing_values" in _checks_that_failed(sample)


def test_detects_out_of_range_latitude(sample):
    sample.loc[0, "latitude"] = 123.0
    assert "ranges" in _checks_that_failed(sample)


def test_detects_non_positive_target(sample):
    sample.loc[0, "burn_area_hectares"] = 0.0
    assert "ranges" in _checks_that_failed(sample)


def test_detects_duplicate_ids(sample):
    sample.loc[1, "event_id"] = sample.loc[0, "event_id"]
    assert "unique_ids" in _checks_that_failed(sample)


def test_detects_inconsistent_dates(sample):
    sample.loc[0, "month"] = (sample.loc[0, "month"] % 12) + 1
    assert "date_consistency" in _checks_that_failed(sample)


def test_detects_wrong_type(sample):
    sample["year"] = sample["year"].astype(str)
    assert "types" in _checks_that_failed(sample)


def test_checksum_mismatch_is_a_warning():
    report = validate_dataset(__import__("pandas").DataFrame(), sha256="0" * 64)
    assert any(w.check == "checksum" for w in report.warnings)


def test_raise_if_errors(sample):
    report = validate_dataset(sample.drop(columns=["latitude"]))
    with pytest.raises(DataValidationError):
        report.raise_if_errors()
