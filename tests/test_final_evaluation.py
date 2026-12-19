"""Tests for the final evaluation, the card update and the isolation of the experiments."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyra import config
from pyra.evaluation.final_evaluation import (MIN_GROUP_SIZE, ContaminatedTestSetError, bias_log,
                                              check_model_never_saw_test_years, metrics_by_group, subgroups)
from pyra.persistence.model_store import ModelNotFoundError, save_model, update_card

SRC = Path(__file__).resolve().parents[1] / "src"


def _card(last_year):
    return {"training_data": {"years": [2001, last_year]}}


def test_model_trained_before_test_years_is_accepted():
    check_model_never_saw_test_years(_card(config.TEST_YEARS[0] - 1))


def test_model_trained_on_test_years_is_refused():
    with pytest.raises(ContaminatedTestSetError):
        check_model_never_saw_test_years(_card(config.TEST_YEARS[0]))


def _fake_test_set(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        config.TARGET_COLUMN: np.expm1(rng.normal(9, 2, n)),
        "climate_anomaly_year": (np.arange(n) % 4 == 0).astype(int),
        "continent": np.where(np.arange(n) < n - 5, "Africa", "Tiny"),   # "Tiny" has 5 events
        "year": np.repeat([2023, 2024], n // 2),
    })


def test_subgroups_cover_everything_and_skip_tiny_groups():
    groups = subgroups(_fake_test_set())
    assert groups["All test events"].all()
    assert groups["Anomaly region-years"].sum() == 50
    assert "Continent: Tiny" not in groups                      # fewer than MIN_GROUP_SIZE
    assert all(mask.sum() >= MIN_GROUP_SIZE for mask in groups.values())


def test_bias_sign():
    y = np.array([1000.0, 1000.0])
    assert bias_log(y, y / 10) < 0 < bias_log(y, y * 10)
    assert bias_log(y, y) == 0


def test_metrics_by_group_has_one_row_per_group_and_predictor():
    test = _fake_test_set()
    predictions = {"PYRA model": np.full(len(test), 8000.0), "Baseline": np.full(len(test), 7000.0)}
    table = metrics_by_group(test, predictions)
    assert len(table) == 2 * len(subgroups(test))
    assert table.loc[table["group"] == "All test events", "n"].eq(len(test)).all()


def test_update_card_rewrites_card_but_not_the_model(tmp_path):
    save_model({"weights": [1, 2, 3]}, {"model_version": "x"}, version="x", models_dir=tmp_path)
    model_bytes = (tmp_path / "x.joblib").read_bytes()
    update_card({"model_version": "x", "test_evaluation": {"rows": 1}}, version="x", models_dir=tmp_path)
    assert json.loads((tmp_path / "x.model_card.json").read_text())["test_evaluation"] == {"rows": 1}
    assert (tmp_path / "x.joblib").read_bytes() == model_bytes


def test_update_card_needs_an_existing_card(tmp_path):
    with pytest.raises(ModelNotFoundError):
        update_card({}, version="missing", models_dir=tmp_path)


def test_production_code_never_imports_the_experiments():
    """experiments/ bypasses the feature policy on purpose; src/ must never depend on it."""
    import_line = re.compile(r"^\s*(from|import)\s+experiments\b", re.MULTILINE)
    offenders = [p for p in SRC.rglob("*.py") if import_line.search(p.read_text(encoding="utf-8"))]
    assert offenders == [], f"src/ mentions experiments: {offenders}"
