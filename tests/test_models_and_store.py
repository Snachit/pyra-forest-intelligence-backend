"""Tests for candidate models, tuning/selection logic, significance testing and the model store."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor

from pyra import config
from pyra.domain.feature_policy import model_inputs
from pyra.evaluation.significance import bootstrap_rmse_log_difference, region_year_groups
from pyra.persistence.model_store import ModelNotFoundError, load_model, save_model
from pyra.training.dataset import load_modelling_dataset
from pyra.training.models import Candidate, build_model, candidate_models, from_log, to_log
from pyra.training.split import chronological_split
from pyra.training.train import rmse_log, select, tune


# --- Target transform -----------------------------------------------------------

def test_log_transform_round_trip():
    areas = np.array([0.0, 3.9, 7_790.0, 39_125_447.3])
    assert np.allclose(from_log(to_log(areas)), areas)


def test_back_transform_never_returns_negative_area():
    assert (from_log(np.array([-3.0, -0.1])) == 0).all()


# --- Candidates -------------------------------------------------------------------

def test_three_candidates_with_prefixed_grids():
    candidates = candidate_models()
    assert [c.name for c in candidates] == ["ridge", "random_forest", "xgboost"]
    for candidate in candidates:
        assert candidate.search_grid()
        assert all(key.startswith("regressor__model__") for key in candidate.search_grid())


@pytest.fixture(scope="module")
def split(real_dataset):
    return chronological_split(load_modelling_dataset())


@pytest.mark.parametrize("candidate", candidate_models(), ids=lambda c: c.name)
def test_every_candidate_fits_and_predicts_hectares(split, candidate):
    inputs = model_inputs()
    model = build_model(candidate, inputs)
    assert isinstance(model, TransformedTargetRegressor)
    sample = split.train.sample(800, random_state=0)
    predictions = model.fit(sample[inputs], sample[config.TARGET_COLUMN]).predict(split.validation[inputs])
    assert predictions.shape == (len(split.validation),)
    assert (predictions >= 0).all()


def test_tune_uses_only_training_years_and_refits(split):
    small = Candidate("ridge", "linear", candidate_models()[0].estimator, {"model__alpha": [1.0, 10.0]})
    search = tune(small, split.train, model_inputs())
    assert len(search.cv_results_["params"]) == 2
    assert search.n_splits_ == 5                       # the 5 expanding-window folds
    assert hasattr(search, "best_estimator_")


def test_rmse_log_matches_definition():
    assert rmse_log(np.array([99.0, 999.0]), np.array([99.0, 999.0])) == 0
    assert rmse_log(np.array([99.0]), np.array([199.0])) == pytest.approx(np.log(2))


# --- Significance -------------------------------------------------------------------

def _toy_events(n_groups=40, per_group=10, seed=1):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"g{i}" for i in range(n_groups)], per_group)
    y = np.expm1(rng.normal(9, 2, size=len(groups)))
    return y, groups


def test_identical_predictions_have_zero_difference():
    y, groups = _toy_events()
    reference = np.full(len(y), np.median(y))
    result = bootstrap_rmse_log_difference(y, reference, reference, groups, n_resamples=200)
    assert result["difference"] == 0 and result["ci_low"] == 0 and result["ci_high"] == 0


def test_clearly_better_model_has_interval_below_zero():
    y, groups = _toy_events()
    reference = np.full(len(y), np.median(y))
    near_perfect = y * 1.05
    result = bootstrap_rmse_log_difference(y, near_perfect, reference, groups, n_resamples=500)
    assert result["ci_high"] < 0 and result["share_model_better"] == 1.0
    assert result["clusters"] == 40


def test_region_year_groups():
    df = pd.DataFrame({"region_id": ["a", "a"], "year": [2021, 2022]})
    assert region_year_groups(df).tolist() == ["a|2021", "a|2022"]


# --- Selection rule --------------------------------------------------------------------

def _comparison(ci_high):
    return pd.DataFrame([
        {"model": "ridge", "kind": "candidate", "rmse_log": 2.00, "diff_vs_best_baseline": -0.04,
         "diff_ci_low": -0.08, "diff_ci_high": ci_high},
        {"model": "Global log-mean", "kind": "baseline", "rmse_log": 2.04, "diff_vs_best_baseline": np.nan,
         "diff_ci_low": np.nan, "diff_ci_high": np.nan},
    ])


def test_better_score_without_significance_does_not_count():
    assert select(_comparison(ci_high=0.01))["beats_best_baseline"] is False


def test_significant_improvement_counts():
    selection = select(_comparison(ci_high=-0.01))
    assert selection["beats_best_baseline"] is True and selection["selected_model"] == "ridge"


# --- Model store ------------------------------------------------------------------------

def test_save_and_load_round_trip(tmp_path, split):
    inputs = model_inputs()
    model = build_model(candidate_models()[0], inputs).fit(split.train[inputs], split.train[config.TARGET_COLUMN])
    card = {"model_version": "test", "environment": {"scikit-learn": __import__("sklearn").__version__}}
    save_model(model, card, version="test", models_dir=tmp_path)
    reloaded, reloaded_card = load_model("test", models_dir=tmp_path)
    assert reloaded_card == card
    assert np.allclose(reloaded.predict(split.validation[inputs]), model.predict(split.validation[inputs]))
    assert json.loads((tmp_path / "test.model_card.json").read_text())["model_version"] == "test"


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="python -m pyra.training.train"):
        load_model("nope", models_dir=tmp_path)


def test_version_mismatch_warns(tmp_path):
    save_model({"dummy": True}, {"environment": {"scikit-learn": "0.0.1"}}, version="old", models_dir=tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_model("old", models_dir=tmp_path)
    assert any("scikit-learn 0.0.1" in str(w.message) for w in caught)
