"""
Behaviour tests of the SAVED model: does it act sensibly, whatever its score?

Metrics say how accurate a model is on average. These tests check properties
that must hold for ANY input, the way unit tests check code:
  - it always answers with a finite, non-negative area;
  - it is deterministic;
  - 31 December and 1 January give almost the same answer (cyclical date);
  - leaking values passed by mistake never influence a prediction;
  - its answers for every region stay inside the range of sizes seen in training;
  - the 80 % range always contains the estimate.

Skipped if no model has been trained.
"""

import numpy as np
import pandas as pd
import pytest

from pyra.persistence.model_store import model_paths, serving_metadata_path

pytestmark = pytest.mark.skipif(
    not (model_paths()[0].is_file() and serving_metadata_path().is_file()),
    reason="no trained model: run python -m pyra.training.train",
)


@pytest.fixture(scope="module")
def predictor():
    from pyra.inference.predictor import BurnAreaPredictor
    return BurnAreaPredictor()


def region_inputs(predictor, region_id, day):
    region = predictor.regions[region_id]
    return {"day_of_year": day, "latitude": region["latitude"], "longitude": region["longitude"],
            "continent": region["continent"], "climate_zone": region["climate_zone"],
            "vegetation_type": region["vegetation_type"]}


def test_every_region_and_day_gives_a_finite_positive_area(predictor):
    rows = pd.DataFrame([region_inputs(predictor, r, d) for r in predictor.regions for d in (1, 91, 182, 274, 365)])
    predictions = predictor.model.predict(rows[predictor.inputs])
    assert np.isfinite(predictions).all() and (predictions > 0).all()


def test_predictions_are_deterministic(predictor):
    inputs = region_inputs(predictor, "grc_att", 220)
    assert predictor.predict(inputs).estimate_ha == predictor.predict(inputs).estimate_ha


def test_new_year_continuity(predictor):
    dec_31 = predictor.predict(region_inputs(predictor, "aus_nsw", 365)).estimate_ha
    jan_1 = predictor.predict(region_inputs(predictor, "aus_nsw", 1)).estimate_ha
    assert abs(np.log(dec_31) - np.log(jan_1)) < 0.01


def test_leaking_values_never_influence_a_prediction(predictor):
    """
    Passing severity or emissions must not change the answer.
    - The predictor (used by the API) keeps only its 6 inputs: extra keys are ignored.
    - The raw pipeline goes further: it REFUSES unexpected columns instead of using them.
    """
    inputs = region_inputs(predictor, "us_ca", 230)
    leaky = {**inputs, "severity": "Extreme", "co2_emissions_tonnes": 1e9, "fire_duration_days": 120,
             "burn_area_hectares": 1e7}
    assert predictor.predict(leaky).estimate_ha == predictor.predict(inputs).estimate_ha
    with pytest.raises(ValueError, match="column names"):
        predictor.model.predict(pd.DataFrame([leaky]))


def test_region_estimates_stay_within_sizes_seen_in_training(predictor):
    estimates = [predictor.predict(region_inputs(predictor, r, 200)).estimate_ha for r in predictor.regions]
    assert 3.9 <= min(estimates) and max(estimates) <= 39_125_447


def test_range_always_contains_the_estimate(predictor):
    for region_id in predictor.regions:
        p = predictor.predict(region_inputs(predictor, region_id, 200))
        assert p.range_low_ha < p.estimate_ha < p.range_high_ha


def test_hemisphere_matters_for_the_same_date(predictor):
    """Same landscape and date, mirrored latitude: the model must not treat both hemispheres the same."""
    north = region_inputs(predictor, "aus_nsw", 15)
    south_estimate = predictor.predict(north).estimate_ha
    north["latitude"] = -north["latitude"]
    assert predictor.predict(north).estimate_ha != south_estimate
