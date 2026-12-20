"""API tests with FastAPI's TestClient (no server needed). Skipped if no model is trained."""

import pytest
from fastapi.testclient import TestClient

from pyra.persistence.model_store import model_paths, serving_metadata_path

pytestmark = pytest.mark.skipif(
    not (model_paths()[0].is_file() and serving_metadata_path().is_file()),
    reason="no trained model: run python -m pyra.training.train",
)

ATTICA = {"date": "2026-08-10", "latitude": 37.79, "longitude": 23.11, "continent": "Europe",
          "climate_zone": "Mediterranean", "vegetation_type": "Maquis/Pine"}


@pytest.fixture(scope="module")
def client():
    from pyra.api.main import app
    with TestClient(app) as test_client:      # "with" runs the lifespan: the model is loaded once
        yield test_client


def test_health_reports_model_loaded(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info_exposes_card_and_quality(client):
    info = client.get("/model/info").json()
    assert info["model_version"] == "pyra_v1"
    assert set(info["inputs"]) == {"day_of_year", "latitude", "longitude", "continent", "climate_zone",
                                   "vegetation_type"}
    assert "severity" in info["excluded_columns"]
    assert "unseen years" in info["model_quality"]
    # The dashboard's validation table: every candidate and baseline, the selected model among them.
    models = {row["model"] for row in info["validation_comparison"]}
    assert info["selected_model"] in models and "Global log-mean" in models


def test_regions_lists_42_presets(client):
    regions = client.get("/regions").json()
    assert len(regions) == 42
    assert {"region_id", "latitude", "fire_months", "vegetation_type"} <= set(regions[0])


def test_predict_returns_estimate_inside_its_range(client):
    body = client.post("/predict", json=ATTICA).json()
    assert body["range"]["low_hectares"] < body["estimate_hectares"] < body["range"]["high_hectares"]
    assert body["inputs_used"]["day_of_year"] == 222
    assert body["warnings"] == []
    assert any("does not predict whether a fire will start" in text.lower() or "fire will start" in text
               for text in body["limitations"])


def test_date_and_day_of_year_give_the_same_answer(client):
    by_date = client.post("/predict", json=ATTICA).json()["estimate_hectares"]
    by_day = client.post("/predict", json={**{k: v for k, v in ATTICA.items() if k != "date"},
                                           "day_of_year": 222}).json()["estimate_hectares"]
    assert by_date == by_day


def test_region_shortcut_matches_raw_inputs(client):
    region = client.post("/predict/region", json={"region_id": "grc_att", "day_of_year": 222}).json()
    raw = client.post("/predict", json={**region["inputs_used"]}).json()
    assert region["estimate_hectares"] == raw["estimate_hectares"]
    assert region["region"]["region_name"] == "Attica"


def test_out_of_season_date_gives_a_warning(client):
    body = client.post("/predict/region", json={"region_id": "grc_att", "date": "2026-02-01"}).json()
    assert any("No fire was recorded" in warning for warning in body["warnings"])


def test_out_of_range_location_gives_a_warning(client):
    body = client.post("/predict", json={**ATTICA, "latitude": 80.0}).json()
    assert any("outside the training range" in warning for warning in body["warnings"])


@pytest.mark.parametrize("change", [
    {"continent": "Mars"},                 # unknown category → 422 from the predictor
    {"latitude": 200},                     # impossible value → 422 from Pydantic
    {"date": None},                        # neither date nor day_of_year
    {"day_of_year": 10},                   # both date and day_of_year
])
def test_invalid_requests_are_rejected(client, change):
    assert client.post("/predict", json={**ATTICA, **change}).status_code == 422


def test_unknown_region_is_404(client):
    assert client.post("/predict/region", json={"region_id": "nowhere", "day_of_year": 1}).status_code == 404


def test_cors_allows_the_dashboard(client):
    response = client.options("/predict", headers={"Origin": "http://localhost:3000",
                                                   "Access-Control-Request-Method": "POST"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
