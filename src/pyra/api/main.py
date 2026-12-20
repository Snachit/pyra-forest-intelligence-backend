"""
FastAPI application: the presentation layer.

It only translates HTTP ↔ Python. The prediction logic lives in
pyra.inference.predictor; the model is loaded ONCE at startup (lifespan),
not on every request.

Endpoints
    GET  /              basic information
    GET  /health        liveness + whether a model is loaded
    GET  /model/info    what the model is, what it was trained on, how good it is
    GET  /regions       the 42 regions with their landscape (for the dashboard)
    POST /predict       six raw inputs → estimate
    POST /predict/region region_id + date → estimate

Run locally:
    .venv/bin/uvicorn pyra.api.main:app --reload      → http://127.0.0.1:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pyra import __version__, config
from pyra.api.schemas import EstimateRange, PredictionResponse, PredictRequest, RegionPredictRequest
from pyra.inference.predictor import BurnAreaPredictor, Prediction, UnknownCategoryError, UnknownRegionError
from pyra.persistence.model_store import ModelNotFoundError

logger = logging.getLogger("pyra.api")
state: dict = {"predictor": None, "load_error": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the model once. If it is missing, the API still starts (health works) and explains why."""
    try:
        state["predictor"] = BurnAreaPredictor()
        logger.info("Model %s loaded", state["predictor"].card["model_version"])
    except ModelNotFoundError as error:
        state["load_error"] = str(error)
        logger.warning("No model loaded: %s", error)
    yield
    state["predictor"] = None


app = FastAPI(
    title="PYRA — Forest Intelligence API",
    version=__version__,
    lifespan=lifespan,
    description=(
        "Estimates wildfire burned area **conditional on a fire occurring**. "
        "It does not predict whether a fire will start. "
        "Trained on a dataset of unverified, likely synthetic origin: a methodological demonstration, "
        "not an operational forecast."
    ),
)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["*"])


def predictor() -> BurnAreaPredictor:
    if state["predictor"] is None:
        raise HTTPException(status_code=503, detail=state["load_error"] or "Model not loaded.")
    return state["predictor"]


def model_quality(card: dict) -> str:
    test = card.get("test_evaluation")
    if not test:
        return "Not yet evaluated on the test years."
    low, high = test["difference_95ci"]
    verdict = "slightly better than" if test["beats_baseline"] else "not better than"
    return (f"On unseen years {test['years'][0]}–{test['years'][1]} the model is {verdict} predicting one "
            f"typical size for every fire (rmse_log difference {test['difference_rmse_log']:+.3f}, "
            f"95 % CI [{low:+.3f}, {high:+.3f}]); it explains {test['model']['r2_log']:.1%} of the variance "
            "of log burned area.")


def to_response(p: Prediction, service: BurnAreaPredictor, region: dict | None = None) -> PredictionResponse:
    coverage = p.range_coverage
    return PredictionResponse(
        estimate_hectares=round(p.estimate_ha, 1),
        range=EstimateRange(
            low_hectares=round(p.range_low_ha, 1), high_hectares=round(p.range_high_ha, 1), coverage=coverage,
            meaning=(f"{coverage:.0%} of fires in the validation years ended up between these two values "
                     "relative to their estimate.")),
        inputs_used=p.inputs,
        region=region,
        warnings=p.warnings,
        model_version=service.card["model_version"],
        model_quality=model_quality(service.card),
        limitations=service.card["limitations"],
    )


# --------------------------------------------------------------------------- #
@app.get("/")
def root() -> dict:
    """Basic information about the API."""
    return {"name": "PYRA — Forest Intelligence API", "version": __version__, "docs": "/docs"}


@app.get("/health")
def health() -> dict:
    """Liveness check used by Docker and the dashboard."""
    return {"status": "ok", "model_loaded": state["predictor"] is not None}


@app.get("/model/info")
def model_info() -> dict:
    """What the model is, what it uses (and why), what it excludes, and how good it is."""
    card = predictor().card
    keys = ("model_version", "created_at", "task", "intended_use", "limitations", "selected_model",
            "hyperparameters", "target", "inputs", "input_schema", "excluded_columns", "training_data",
            "selection", "validation_comparison", "test_evaluation", "environment")
    return {**{k: card.get(k) for k in keys}, "model_quality": model_quality(card),
            "uncertainty_interval": predictor().serving["interval"]}


@app.get("/regions")
def regions() -> list[dict]:
    """The 42 regions: landscape, typical location and months with recorded fires."""
    return predictor().serving["regions"]


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictRequest) -> PredictionResponse:
    """Estimate burned area from the six raw inputs."""
    service = predictor()
    inputs = request.model_dump(exclude={"date", "day_of_year"})
    inputs["day_of_year"] = request.resolved_day_of_year()
    try:
        return to_response(service.predict(inputs), service)
    except UnknownCategoryError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/predict/region", response_model=PredictionResponse)
def predict_region(request: RegionPredictRequest) -> PredictionResponse:
    """Estimate burned area for one of the 42 regions on a given date."""
    service = predictor()
    try:
        prediction, region = service.predict_for_region(request.region_id, request.resolved_day_of_year())
    except UnknownRegionError as error:
        raise HTTPException(status_code=404, detail=f"Unknown region_id {request.region_id!r}; "
                                                    "see GET /regions.") from error
    return to_response(prediction, service, region)
