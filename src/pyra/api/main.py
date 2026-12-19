"""
FastAPI application (skeleton).

Only the informational endpoints exist for now, so the Docker image can be
built and health-checked. `/model/info` and `/predict` are added in step 7,
once a trained model exists.

Run locally:
    .venv/bin/uvicorn pyra.api.main:app --reload
"""

from fastapi import FastAPI

from pyra import __version__

app = FastAPI(
    title="PYRA — Forest Intelligence API",
    version=__version__,
    description=(
        "Estimates wildfire burned area conditional on a fire occurring. "
        "It does not predict whether a fire will start. "
        "Trained on a dataset of unverified, likely synthetic origin."
    ),
)


@app.get("/")
def root() -> dict:
    """Basic information about the API."""
    return {"name": "PYRA — Forest Intelligence API", "version": __version__, "docs": "/docs"}


@app.get("/health")
def health() -> dict:
    """Liveness check used by Docker and the dashboard."""
    return {"status": "ok"}
