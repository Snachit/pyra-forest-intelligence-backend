"""
Request and response shapes of the API (Pydantic).

Pydantic validates every request BEFORE it reaches the model: wrong types,
missing fields or impossible values (latitude 200, day 400) are rejected with
a 422 error that says which field is wrong. Category values are checked
against the model card afterwards (they depend on the trained model).
"""

from datetime import date as Date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyra.inference.predictor import day_of_year


class _WhenMixin(BaseModel):
    """Give EITHER a date OR a day of the year (1–366)."""

    date: Optional[Date] = Field(None, description="Date of the hypothetical ignition (YYYY-MM-DD).")
    day_of_year: Optional[int] = Field(None, ge=1, le=366, description="Alternative to date: 1 = 1 January.")

    @model_validator(mode="after")
    def exactly_one_of_date_or_day(self):
        if (self.date is None) == (self.day_of_year is None):
            raise ValueError("give exactly one of 'date' or 'day_of_year'")
        return self

    def resolved_day_of_year(self) -> int:
        return self.day_of_year if self.day_of_year is not None else day_of_year(self.date)


class PredictRequest(_WhenMixin):
    """The six raw inputs of the model (date or day of year counts as one)."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "date": "2026-08-10", "latitude": 38.0, "longitude": 23.7,
        "continent": "Europe", "climate_zone": "Mediterranean", "vegetation_type": "Maquis/Pine"}})

    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    continent: str
    climate_zone: str
    vegetation_type: str


class RegionPredictRequest(_WhenMixin):
    """Shortcut: a region id (see GET /regions) and a date; the landscape is filled in."""

    model_config = ConfigDict(json_schema_extra={"example": {"region_id": "aus_nsw", "date": "2027-01-15"}})

    region_id: str


class EstimateRange(BaseModel):
    low_hectares: float
    high_hectares: float
    coverage: float = Field(..., description="Share of validation-year fires that fell inside such a range.")
    meaning: str


class PredictionResponse(BaseModel):
    estimate_hectares: float = Field(..., description="Typical (median-type) burned area if a fire starts.")
    range: EstimateRange
    inputs_used: dict
    region: Optional[dict] = None
    warnings: list[str]
    model_version: str
    model_quality: str
    limitations: list[str]
