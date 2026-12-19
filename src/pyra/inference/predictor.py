"""
The prediction use case, independent of FastAPI.

Why this module exists
----------------------
The API layer should only translate HTTP ↔ Python. Everything about HOW a
prediction is made lives here, so it can be tested without a web server and
reused by a CLI, a notebook or a batch job:

    inputs (6 raw values)
      └─► checks: categories known? values inside what the model has seen?
      └─► saved pipeline: sin/cos + hemisphere → scale / one-hot → Ridge → expm1
      └─► estimate in hectares + 80 % range + warnings + limitations

The saved pipeline does ALL the feature engineering, exactly as in training,
so there is no second copy of the preprocessing logic here (no train/serve skew).
"""

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from pyra.persistence.model_store import DEFAULT_VERSION, load_model, load_serving_metadata

DAYS_IN_YEAR = 366


class UnknownCategoryError(ValueError):
    """A categorical input is not one the model was trained on."""


class UnknownRegionError(KeyError):
    """The region_id is not one of the 42 regions in the data."""


@dataclass
class Prediction:
    estimate_ha: float
    range_low_ha: float
    range_high_ha: float
    range_coverage: float
    inputs: dict
    warnings: list[str] = field(default_factory=list)


def day_of_year(when: date) -> int:
    return when.timetuple().tm_yday


class BurnAreaPredictor:
    """Loads the model once; answers many predictions."""

    def __init__(self, version: str = DEFAULT_VERSION):
        self.model, self.card = load_model(version)
        self.serving = load_serving_metadata(version)
        self.inputs = list(self.card["inputs"])
        self.schema = self.card["input_schema"]
        self.regions = {r["region_id"]: r for r in self.serving["regions"]}
        self._known_landscapes = {(r["continent"], r["climate_zone"], r["vegetation_type"])
                                  for r in self.serving["regions"]}

    # ------------------------------------------------------------------ #
    def predict(self, inputs: dict) -> Prediction:
        """Predict from the six raw inputs (see card["inputs"])."""
        self._check_categories(inputs)
        warnings = self._range_warnings(inputs)
        if (inputs["continent"], inputs["climate_zone"], inputs["vegetation_type"]) not in self._known_landscapes:
            warnings.append("This continent / climate zone / vegetation combination does not exist in the "
                            "training data; the estimate combines effects learned separately.")

        row = pd.DataFrame([{name: inputs[name] for name in self.inputs}])
        estimate = float(self.model.predict(row)[0])
        interval = self.serving["interval"]
        return Prediction(
            estimate_ha=estimate,
            range_low_ha=estimate * interval["factor_low"],
            range_high_ha=estimate * interval["factor_high"],
            range_coverage=interval["coverage"],
            inputs={name: inputs[name] for name in self.inputs},
            warnings=warnings,
        )

    def predict_for_region(self, region_id: str, day: int) -> tuple[Prediction, dict]:
        """Predict using a region's preset landscape and typical location."""
        if region_id not in self.regions:
            raise UnknownRegionError(region_id)
        region = self.regions[region_id]
        inputs = {"day_of_year": day, "latitude": region["latitude"], "longitude": region["longitude"],
                  "continent": region["continent"], "climate_zone": region["climate_zone"],
                  "vegetation_type": region["vegetation_type"]}
        prediction = self.predict(inputs)
        month = date.fromordinal(date(2001, 1, 1).toordinal() + min(day, 365) - 1).month
        if month not in region["fire_months"]:
            prediction.warnings.append(
                f"No fire was recorded in {region['region_name']} in month {month} (recorded fire months: "
                f"{region['fire_months']}); the estimate is an extrapolation.")
        return prediction, region

    # ------------------------------------------------------------------ #
    def _check_categories(self, inputs: dict) -> None:
        for name, spec in self.schema.items():
            if spec["type"] == "category" and inputs[name] not in spec["allowed"]:
                raise UnknownCategoryError(f"{name}={inputs[name]!r} is unknown. Allowed: {spec['allowed']}")

    def _range_warnings(self, inputs: dict) -> list[str]:
        warnings = []
        for name, spec in self.schema.items():
            if spec["type"] == "number" and not spec["seen_min"] <= inputs[name] <= spec["seen_max"]:
                warnings.append(f"{name}={inputs[name]} is outside the training range "
                                f"[{spec['seen_min']}, {spec['seen_max']}]; the estimate is an extrapolation.")
        return warnings
